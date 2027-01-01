import torch
from torch import nn
from torch.nn import functional as F

_WEIGHT_EPS: float = 1e-6
_VAR_EPS: float = 1e-4


def weighted_latent_stats(
    z: torch.Tensor, weights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """计算软加权、按位置中心化的潜向量统计量。

    ``weights`` 形状为 ``(B, L)``，按位置对样本加权（通常为 detach 后的
    ``soft_prefix``）。统计前先在每个位置内减去批加权均值，避免把各位置
    共有的模板均值误计入跨样本方差。返回 ``(std, corr, mean_sq, norm, cov)``：
    - ``std``：逐维加权标准差（形状 ``(D,)``）
    - ``corr``：逐维相关系数矩阵（形状 ``(D, D)``）
    - ``mean_sq``：位置加权均值的均方幅度（按维度与总权重归一化）
    - ``norm``：加权平均向量范数
    - ``cov``：跨样本偏离的加权协方差矩阵（形状 ``(D, D)``）
    """
    # 统计量与协方差矩阵在 FP32 中计算，避免混合精度 autocast 下矩阵乘与
    # 条件数较差的相关系数放大误差
    z = z.float()
    with torch.autocast(device_type=z.device.type, enabled=False):
        w = weights.detach().to(dtype=z.dtype, device=z.device).clamp_min(0.0)
        dim = z.shape[-1]
        pos_weight = w.sum(dim=0)
        pos_weight_sq = w.square().sum(dim=0)
        pos_weight_safe = pos_weight.clamp_min(_WEIGHT_EPS)
        pos_mean = (w.unsqueeze(-1) * z).sum(dim=0) / pos_weight_safe.unsqueeze(-1)
        centered = z - pos_mean.unsqueeze(0)
        total_weight = pos_weight.sum()
        # 按位置加权去均值后，无偏加权协方差的有效分母
        bias = (pos_weight_sq / pos_weight_safe).sum()
        denom = (total_weight - bias).clamp_min(_WEIGHT_EPS)
        cov = (
            (centered * w.unsqueeze(-1)).reshape(-1, dim).T
            @ centered.reshape(-1, dim)
            / denom
        )
        std = torch.sqrt(cov.diagonal().clamp_min(0.0) + _VAR_EPS)
        corr = (cov / (std[:, None] * std[None, :])).clamp(-1.0, 1.0)
        mean_sq = (pos_weight * pos_mean.pow(2).sum(dim=-1)).sum() / (
            total_weight.clamp_min(_WEIGHT_EPS) * dim
        )
        norm = (w * z.norm(dim=-1)).sum() / total_weight.clamp_min(_WEIGHT_EPS)
        return std, corr, mean_sq, norm, cov


def position_latent_stats(
    z: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按位置计算跨样本标准差与平均范数，且不做 soft_prefix 加权。

    返回 ``(std, norm)``：``std`` 为逐位置逐维标准差（形状 ``(L,)``），
    ``norm`` 为逐位置平均向量范数（形状 ``(L,)``）。用于诊断加权指标是否被
    常量位置掩盖。
    """
    z = z.float()
    with torch.autocast(device_type=z.device.type, enabled=False):
        std = torch.sqrt(z.var(dim=0, unbiased=False).mean(dim=-1) + _VAR_EPS)
        norm = z.norm(dim=-1).mean(dim=0)
    return std.detach(), norm.detach()


class EfficientVectorRegularizer(nn.Module):
    """对高效向量做软加权、按位置中心化的方差下限、解耦与尺度约束。

    以 detach 后的 ``soft_prefix`` 为逐位置样本权重，在位置内中心化后的
    跨样本偏离上统计：``variance`` 为逐维标准差低于目标的 hinge，``covariance``
    为相关矩阵非对角平方均值（促进维度解耦），``mean_sq`` 约束位置均值幅度，
    ``norm`` 约束整体范数。``position_variance`` 是逐位置跨样本标准差的
    方差下限 hinge，防止单个潜位置塌缩后仍被加权平均掩盖。前向返回
    ``(total, variance, covariance, mean_sq, norm, position_variance)``。
    """

    variance_weight: float = 0.5
    covariance_weight: float = 0.5
    mean_weight: float = 0.0
    norm_weight: float = 0.0
    position_variance_weight: float = 0.0
    variance_target: float = 0.5

    def __init__(
        self,
        variance_weight: float,
        covariance_weight: float,
        norm_weight: float,
        variance_target: float,
        mean_weight: float = 0.0,
        position_variance_weight: float = 0.0,
    ):
        super().__init__()
        self.variance_weight = variance_weight
        self.covariance_weight = covariance_weight
        self.mean_weight = mean_weight
        self.norm_weight = norm_weight
        self.position_variance_weight = position_variance_weight
        self.variance_target = variance_target

    @staticmethod
    def _position_std(z: torch.Tensor) -> torch.Tensor:
        """逐位置跨样本标准差（形状 ``(L,)``），保留梯度以约束单点塌缩。"""
        z_f = z.float()
        with torch.autocast(device_type=z.device.type, enabled=False):
            var = z_f.var(dim=0, unbiased=False).mean(dim=-1)
            return torch.sqrt(var + _VAR_EPS)

    def forward(
        self, z: torch.Tensor, weights: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        std, corr, mean_sq, norm, _ = weighted_latent_stats(z, weights)
        variance = F.relu(self.variance_target - std).mean()
        if z.shape[0] > 1:
            pos_std = self._position_std(z)
            position_variance = F.relu(self.variance_target - pos_std).mean()
        else:
            position_variance = z.new_zeros(())
        dim = z.shape[-1]
        off_diagonal = corr - torch.diag_embed(corr.diagonal())
        covariance = (
            off_diagonal.pow(2).sum() / (dim * (dim - 1))
            if dim > 1
            else z.new_zeros(())
        )
        total = (
            self.variance_weight * variance
            + self.covariance_weight * covariance
            + self.mean_weight * mean_sq
            + self.norm_weight * norm
            + self.position_variance_weight * position_variance
        )
        return total, variance, covariance, mean_sq, norm, position_variance
