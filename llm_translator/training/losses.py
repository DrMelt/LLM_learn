import torch
from torch.nn import functional as F

from ..models.prior import EfficientPrior
from ..models.regularizer import (
    EfficientVectorRegularizer,
    position_latent_stats,
)


def _pearson_corr(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """计算两个一维张量的 Pearson 相关系数，任一变量方差为零时返回 0。

    仅用于诊断指标，输出会 detach 且不参与反向传播。
    """
    x = x.detach().to(torch.float32)
    y = y.detach().to(torch.float32)
    if x.numel() < 2:
        return x.new_zeros(())
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denom = (x_centered.square().sum() * y_centered.square().sum()).sqrt()
    corr = (x_centered * y_centered).sum() / denom.clamp_min(1e-12)
    return corr.clamp(-1.0, 1.0)


def masked_token_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    pad_id: int,
    eos_id: int | None = None,
    eos_weight: float = 1.0,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """按有效 token 归一化的交叉熵，并返回内容/EOS 的原始值与损失贡献。

    返回 ``(token_loss, sample_token_ce, content_ce, eos_ce, content_loss, eos_loss)``：
    - ``token_loss``: 加权 token CE 总损失
    - ``sample_token_ce``: 逐样本加权平均 CE（含 EOS 权重，按该样本有效 token 数归一化），
      与 ``token_loss`` 口径一致，供诊断指标使用
    - ``content_ce``: 内容 token 的未加权平均 CE
    - ``eos_ce``: EOS token 的未加权平均 CE
    - ``content_loss``: 内容部分对 ``token_loss`` 的贡献
    - ``eos_loss``: EOS 部分对 ``token_loss`` 的贡献（已乘 ``eos_weight``）
    """
    batch_size = targets.shape[0]
    token_ce = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=pad_id,
        reduction="none",
    ).view(batch_size, -1)
    token_ce = token_ce * valid_mask.to(torch.float32)
    valid_count = valid_mask.sum().clamp_min(1)
    if eos_id is not None:
        eos_mask = targets == eos_id
        content_mask = valid_mask & ~eos_mask
        content_sum = (token_ce * content_mask.to(torch.float32)).sum()
        eos_sum = (token_ce * eos_mask.to(torch.float32)).sum()
        content_count = content_mask.sum().clamp_min(1)
        eos_count = eos_mask.sum().clamp_min(1)
        content_loss = content_sum / valid_count
        eos_loss = eos_sum * eos_weight / valid_count
        token_loss = content_loss + eos_loss
        content_ce = content_sum / content_count
        eos_ce = eos_sum / eos_count
        weighted = token_ce * content_mask.to(torch.float32) + (
            token_ce * eos_mask.to(torch.float32) * eos_weight
        )
        sample_token_ce = weighted.sum(dim=1) / valid_mask.sum(dim=1).clamp_min(1)
        return token_loss, sample_token_ce, content_ce, eos_ce, content_loss, eos_loss
    sample_token_ce = token_ce.sum(dim=1) / valid_mask.sum(dim=1).clamp_min(1)
    token_loss = token_ce.sum() / valid_count
    zero = token_ce.new_zeros(())
    return token_loss, sample_token_ce, token_loss, zero, token_loss, zero


def prior_losses(
    prior: EfficientPrior,
    z: torch.Tensor,
    posterior_mean: torch.Tensor,
    posterior_logvar: torch.Tensor,
    soft_prefix: torch.Tensor,
    kl_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """计算后验高斯与自回归先验高斯之间的概率加权 KL 损失。

    先验以采样得到的 ``z`` 为前缀输入，输出下一位置的高斯分布
    ``p(z_t | z_<t) = N(prior_mean, exp(prior_logvar))``；后验为
    ``q(z_t | x) = N(posterior_mean, exp(posterior_logvar))``。``soft_prefix``
    作为逐位置权重对逐位置、逐维平均的 KL 加权，权重 detach 不向停止头回传
    梯度；``z``、``posterior_mean`` 与 ``posterior_logvar`` 保留梯度，使 KL
    损失同时更新编码器后验与先验。
    返回 ``(total, prior_kl, prior_mse, prior_kl_unweighted)``：``prior_kl``
    为逐维平均的加权 KL，``prior_mse`` 为先验均值与后验均值之间的加权 MSE
    （仅用于诊断），``prior_kl_unweighted`` 为不加权逐位置 KL 均值（仅用于诊断）。
    """
    weights = soft_prefix.detach().to(torch.float32).clamp_min(0.0)
    prior_mean, prior_logvar = prior(z)
    # KL 在 FP32 中计算，避免混合精度 autocast 下指数与除法的数值误差
    with torch.autocast(device_type=posterior_mean.device.type, enabled=False):
        posterior_mean_f = posterior_mean.float()
        posterior_logvar_f = posterior_logvar.float()
        prior_mean_f = prior_mean.float()
        prior_logvar_f = prior_logvar.float()
        kl_element = 0.5 * (
            prior_logvar_f
            - posterior_logvar_f
            + (
                torch.exp(posterior_logvar_f)
                + (posterior_mean_f - prior_mean_f).pow(2)
            )
            * torch.exp(-prior_logvar_f)
            - 1.0
        )
        kl_per_position = kl_element.mean(dim=-1)
        weight_sum = weights.sum().clamp_min(1e-6)
        prior_kl = (kl_per_position * weights).sum() / weight_sum
        prior_mse = (
            ((prior_mean_f - posterior_mean_f).pow(2).mean(dim=-1) * weights).sum()
            / weight_sum
        ).detach()
        prior_kl_unweighted = kl_per_position.detach().mean()
    total = kl_weight * prior_kl
    return total, prior_kl, prior_mse, prior_kl_unweighted


def compute_losses(
    *,
    logits: torch.Tensor,
    targets: torch.Tensor,
    stop_prob: torch.Tensor,
    soft_prefix: torch.Tensor,
    valid_hard: torch.Tensor,
    soft_len: torch.Tensor,
    z: torch.Tensor,
    posterior_mean: torch.Tensor,
    posterior_logvar: torch.Tensor,
    regularizer: EfficientVectorRegularizer,
    prior: EfficientPrior,
    pad_id: int,
    eos_id: int | None,
    eos_weight: float,
    max_latent_len: int,
    length_price: float,
    prior_kl_weight: float,
    mask_strength: float = 1.0,
    input_len: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float | torch.Tensor], dict[str, torch.Tensor]]:
    """汇总重建、可微长度、向量正则与先验损失，并返回完整日志指标与可微分项。

    指标命名约定：
    - 带 ``_loss`` 后缀的是加权后参与 ``total_loss`` 的贡献项；
    - 不带后缀的原始统计量（``content_ce``、``eos_ce``、``var``、``cov``、
      ``mean_sq``、``norm``、``pos_std``、``pos_std_min``、``pos_norm_min``、
      ``prior_kl``、``prior_mse``、``pos_kl``、``latent_std``、
      ``latent_logvar``、``pos_logvar``、``pos_logvar_min``、``len_corr``、
      ``stop_prob_std``）未乘权重，仅用于诊断。其中 ``pos_*`` 是不经
      ``soft_prefix`` 加权的逐位置统计，避免常量位置主导加权指标、掩盖尾部
      真实状态；``stop_prob_std`` 是逐位置跨样本标准差均值，用于判断停止头是否
      退化成与输入无关的常量。

    ``mask_strength`` 仅记录当前训练步的软掩码强度（用于双路径软注意力的乘法
    值门控与日志诊断），不参与先验损失计算。正则化与先验 KL 均作用于确定性后验
    均值 ``posterior_mean``；解码器重建使用重参数化采样得到的 ``z``。

    ``input_len`` 为每条样本的输入有效 token 数；``len_corr`` 给出它与逐样本
    期望高效向量长度 ``soft_len`` 的 Pearson 相关系数，用于观察长输入是否
    倾向保留更多高效向量。

    第三个返回值 ``loss_terms`` 是未 detach 的四大分项（``token_loss``、
    ``length_loss``、``reg_loss``、``prior_loss``），它们之和即 ``total_loss``，
    供训练步按分项统计梯度贡献。
    """
    human_valid = targets != pad_id
    (
        token_loss,
        sample_token_ce,
        content_ce,
        eos_ce,
        content_loss,
        eos_loss,
    ) = masked_token_ce(
        logits,
        targets,
        human_valid,
        pad_id,
        eos_id=eos_id,
        eos_weight=eos_weight,
    )

    expected_len = soft_len.mean()
    valid_len = valid_hard.sum(dim=1).to(torch.float32)
    # 前向价值使用实际硬前缀长度，反向保留 soft_len 的梯度（STE）
    length_value = valid_len + (soft_len - soft_len.detach())
    len_corr = (
        _pearson_corr(input_len, soft_len)
        if input_len is not None
        else soft_len.new_zeros(())
    )
    # 长度成本前向按硬前缀长度计算，梯度经 soft_len 回传停止头
    length_loss = length_price * length_value.mean() / max_latent_len

    reg_loss, variance, covariance, mean_sq, norm = regularizer(
        posterior_mean, soft_prefix
    )
    reg_var_loss = regularizer.variance_weight * variance
    reg_cov_loss = regularizer.covariance_weight * covariance
    reg_mean_loss = regularizer.mean_weight * mean_sq
    reg_norm_loss = regularizer.norm_weight * norm
    prior_loss, prior_kl, prior_mse, prior_kl_unweighted = prior_losses(
        prior,
        z,
        posterior_mean,
        posterior_logvar,
        soft_prefix,
        prior_kl_weight,
    )
    prior_kl_loss = prior_kl_weight * prior_kl
    with torch.no_grad():
        weights = soft_prefix.detach().to(torch.float32).clamp_min(0.0)
        weight_sum = weights.sum().clamp_min(1e-6)
        latent_logvar_mean = (
            (
                posterior_logvar.detach().to(torch.float32)
                * weights.unsqueeze(-1)
            ).sum()
            / (weight_sum * posterior_logvar.shape[-1])
        )
        latent_std_mean = (
            (
                torch.exp(0.5 * posterior_logvar.detach().to(torch.float32))
                * weights.unsqueeze(-1)
            ).sum()
            / (weight_sum * posterior_logvar.shape[-1])
        )
        pos_std, pos_norm = position_latent_stats(posterior_mean)
        pos_logvar = posterior_logvar.detach().to(torch.float32).mean(dim=(0, 2))
        if stop_prob.shape[1] > 1:
            stop_prob_std = (
                stop_prob.detach()
                .to(torch.float32)[:, 1:]
                .std(dim=0, unbiased=False)
                .mean()
            )
        else:
            stop_prob_std = stop_prob.new_zeros(())

    total_loss = token_loss + length_loss + reg_loss + prior_loss
    reward_mean = -(
        sample_token_ce.detach().mean()
        + length_price * valid_len.mean() / max_latent_len
    )
    metrics: dict[str, float | torch.Tensor] = {
        "token_loss": token_loss.detach(),
        "content_ce": content_ce.detach(),
        "eos_ce": eos_ce.detach(),
        "content_loss": content_loss.detach(),
        "eos_loss": eos_loss.detach(),
        "length_loss": length_loss.detach(),
        "reward": reward_mean,
        "price": float(length_price),
        "reg_loss": reg_loss.detach(),
        "reg_var_loss": reg_var_loss.detach(),
        "reg_cov_loss": reg_cov_loss.detach(),
        "reg_mean_loss": reg_mean_loss.detach(),
        "reg_norm_loss": reg_norm_loss.detach(),
        "var": variance.detach(),
        "cov": covariance.detach(),
        "mean_sq": mean_sq.detach(),
        "norm": norm.detach(),
        "pos_std": pos_std.mean(),
        "pos_std_min": pos_std.min(),
        "pos_norm_min": pos_norm.min(),
        "prior_loss": prior_loss.detach(),
        "prior_kl": prior_kl.detach(),
        "prior_kl_loss": prior_kl_loss.detach(),
        "prior_mse": prior_mse.detach(),
        "pos_kl": prior_kl_unweighted,
        "latent_std": latent_std_mean,
        "latent_logvar": latent_logvar_mean,
        "pos_logvar": pos_logvar.mean(),
        "pos_logvar_min": pos_logvar.min(),
        "valid_len": valid_len.mean().detach(),
        "expected_len": expected_len.detach(),
        "len_corr": len_corr.detach(),
        "stop_prob": stop_prob.detach().mean(),
        "stop_prob_std": stop_prob_std,
        "mask_strength": float(mask_strength),
        "total_loss": total_loss.detach(),
    }
    # 权重为 0 的加权项恒为 0，不进入状态表以免占用可读空间
    if regularizer.variance_weight == 0.0:
        metrics.pop("reg_var_loss")
    if regularizer.covariance_weight == 0.0:
        metrics.pop("reg_cov_loss")
    if regularizer.mean_weight == 0.0:
        metrics.pop("reg_mean_loss")
    if regularizer.norm_weight == 0.0:
        metrics.pop("reg_norm_loss")
    loss_terms: dict[str, torch.Tensor] = {
        "token_loss": token_loss,
        "length_loss": length_loss,
        "reg_loss": reg_loss,
        "prior_loss": prior_loss,
    }
    return total_loss, metrics, loss_terms
