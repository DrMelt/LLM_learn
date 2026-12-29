import torch
from torch.nn import functional as F

from shared.module.attention_masks import survival_prefix

from ..models.prior import EfficientPrior
from ..models.regularizer import EfficientVectorRegularizer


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
    stop_prob: torch.Tensor,
    mse_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """计算高效向量先验的概率加权 MSE 损失。

    编码器 stop_head 的存活概率 ``soft_prefix = cumprod(1 - stop_prob)`` 仅
    作为向量 MSE 的概率权重，先验注意力仅使用因果掩码，先验不学习停止概率。
    概率权重 detach，不向编码器停止头回传梯度。
    """
    # detach 后先验损失不会经概率权重反向影响编码器 stop_head；
    # z 仍保留梯度，使先验损失可以更新编码器与潜向量表示。
    clamped_stop_prob = stop_prob.detach().to(torch.float32).clamp(0.0, 1.0)
    weights = survival_prefix(clamped_stop_prob).detach()
    pred_z = prior(z)
    per_position_mse = (pred_z - z).pow(2).mean(dim=-1)
    prior_mse = (per_position_mse * weights).sum() / weights.sum().clamp_min(1e-6)
    total = mse_weight * prior_mse
    return total, prior_mse


def compute_losses(
    *,
    logits: torch.Tensor,
    targets: torch.Tensor,
    stop_prob: torch.Tensor,
    soft_prefix: torch.Tensor,
    valid_hard: torch.Tensor,
    soft_len: torch.Tensor,
    z: torch.Tensor,
    regularizer: EfficientVectorRegularizer,
    prior: EfficientPrior,
    pad_id: int,
    eos_id: int | None,
    eos_weight: float,
    max_latent_len: int,
    length_price: float,
    prior_mse_weight: float,
    mask_strength: float = 1.0,
    input_len: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float | torch.Tensor], dict[str, torch.Tensor]]:
    """汇总重建、可微长度、向量正则与先验损失，并返回完整日志指标与可微分项。

    指标命名约定：
    - 带 ``_loss`` 后缀的是加权后参与 ``total_loss`` 的贡献项；
    - 不带后缀的原始统计量（``content_ce``、``eos_ce``、``var``、``cov``、
      ``mean_sq``、``norm``、``prior_mse``、``len_corr``）未乘权重，仅用于诊断。

    ``mask_strength`` 仅记录当前训练步的概率掩码强度（用于人类解码器交叉注意
    力与日志诊断），不参与先验损失计算。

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
    len_corr = (
        _pearson_corr(input_len, soft_len)
        if input_len is not None
        else soft_len.new_zeros(())
    )
    # 期望长度对每个位置的停止概率可微，直接作为长度成本
    length_loss = length_price * expected_len / max_latent_len

    reg_loss, variance, covariance, mean_sq, norm = regularizer(z, soft_prefix)
    reg_var_loss = regularizer.variance_weight * variance
    reg_cov_loss = regularizer.covariance_weight * covariance
    reg_mean_loss = regularizer.mean_weight * mean_sq
    reg_norm_loss = regularizer.norm_weight * norm
    prior_loss, prior_mse = prior_losses(
        prior,
        z,
        stop_prob,
        prior_mse_weight,
    )
    prior_mse_loss = prior_mse_weight * prior_mse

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
        "prior_loss": prior_loss.detach(),
        "prior_mse": prior_mse.detach(),
        "prior_mse_loss": prior_mse_loss.detach(),
        "valid_len": valid_len.mean().detach(),
        "expected_len": expected_len.detach(),
        "len_corr": len_corr.detach(),
        "stop_prob": stop_prob.detach().mean(),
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
