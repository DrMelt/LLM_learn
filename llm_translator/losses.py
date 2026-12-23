import torch
from torch.nn import functional as F

from .prior import EfficientPrior
from .regularizer import EfficientVectorRegularizer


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
      与 ``token_loss`` 口径一致，供长度策略奖励使用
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


def last_position_bce(
    stop_logits: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """只对最后一个有效位置的停止动作计算 BCE，其余位置按 mask 屏蔽。"""
    lengths = valid_mask.sum(dim=1)
    last_idx = (lengths - 1).clamp_min(0)
    target = torch.zeros_like(stop_logits)
    target.scatter_(1, last_idx.unsqueeze(1), 1.0)
    all_loss = F.binary_cross_entropy_with_logits(stop_logits, target, reduction="none")
    return (all_loss * valid_mask.to(torch.float32)).sum() / valid_mask.sum().clamp_min(
        1
    )


def _normalize_advantage(advantage: torch.Tensor) -> torch.Tensor:
    """batch 内零均值、单位标准差标准化，降低策略梯度方差。"""
    if advantage.shape[0] < 2:
        return advantage
    mean = advantage.mean()
    std = advantage.std(unbiased=False)
    return (advantage - mean) / std.clamp_min(1e-8)


def policy_ce_loss(
    stop_prob: torch.Tensor,
    valid_hard: torch.Tensor,
    sample_token_ce: torch.Tensor,
    max_latent_len: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """REINFORCE 策略损失：用 CE 优势优化离散停止前缀的采样动作。

    长度约束由可微的 ``soft_len`` 直接提供，因此此函数只处理 CE 优势：
    - CE 使用 leave-one-out batch 均值作为 baseline；
    - batch 内 advantage 做标准化（样本数 > 1 时）。
    """
    keep_prob = (1.0 - stop_prob).clamp_min(1e-6)
    log_keep = torch.log(keep_prob)
    log_stop = torch.log(stop_prob.clamp_min(1e-6))
    log_prob = (log_keep * valid_hard.to(torch.float32)).sum(dim=1)
    lengths = valid_hard.sum(dim=1)
    stopped = lengths < max_latent_len
    # 停止动作发生在最后一个保留位置之后（长度 1 对应索引 1）
    stop_idx = lengths.clamp_max(max_latent_len - 1)
    log_stop_at = log_stop.gather(1, stop_idx.unsqueeze(1)).squeeze(1)
    log_prob = log_prob + torch.where(
        stopped, log_stop_at, torch.zeros_like(log_stop_at)
    )

    sample_ce = sample_token_ce.detach()
    if sample_ce.shape[0] > 1:
        ce_baseline = (sample_ce.sum() - sample_ce) / (sample_ce.shape[0] - 1)
    else:
        ce_baseline = sample_ce.mean()
    ce_advantage = -(sample_ce - ce_baseline)
    advantage = _normalize_advantage(ce_advantage)
    loss = -(advantage * log_prob).mean()
    info: dict[str, torch.Tensor] = {
        "policy_ce_advantage": ce_advantage.mean().detach(),
        "policy_advantage_std": ce_advantage.std(unbiased=False).detach(),
        "policy_log_prob": log_prob.mean().detach(),
    }
    return loss, info


def prior_losses(
    prior: EfficientPrior,
    z: torch.Tensor,
    valid_hard: torch.Tensor,
    mse_weight: float,
    stop_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """计算高效向量先验的下一向量 MSE 与停止 BCE 加权总损失。"""
    pred_z, prior_stop_logits = prior(z, valid_hard)
    prior_mse = F.mse_loss(pred_z[valid_hard], z[valid_hard])
    prior_stop = last_position_bce(prior_stop_logits, valid_hard)
    total = mse_weight * prior_mse + stop_weight * prior_stop
    return total, prior_mse, prior_stop


def compute_losses(
    *,
    logits: torch.Tensor,
    targets: torch.Tensor,
    stop_prob: torch.Tensor,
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
    prior_stop_weight: float,
    policy_active: bool,
) -> tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
    """汇总重建、长度策略、向量正则与先验损失，并返回完整日志指标。

    指标命名约定：
    - 带 ``_loss`` 后缀的是加权后参与 ``total_loss`` 的贡献项；
    - 不带后缀的原始统计量（``content_ce``、``eos_ce``、``var``、``cov``、
      ``norm``、``prior_mse``、``prior_stop``）未乘权重，仅用于诊断。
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
    length_loss = length_price * expected_len / max_latent_len
    policy_metrics: dict[str, torch.Tensor] = {
        "policy_ce_advantage": valid_len.new_zeros(()),
        "policy_advantage_std": valid_len.new_zeros(()),
        "policy_log_prob": valid_len.new_zeros(()),
    }
    if policy_active:
        policy_loss, policy_metrics = policy_ce_loss(
            stop_prob,
            valid_hard,
            sample_token_ce,
            max_latent_len,
        )
    else:
        policy_loss = valid_len.new_zeros(())

    reg_loss, variance, covariance, norm = regularizer(z, valid_hard)
    reg_var_loss = regularizer.variance_weight * variance
    reg_cov_loss = regularizer.covariance_weight * covariance
    reg_norm_loss = regularizer.norm_weight * norm
    prior_loss, prior_mse, prior_stop = prior_losses(
        prior, z, valid_hard, prior_mse_weight, prior_stop_weight
    )
    prior_mse_loss = prior_mse_weight * prior_mse
    prior_stop_loss = prior_stop_weight * prior_stop

    total_loss = token_loss + policy_loss + length_loss + reg_loss + prior_loss
    length_cost = length_price * expected_len.detach() / max_latent_len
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
        "length_cost": length_cost,
        "policy_loss": policy_loss.detach(),
        "reward": reward_mean,
        "price": float(length_price),
        "reg_loss": reg_loss.detach(),
        "reg_var_loss": reg_var_loss.detach(),
        "reg_cov_loss": reg_cov_loss.detach(),
        "reg_norm_loss": reg_norm_loss.detach(),
        "var": variance.detach(),
        "cov": covariance.detach(),
        "norm": norm.detach(),
        "prior_loss": prior_loss.detach(),
        "prior_mse": prior_mse.detach(),
        "prior_stop": prior_stop.detach(),
        "prior_mse_loss": prior_mse_loss.detach(),
        "prior_stop_loss": prior_stop_loss.detach(),
        "valid_len": valid_len.mean().detach(),
        "expected_len": expected_len.detach(),
        "stop_prob": stop_prob.detach().mean(),
        "total_loss": total_loss.detach(),
        **policy_metrics,
    }
    return total_loss, metrics
