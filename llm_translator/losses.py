import torch
from torch.nn import functional as F

from .prior import EfficientPrior
from .regularizer import EfficientVectorRegularizer


def masked_token_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按有效 token 归一化的交叉熵，同时返回逐样本平均 CE。"""
    batch_size = targets.shape[0]
    token_ce = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=pad_id,
        reduction="none",
    ).view(batch_size, -1)
    token_ce = token_ce * valid_mask.to(torch.float32)
    valid_tokens = valid_mask.sum(dim=1).clamp_min(1)
    sample_ce = token_ce.sum(dim=1) / valid_tokens
    loss = token_ce.sum() / valid_mask.sum().clamp_min(1)
    return loss, sample_ce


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


def policy_length_loss(
    stop_prob: torch.Tensor,
    valid_hard: torch.Tensor,
    soft_len: torch.Tensor,
    sample_ce: torch.Tensor,
    max_latent_len: int,
    length_price: float,
) -> torch.Tensor:
    """REINFORCE 策略损失：采样停止前缀作为动作，奖励为负重建误差与长度成本。"""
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
    ce_baseline = sample_ce.detach().mean()
    valid_len = valid_hard.sum(dim=1).to(torch.float32)
    advantage = -(
        sample_ce.detach()
        - ce_baseline
        + length_price * (valid_len - soft_len.detach()) / max_latent_len
    )
    return -(advantage * log_prob).mean()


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
    human_stop_logits: torch.Tensor,
    targets: torch.Tensor,
    stop_prob: torch.Tensor,
    valid_hard: torch.Tensor,
    soft_len: torch.Tensor,
    z: torch.Tensor,
    regularizer: EfficientVectorRegularizer,
    prior: EfficientPrior,
    pad_id: int,
    max_latent_len: int,
    length_price: float,
    human_stop_weight: float,
    prior_mse_weight: float,
    prior_stop_weight: float,
    policy_active: bool,
) -> tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
    """汇总重建、停止、长度策略、向量正则与先验损失，并返回日志指标。"""
    human_valid = targets != pad_id
    token_loss, sample_ce = masked_token_ce(logits, targets, human_valid, pad_id)
    human_stop_loss = last_position_bce(human_stop_logits, human_valid)

    expected_len = soft_len.mean()
    valid_len = valid_hard.sum(dim=1).to(torch.float32)
    if policy_active:
        length_loss = policy_length_loss(
            stop_prob,
            valid_hard,
            soft_len,
            sample_ce,
            max_latent_len,
            length_price,
        )
    else:
        length_loss = length_price * expected_len / max_latent_len

    reg_total, variance, covariance, norm = regularizer(z, valid_hard)
    prior_loss, prior_mse, prior_stop_loss = prior_losses(
        prior, z, valid_hard, prior_mse_weight, prior_stop_weight
    )

    total = (
        token_loss
        + length_loss
        + reg_total
        + human_stop_weight * human_stop_loss
        + prior_loss
    )
    length_cost = length_price * expected_len.detach() / max_latent_len
    # 保留标量张量，避免每个 micro-batch 触发多次 GPU→CPU 同步；只在记录处转 float
    policy_value = (
        length_loss.detach() if policy_active else length_loss.new_zeros(())
    )
    reward_mean = -(
        sample_ce.detach().mean()
        + length_price * valid_len.mean() / max_latent_len
    )
    metrics: dict[str, float | torch.Tensor] = {
        "ce": token_loss.detach(),
        "length": length_cost,
        "policy": policy_value,
        "reward": reward_mean,
        "price": float(length_price),
        "human_stop": human_stop_loss.detach(),
        "prior_mse": prior_mse.detach(),
        "prior_stop": prior_stop_loss.detach(),
        "prior_total": prior_loss.detach(),
        "valid_len": valid_len.mean().detach(),
        "expected_len": expected_len.detach(),
        "stop": stop_prob.detach().mean(),
        "var": variance.detach(),
        "cov": covariance.detach(),
        "norm": norm.detach(),
        "total": total.detach(),
    }
    return total, metrics
