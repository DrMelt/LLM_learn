import torch
from torch.nn import functional as F


def mask_bias(
    mask: torch.Tensor, neg: float = -1e4, strength: float = 1.0
) -> torch.Tensor:
    """把布尔掩码或 ``[0, 1]`` 存活概率转成 SDPA 的加性注意力偏置。

    布尔掩码按 0 / ``neg`` 硬屏蔽，忽略 ``strength``；浮点概率取
    ``strength * log(p)``，与原始 QK 分数相加等价于把注意力权重乘以键位置
    存活概率的 ``strength`` 次方；概率为 0 的位置仍按 ``neg`` 硬屏蔽。
    输入形状为 ``(B, T)`` 时返回 ``(B, 1, 1, T)``。
    """
    if strength < 0.0:
        raise ValueError("strength 不能为负")
    if mask.dtype != torch.bool:
        prob = mask.to(torch.float32).clamp(0.0, 1.0)
        # 与旧实现（prob > 0 的 where）保持一致：NaN 也按无效位置硬屏蔽
        hard = ~(prob > 0)
        bias = torch.log(prob.clamp_min(1e-8))
        bias.mul_(strength)
        bias.clamp_min_(neg)
        bias.masked_fill_(hard, neg)
        return bias.unsqueeze(1).unsqueeze(1)
    bias = torch.zeros(mask.shape, dtype=torch.float32, device=mask.device)
    bias.masked_fill_(~mask, neg)
    return bias.unsqueeze(1).unsqueeze(1)


def probability_gate(
    mask: torch.Tensor, strength: float = 1.0
) -> torch.Tensor:
    """把 ``[0, 1]`` 概率掩码转成乘法值门控 ``p ** strength``。

    与 :func:`mask_bias` 的 ``log(p)`` 加性偏置不同，乘法门控直接作用在
    注意力 value 通道上，不改变 QK 打分与 softmax 分布，避免停止概率在
    短前缀时压过内容打分。概率为 0 的位置门控保持为 0。
    """
    if strength < 0.0:
        raise ValueError("strength 不能为负")
    prob = mask.to(torch.float32).clamp(0.0, 1.0)
    gate = prob.clamp_min(1e-8).pow(strength)
    return torch.where(prob > 0, gate, torch.zeros_like(gate))


def log_mask_bias(
    log_mask: torch.Tensor, neg: float = -1e4, strength: float = 1.0
) -> torch.Tensor:
    """把对数存活概率转成 SDPA 加性偏置，低于 ``neg`` 的值保持硬屏蔽。"""
    if strength < 0.0:
        raise ValueError("strength 不能为负")
    hard = log_mask <= neg
    safe = torch.where(hard, torch.zeros_like(log_mask), log_mask)
    bias = torch.where(hard, torch.full_like(log_mask, neg), safe * strength)
    return bias.unsqueeze(1).unsqueeze(1)


def hazard_prefix(
    stop_logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """由 stop-after hazard logits 计算前缀存活概率与对齐后的停止概率。

    ``stop_logits[:, t]`` 表示保留 ``z_t`` 之后的停止概率
    ``h_t = P(K=t+1 | z_{<t+1})``；位置 0 始终保留，因此对齐后的
    ``stop_prob[:, t]``（``t >= 1``）对应 ``h_{t-1}``，即是否在保留
    ``z_{t-1}`` 后、生成 ``z_t`` 前停止。最大长度 ``L`` 作为 survival 事件。

    前缀存活概率在 log 空间用 ``logsigmoid(-x)`` 累加，避免长序列累乘下溢，
    并同时返回 ``log_prefix`` 供注意力加性偏置直接使用。返回
    ``(soft_prefix, log_prefix, soft_len, stop_prob)``，其中
    ``soft_prefix = exp(log_prefix)``、``soft_len = soft_prefix.sum(dim=1)``。
    概率与对数前缀统一在 FP32 中计算，避免混合精度 autocast 下的累积误差。
    """
    stop_logits = stop_logits.float()
    stop_prob = torch.cat(
        [
            torch.zeros_like(stop_logits[:, :1]),
            torch.sigmoid(stop_logits[:, :-1]),
        ],
        dim=1,
    )
    log_keep = torch.zeros_like(stop_logits)
    log_keep[:, 1:] = F.logsigmoid(-stop_logits[:, :-1])
    log_prefix = torch.cumsum(log_keep, dim=1)
    soft_prefix = torch.exp(log_prefix)
    soft_len = soft_prefix.sum(dim=1)
    return soft_prefix, log_prefix, soft_len, stop_prob


def survival_prefix(stop_prob: torch.Tensor) -> torch.Tensor:
    """由对齐后的 stop-after 停止概率计算前缀存活概率 ``soft_prefix``。

    ``stop_prob[:, 0]`` 应为 0（位置 0 必保留），``soft_prefix = cumprod(1 - stop_prob)``。
    在 FP32 中累积，避免混合精度 autocast 下的误差放大。
    """
    return torch.cumprod(1.0 - stop_prob.float(), dim=1)
