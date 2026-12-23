from collections.abc import Callable

import torch
from torch.nn import functional as F


def sample_next_token(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """按温度贪心或采样下一个 token。"""
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)
    probs = F.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def decode_autoregressive(
    *,
    steps: int,
    batch_size: int,
    device: torch.device,
    temperature: float,
    step_outputs: Callable[[int, torch.Tensor | None], torch.Tensor],
    eos_id: int | None = None,
    pad_id: int | None = None,
) -> torch.Tensor:
    """逐位置自回归解码；给出 ``eos_id`` 时在生成 EOS 后结束该样本。

    ``step_outputs(t, prev_token)`` 返回第 ``t`` 个位置的 logits ``(B, V)``；
    ``prev_token`` 为上一个生成 token，首步为 ``None``。
    由调用方在回调内维护 KV cache。
    """
    generated = torch.empty((batch_size, steps), dtype=torch.long, device=device)
    if eos_id is None:
        prev_token: torch.Tensor | None = None
        for t in range(steps):
            logits = step_outputs(t, prev_token)
            next_token = sample_next_token(logits, temperature)
            generated[:, t : t + 1] = next_token
            prev_token = next_token
        return generated

    assert pad_id is not None
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    end = steps
    prev_token = None
    for t in range(steps):
        logits = step_outputs(t, prev_token)
        next_token = sample_next_token(logits, temperature)
        next_token = torch.where(
            finished.unsqueeze(1),
            torch.full_like(next_token, pad_id),
            next_token,
        )
        generated[:, t : t + 1] = next_token
        finished = finished | (next_token.squeeze(1) == eos_id)
        prev_token = torch.where(
            finished.unsqueeze(1),
            torch.full_like(next_token, pad_id),
            next_token,
        )
        if bool(finished.all()):
            end = t + 1
            break
    return generated[:, :end].contiguous()
