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
    next_outputs: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    stop_threshold: float | None = None,
    pad_id: int | None = None,
) -> torch.Tensor:
    """逐位置自回归解码；给出 ``stop_threshold`` 时按停止头提前结束。"""
    generated = torch.empty((batch_size, 0), dtype=torch.long, device=device)
    if stop_threshold is None:
        for _ in range(steps):
            logits, _ = next_outputs(generated)
            next_token = sample_next_token(logits[:, -1, :], temperature)
            generated = torch.cat([generated, next_token], dim=1)
        return generated

    assert pad_id is not None
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    for _ in range(steps):
        logits, stop_logits = next_outputs(generated)
        assert stop_logits is not None
        next_token = sample_next_token(logits[:, -1, :], temperature)
        next_token = torch.where(
            finished.unsqueeze(1),
            torch.full_like(next_token, pad_id),
            next_token,
        )
        generated = torch.cat([generated, next_token], dim=1)
        finished = finished | (stop_logits[:, -1] >= stop_threshold)
        if bool(finished.all()):
            break
    return generated
