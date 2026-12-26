from collections.abc import Sequence
from typing import Literal, overload

import torch

from shared.device import DEVICE


@overload
def get_batch(
    data: list[torch.Tensor],
    block_size: int,
    batch_size: int,
    target_len: int,
    target_offset: int,
    pad_value: int = 0,
    return_padding: Literal[False] = False,
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def get_batch(
    data: list[torch.Tensor],
    block_size: int,
    batch_size: int,
    target_len: int,
    target_offset: int,
    pad_value: int = 0,
    *,
    return_padding: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor, bool]: ...


def get_batch(
    data: list[torch.Tensor],
    block_size: int,
    batch_size: int,
    target_len: int,
    target_offset: int,
    pad_value: int = 0,
    return_padding: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, bool]:
    """条目级采样：从 list[torch.Tensor] 中随机选条目，再在条目内随机位置采样。
    若条目长度不足，则用 ``pad_value`` 填充至所需长度。

    返回 ``x`` 形状 (batch_size, block_size)，``y`` 形状 (batch_size, target_len)，
    ``y`` 取 ``x`` 起点偏移 ``target_offset`` 之后的片段。
    采样流程：预分配输出张量，循环填充后统一移动到 DEVICE。
    ``return_padding=True`` 时额外返回该批次是否出现过填充，供模型跳过掩码。
    """
    min_len = max(block_size, target_offset + target_len)
    num_entries = len(data)

    # 预分配输出张量，避免 stack 造成额外拷贝
    x = torch.full((batch_size, block_size), pad_value, dtype=torch.long)
    y = torch.full((batch_size, target_len), pad_value, dtype=torch.long)
    has_padding = False

    for i in range(batch_size):
        # 随机选择条目索引
        idx = int(torch.randint(num_entries, (1,)).item())
        entry = data[idx]
        entry_len = entry.size(0)

        if entry_len >= min_len:
            # 长度足够，随机采样起始位置
            max_start_idx = entry_len - min_len + 1
            start = int(torch.randint(max_start_idx, (1,)).item())
            x[i] = entry[start : start + block_size]
            y[i] = entry[start + target_offset : start + target_offset + target_len]
        else:
            # 长度不足，在开头用 pad_value 填充
            has_padding = True
            pad_len = min_len - entry_len
            padded = torch.cat(
                [
                    torch.full((pad_len,), pad_value, dtype=entry.dtype),
                    entry,
                ]
            )
            x[i] = padded[:block_size]
            y[i] = padded[target_offset : target_offset + target_len]

    if return_padding:
        return x.to(DEVICE), y.to(DEVICE), has_padding
    return x.to(DEVICE), y.to(DEVICE)


def sample_batch_lengths(
    batch_size: int,
    max_length: int,
    bucket_size: int = 0,
    bucket: int | None = None,
    min_length: int = 1,
) -> list[int]:
    """为批内每个样本采样内容长度。

    ``bucket_size <= 0`` 时每个样本在 ``[min_length, max_length]`` 上独立均匀采样；
    否则先确定一个长度桶（``bucket`` 为 ``None`` 时按桶宽加权随机抽取，给出
    桶序号时取该桶），再在桶内均匀采样。边际分布仍为均匀，同时把批内长度
    跨度限制在桶宽内以减少 padding。
    """
    if batch_size < 1:
        raise ValueError("batch_size 必须大于 0")
    if max_length < 1:
        raise ValueError("max_length 必须大于 0")
    if min_length < 1 or min_length > max_length:
        raise ValueError("min_length 必须位于 [1, max_length] 之间")
    if bucket_size <= 0:
        return torch.randint(min_length, max_length + 1, (batch_size,)).tolist()
    bucket_count = (max_length + bucket_size - 1) // bucket_size
    if bucket is None:
        widths = torch.tensor(
            [
                max(
                    0,
                    min((index + 1) * bucket_size, max_length)
                    - max(index * bucket_size + 1, min_length)
                    + 1,
                )
                for index in range(bucket_count)
            ],
            dtype=torch.float32,
        )
        bucket = int(torch.multinomial(widths, num_samples=1).item())
    low = max(bucket * bucket_size + 1, min_length)
    high = min((bucket + 1) * bucket_size, max_length)
    return torch.randint(low, high + 1, (batch_size,)).tolist()


@overload
def get_autoencode_batch(
    data: list[torch.Tensor],
    block_size: int,
    batch_size: int,
    pad_value: int = 0,
    return_padding: Literal[False] = False,
    eos_id: int | None = None,
    lengths: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def get_autoencode_batch(
    data: list[torch.Tensor],
    block_size: int,
    batch_size: int,
    pad_value: int = 0,
    *,
    return_padding: Literal[True],
    eos_id: int | None = None,
    lengths: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, bool, torch.Tensor]: ...


def get_autoencode_batch(
    data: list[torch.Tensor],
    block_size: int,
    batch_size: int,
    pad_value: int = 0,
    return_padding: bool = False,
    eos_id: int | None = None,
    lengths: Sequence[int] | None = None,
) -> (
    tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, bool, torch.Tensor]
):
    """自编码采样：源为内容片段，目标在每条内容末尾追加可选的 EOS。

    ``lengths`` 为 ``None`` 时批内所有样本内容长度为 ``block_size``；
    给出 ``lengths`` 时为逐样本长度（均不超过 ``block_size``），输出宽度取
    批内最大长度。条目不足或长度短于批内最大值时在右侧填充 ``pad_value``，
    使有效内容与位置从 0 开始对齐；EOS 紧跟在每条内容之后。
    ``return_padding=True`` 时返回 ``(x, y, has_padding, lengths)``，
    其中 ``lengths`` 为每条样本实际有效内容 token 数。
    """
    if batch_size < 1:
        raise ValueError("batch_size 必须大于 0")
    if block_size < 1:
        raise ValueError("block_size 必须大于 0")
    if lengths is None:
        sample_lengths = [block_size] * batch_size
    else:
        if len(lengths) != batch_size:
            raise ValueError("lengths 长度必须等于 batch_size")
        sample_lengths = list(lengths)
        if any(length < 1 or length > block_size for length in sample_lengths):
            raise ValueError("lengths 必须位于 [1, block_size] 之间")
    width = max(sample_lengths)
    x = torch.full((batch_size, width), pad_value, dtype=torch.long)
    y = torch.full(
        (batch_size, width + (1 if eos_id is not None else 0)),
        pad_value,
        dtype=torch.long,
    )
    num_entries = len(data)
    effective_lengths = torch.empty(batch_size, dtype=torch.long)
    for i, length in enumerate(sample_lengths):
        idx = int(torch.randint(num_entries, (1,)).item())
        entry = data[idx]
        effective = min(entry.size(0), length)
        start = int(torch.randint(entry.size(0) - effective + 1, (1,)).item())
        span = entry[start : start + effective]
        x[i, :effective] = span
        y[i, :effective] = span
        if eos_id is not None:
            y[i, effective] = eos_id
        effective_lengths[i] = effective
    valid_lengths = effective_lengths
    has_padding = bool((valid_lengths < width).any())
    if return_padding:
        return x.to(DEVICE), y.to(DEVICE), has_padding, valid_lengths.to(DEVICE)
    return x.to(DEVICE), y.to(DEVICE)
