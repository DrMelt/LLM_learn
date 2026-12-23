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


@overload
def get_autoencode_batch(
    data: list[torch.Tensor],
    block_size: int,
    batch_size: int,
    pad_value: int = 0,
    return_padding: Literal[False] = False,
    eos_id: int | None = None,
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
) -> tuple[torch.Tensor, torch.Tensor, bool]: ...


def get_autoencode_batch(
    data: list[torch.Tensor],
    block_size: int,
    batch_size: int,
    pad_value: int = 0,
    return_padding: bool = False,
    eos_id: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, bool]:
    """自编码采样：源为内容片段，目标在内容末尾追加可选的 EOS。"""
    if return_padding:
        x, y, has_padding = get_batch(
            data=data,
            block_size=block_size,
            batch_size=batch_size,
            target_len=block_size,
            target_offset=0,
            pad_value=pad_value,
            return_padding=True,
        )
    else:
        x, y = get_batch(
            data=data,
            block_size=block_size,
            batch_size=batch_size,
            target_len=block_size,
            target_offset=0,
            pad_value=pad_value,
        )
        has_padding = False
    if eos_id is not None:
        y = torch.cat(
            [
                y,
                torch.full((batch_size, 1), eos_id, dtype=y.dtype, device=y.device),
            ],
            dim=1,
        )
    if return_padding:
        return x, y, has_padding
    return x, y
