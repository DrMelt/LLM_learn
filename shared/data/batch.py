import torch

from shared.device import DEVICE


def get_batch(
    data: list[torch.Tensor],
    block_size: int,
    batch_size: int,
    target_len: int,
    target_offset: int,
    pad_value: int = 0,
):
    """条目级采样：从 list[torch.Tensor] 中随机选条目，再在条目内随机位置采样。
    若条目长度不足，则用 ``pad_value`` 填充至所需长度。

    采用向量化批量采样：预分配 GPU 张量，减少 Python 循环开销与 CPU-GPU 同步。
    """
    entries: list[torch.Tensor] = data
    min_len = max(block_size, target_offset + target_len)
    num_entries = len(entries)

    # 预分配目标张量，避免后续 stack + to(DEVICE) 的二次拷贝
    x = torch.full((batch_size, block_size), pad_value, dtype=torch.long)
    y = torch.full((batch_size, target_len), pad_value, dtype=torch.long)

    for i in range(batch_size):
        # 向量化随机选条目，避免 random.choice 的 Python 开销
        idx = int(torch.randint(num_entries, (1,)).item())
        entry = entries[idx]
        entry_len = entry.size(0)

        if entry_len >= min_len:
            # 长度足够，随机采样起始位置
            max_start_idx = entry_len - min_len + 1
            start = int(torch.randint(max_start_idx, (1,)).item())
            x[i] = entry[start : start + block_size]
            y[i] = entry[start + target_offset : start + target_offset + target_len]
        else:
            # 长度不足，在开头用 pad_value 填充
            pad_len = min_len - entry_len
            padded = torch.cat(
                [
                    torch.full((pad_len,), pad_value, dtype=entry.dtype),
                    entry,
                ]
            )
            x[i] = padded[:block_size]
            y[i] = padded[target_offset : target_offset + target_len]

    return x.to(DEVICE), y.to(DEVICE)