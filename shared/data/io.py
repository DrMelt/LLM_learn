from pathlib import Path
from typing import Any, cast

import torch


def load_torch_mmap(path: Path) -> Any:
    """加载 torch.save 保存的对象，优先 mmap 以避免整份数据常驻内存。"""
    try:
        return torch.load(path, weights_only=False, mmap=True)
    except (RuntimeError, ValueError):
        # 旧版非 zip 序列化格式不支持 mmap，退回普通加载
        return torch.load(path, weights_only=False)


def load_data_tensors(path: Path) -> list[torch.Tensor]:
    """加载 torch.save 保存的张量列表，优先 mmap 以避免整份数据常驻内存。"""
    return cast(list[torch.Tensor], load_torch_mmap(path))
