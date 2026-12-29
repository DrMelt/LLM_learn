import importlib
from contextlib import suppress

import torch


def _detect_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    # torch_musa 为可选第三方后端，导入后才会注册 torch.musa
    with suppress(Exception):
        importlib.import_module("torch_musa")
    musa = getattr(torch, "musa", None)
    is_available = getattr(musa, "is_available", None)
    if callable(is_available):
        with suppress(Exception):
            if is_available():
                return torch.device("musa")
    return torch.device("cpu")


DEVICE: torch.device = _detect_device()
