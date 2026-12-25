import torch
from torch import nn


class FeedForward(nn.Module):
    """前馈网络：线性升维、SiLU 激活、线性降维。"""

    def __init__(self, n_embd: int, active_nums: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_embd, active_nums),
            nn.SiLU(),
            nn.Linear(active_nums, n_embd, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
