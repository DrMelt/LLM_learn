import torch
from torch import nn

from .vector_projections import SharedWeightProjection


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


class BottleneckFeedForward(nn.Module):
    """瓶颈前馈网络：先投影到中间维度，再升维激活，最后投影回原维度。

    维度路径：``n_embd -> middle_dim -> active_nums -> middle_dim -> n_embd``。
    两端投影互逆且共享权重，均不带偏置。
    """

    def __init__(self, n_embd: int, middle_dim: int, active_nums: int):
        super().__init__()
        self.projection = SharedWeightProjection(n_embd, middle_dim)
        self.layers = nn.Sequential(
            nn.Linear(middle_dim, active_nums),
            nn.SiLU(),
            nn.Linear(active_nums, middle_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.projection.a_to_b(x)
        x = self.layers(x)
        return self.projection.b_to_a(x)
