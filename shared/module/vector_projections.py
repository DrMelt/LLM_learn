import torch
from torch import nn
from torch.nn import functional as F


class FeatureProjection(nn.Module):
    """把输入向量投影为特征向量：先降维再升维，末尾接 SiLU 激活。"""

    def __init__(self, input_dim: int, feature_dim: int):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, feature_dim // 4, bias=False),
            nn.Linear(feature_dim // 4, feature_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(x)


class SharedWeightProjection(nn.Module):
    """一对互逆的线性投影，两个方向共享同一个权重矩阵。"""

    def __init__(self, a_dim: int, b_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(b_dim, a_dim))
        nn.init.xavier_uniform_(self.weight)

    def a_to_b(self, a: torch.Tensor) -> torch.Tensor:
        # a: [..., a_dim] -> [..., b_dim]
        return F.linear(a, self.weight, bias=None)

    def b_to_a(self, b: torch.Tensor) -> torch.Tensor:
        # b: [..., b_dim] -> [..., a_dim]
        return F.linear(b, self.weight.t(), bias=None)
