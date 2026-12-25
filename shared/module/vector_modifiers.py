import torch
from torch import nn

from .vector_projections import SharedWeightProjection


class AdaptiveVectorModifier(nn.Module):
    """用输入生成小矩阵作用于特征，把修改量投影回输入维度后与输入相加。"""

    def __init__(self, vector_dim: int, modifier_dim: int):
        super().__init__()
        self.vector_dim = vector_dim
        self.modifier_dim = modifier_dim

        self.matrix_generator = nn.Sequential(
            nn.Linear(modifier_dim, modifier_dim * 4),
            nn.SiLU(),
            nn.Linear(modifier_dim * 4, modifier_dim * modifier_dim),
        )
        self.shared_projection = SharedWeightProjection(vector_dim, modifier_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pre_shape = x.shape[:-1]
        x = x.view(-1, self.vector_dim)
        # (..., vector_dim) -> (..., feature_dim)
        features = self.shared_projection.a_to_b(x)
        # (..., feature_dim) -> (..., feature_dim, feature_dim)
        modifier_matrix = self.matrix_generator(features).view(
            -1, self.modifier_dim, self.modifier_dim
        )
        # (..., feature_dim, feature_dim) @ (..., feature_dim) -> (..., feature_dim)
        features = torch.matmul(modifier_matrix, features.unsqueeze(-1)).squeeze(-1)
        # (..., feature_dim) -> (..., vector_dim)
        modified_features = self.shared_projection.b_to_a(features)
        x = x + modified_features
        return x.view(pre_shape + (self.vector_dim,))


class ForgetGateProjection(nn.Module):
    """遗忘门投影：用 Tanh 门与共享权重的升降维投影控制 inference_vec 的保留比例。"""

    def __init__(self, vec_dim: int):
        super().__init__()

        self.forget_gate = nn.Sequential(nn.Linear(vec_dim, vec_dim), nn.Tanh())
        self.projection = SharedWeightProjection(vec_dim, vec_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        forget_factor = self.forget_gate(x)
        x = self.projection.a_to_b(x)
        x = x * forget_factor
        x = self.projection.b_to_a(x)
        return x
