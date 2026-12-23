import torch
from torch import nn
from torch.nn import functional as F


class EfficientVectorRegularizer(nn.Module):
    """对有效高效向量做方差下限、协方差解耦与范数约束。"""

    def __init__(
        self,
        variance_weight: float,
        covariance_weight: float,
        norm_weight: float,
        variance_target: float,
    ):
        super().__init__()
        self.variance_weight = variance_weight
        self.covariance_weight = covariance_weight
        self.norm_weight = norm_weight
        self.variance_target = variance_target

    def forward(
        self, z: torch.Tensor, valid_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        valid_z = z[valid_mask]
        if valid_z.shape[0] < 2:
            zero = z.new_zeros(())
            return zero, zero, zero, zero

        std = torch.sqrt(valid_z.var(dim=0, unbiased=False) + 1e-4)
        variance = F.relu(self.variance_target - std).mean()

        centered = valid_z - valid_z.mean(dim=0, keepdim=True)
        covariance = centered.t() @ centered / (valid_z.shape[0] - 1)
        off_diagonal = covariance - torch.diag_embed(covariance.diagonal())
        covariance_loss = off_diagonal.pow(2).sum() / z.shape[-1]

        norm = valid_z.norm(dim=-1).mean()

        total = (
            self.variance_weight * variance
            + self.covariance_weight * covariance_loss
            + self.norm_weight * norm
        )
        return total, variance, covariance_loss, norm
