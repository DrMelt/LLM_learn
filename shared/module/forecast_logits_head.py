import torch
from torch import nn

from ..device import DEVICE
from .attention import CrossAttention


class ForecastLogitsHead(nn.Module):
    """把 inference_vec 解码为各 forecast step 的字符分布。"""

    def __init__(
        self,
        infer_embd_dim: int,
        token_dim: int,
        vocab_size: int,
        forecast_steps: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
    ):
        super().__init__()
        self.forecast_steps = forecast_steps
        # forecast step 的位置嵌入生成注意力 query (forecast_steps, token_dim)
        self.step_embedding = nn.Embedding(forecast_steps, token_dim)
        # 用 ``CrossAttention`` 从 ``inference_vec`` 中抽取 forecast_steps 个输出
        self.cross_attention = CrossAttention(
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            a_embd=infer_embd_dim,
            b_embd=token_dim,
        )
        self.output_projection = nn.Linear(token_dim, vocab_size, bias=False)

    def forward(self, inference_vec: torch.Tensor) -> torch.Tensor:
        # inference_vec: (B, inference_vec 个数, infer_embd_dim)
        B = inference_vec.shape[0]

        positions = torch.arange(
            self.forecast_steps, device=DEVICE
        )  # (forecast_steps, token_dim)
        query_vec = (
            self.step_embedding(positions).unsqueeze(0).expand(B, -1, -1)
        )  # (B, forecast_steps, token_dim)
        attended_vec = self.cross_attention(
            inference_vec, query_vec
        )  # (B, forecast_steps, token_dim)
        return self.output_projection(attended_vec)  # (B, forecast_steps, vocab_size)
