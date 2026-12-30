import torch
from torch import nn

from .attention import (
    BidirectionalSelfAttention,
    CausalSelfAttention,
    CrossAttention,
    SingleHeadCrossAttention,
)
from .feed_forward import FeedForward


class CausalTransformerBlock(nn.Module):
    """Pre-LN Transformer 块：带因果掩码的注意力与前馈网络，二者均为残差连接。

    ``num_q_heads`` 为 query 头数，``num_kv_heads`` 为 key/value 头数；
    注意力与前馈子层前各有一层 LayerNorm，防止残差流范数随层数膨胀。
    """

    def __init__(
        self,
        n_embd: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
    ):
        super().__init__()

        self.attention_norm = nn.LayerNorm(n_embd)
        self.attention = CausalSelfAttention(
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            n_embd=n_embd,
        )
        self.feed_forward_norm = nn.LayerNorm(n_embd)
        self.feed_forward = FeedForward(n_embd=n_embd, active_nums=4 * n_embd)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = True,
        key_mask: torch.Tensor | None = None,
        key_mask_strength: float = 1.0,
    ) -> torch.Tensor:
        """``attn_mask`` 为 SDPA 原生掩码，``key_mask`` 为逐键布尔或概率掩码。"""
        x = x + self.attention(
            self.attention_norm(x),
            attn_mask=attn_mask,
            is_causal=is_causal,
            key_mask=key_mask,
            key_mask_strength=key_mask_strength,
        )
        x = x + self.feed_forward(self.feed_forward_norm(x))
        return x

    def forward_step(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None,
        attn_mask: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,
        key_mask_strength: float = 1.0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, kv = self.attention.forward_step(
            self.attention_norm(x),
            kv_cache,
            attn_mask,
            key_mask=key_mask,
            key_mask_strength=key_mask_strength,
        )
        x = x + attn_out
        x = x + self.feed_forward(self.feed_forward_norm(x))
        return x, kv


class CrossAttentionBlock(nn.Module):
    """Pre-LN 跨序列注意力块：用序列 a 的信息更新序列 b 的表示。"""

    def __init__(
        self,
        a_embd: int,
        b_embd: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
    ):
        super().__init__()

        self.attention_norm = nn.LayerNorm(b_embd)
        self.attention = CrossAttention(
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            a_embd=a_embd,
            b_embd=b_embd,
        )
        self.feed_forward_norm = nn.LayerNorm(b_embd)
        self.feed_forward = FeedForward(n_embd=b_embd, active_nums=2 * b_embd)

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,
        key_mask_strength: float = 1.0,
        value_gate: torch.Tensor | None = None,
        soft_key_log_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``attn_mask`` 为 SDPA 原生掩码，``key_mask`` 为对序列 a 的逐键掩码。"""
        b = b + self.attention(
            a,
            self.attention_norm(b),
            attn_mask=attn_mask,
            key_mask=key_mask,
            key_mask_strength=key_mask_strength,
            value_gate=value_gate,
            soft_key_log_mask=soft_key_log_mask,
        )
        b = b + self.feed_forward(self.feed_forward_norm(b))
        return b


class DecoderBlock(nn.Module):
    """Pre-LN 解码器块：交叉注意力、交叉前馈、因果自注意力、自注意力前馈。

    ``n_embd`` 为查询/残差宽度，``num_q_heads`` 为 query 头数，
    ``num_kv_heads`` 为 key/value 头数，``head_dim`` 为每头维度，
    ``memory_dim`` 为交叉注意力记忆宽度（默认等于 ``n_embd``）。
    四个子层各自先经过独立的 LayerNorm 再进入残差连接。
    """

    def __init__(
        self,
        n_embd: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        memory_dim: int | None = None,
    ):
        super().__init__()

        self.cross_attention_norm = nn.LayerNorm(n_embd)
        self.self_attention_norm = nn.LayerNorm(n_embd)
        self.self_attention = CausalSelfAttention(
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            n_embd=n_embd,
        )
        self.cross_attention = CrossAttention(
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            a_embd=n_embd if memory_dim is None else memory_dim,
            b_embd=n_embd,
        )
        self.feed_forward_cross_norm = nn.LayerNorm(n_embd)
        self.feed_forward_self_norm = nn.LayerNorm(n_embd)
        self.feed_forward_cross = FeedForward(n_embd=n_embd, active_nums=4 * n_embd)
        self.feed_forward_self = FeedForward(n_embd=n_embd, active_nums=4 * n_embd)

    def forward(
        self,
        memory: torch.Tensor,
        x: torch.Tensor,
        self_attn_mask: torch.Tensor | None = None,
        cross_attn_mask: torch.Tensor | None = None,
        self_key_mask: torch.Tensor | None = None,
        cross_key_mask: torch.Tensor | None = None,
        self_key_mask_strength: float = 1.0,
        cross_key_mask_strength: float = 1.0,
        cross_value_gate: torch.Tensor | None = None,
        cross_soft_key_log_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``*_attn_mask`` 为 SDPA 原生掩码，``*_key_mask`` 为逐键布尔或概率掩码。"""
        x = x + self.cross_attention(
            memory,
            self.cross_attention_norm(x),
            attn_mask=cross_attn_mask,
            key_mask=cross_key_mask,
            key_mask_strength=cross_key_mask_strength,
            value_gate=cross_value_gate,
            soft_key_log_mask=cross_soft_key_log_mask,
        )
        x = x + self.feed_forward_cross(self.feed_forward_cross_norm(x))
        x = x + self.self_attention(
            self.self_attention_norm(x),
            attn_mask=self_attn_mask,
            is_causal=True,
            key_mask=self_key_mask,
            key_mask_strength=self_key_mask_strength,
        )
        x = x + self.feed_forward_self(self.feed_forward_self_norm(x))
        return x

    def forward_step(
        self,
        x: torch.Tensor,
        self_kv: tuple[torch.Tensor, torch.Tensor] | None,
        cross_kv: tuple[torch.Tensor, torch.Tensor],
        self_attn_mask: torch.Tensor | None = None,
        cross_attn_mask: torch.Tensor | None = None,
        self_key_mask: torch.Tensor | None = None,
        cross_key_mask: torch.Tensor | None = None,
        self_key_mask_strength: float = 1.0,
        cross_key_mask_strength: float = 1.0,
        cross_value_gate: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """增量解码一步：x 为 (B, 1, C)，cross_kv 已由整段 memory 预计算。"""
        x = x + self.cross_attention.forward_cached(
            self.cross_attention_norm(x),
            cross_kv,
            attn_mask=cross_attn_mask,
            key_mask=cross_key_mask,
            key_mask_strength=cross_key_mask_strength,
            value_gate=cross_value_gate,
        )
        x = x + self.feed_forward_cross(self.feed_forward_cross_norm(x))
        attn_out, new_self_kv = self.self_attention.forward_step(
            self.self_attention_norm(x),
            self_kv,
            self_attn_mask,
            key_mask=self_key_mask,
            key_mask_strength=self_key_mask_strength,
        )
        x = x + attn_out
        x = x + self.feed_forward_self(self.feed_forward_self_norm(x))
        return x, new_self_kv


class SingleHeadCrossAttentionBlock(nn.Module):
    """Pre-LN 轻量跨序列注意力块：序列 a 不经过 key 与 value 的投影直接参与注意力。"""

    def __init__(self, a_embd: int, b_embd: int):
        super().__init__()

        self.attention_norm = nn.LayerNorm(b_embd)
        self.attention = SingleHeadCrossAttention(
            a_embd=a_embd,
            b_embd=b_embd,
        )
        self.feed_forward_norm = nn.LayerNorm(b_embd)
        self.feed_forward = FeedForward(n_embd=b_embd, active_nums=4 * b_embd)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        b = b + self.attention(a, self.attention_norm(b))
        b = b + self.feed_forward(self.feed_forward_norm(b))
        return b


class BidirectionalAttentionBlock(nn.Module):
    """Pre-LN 无因果掩码的自注意力块。"""

    def __init__(
        self,
        n_embd: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
    ):
        super().__init__()

        self.attention_norm = nn.LayerNorm(n_embd)
        self.self_attention = BidirectionalSelfAttention(
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            n_embd=n_embd,
        )
        self.feed_forward_norm = nn.LayerNorm(n_embd)
        self.feed_forward = FeedForward(n_embd=n_embd, active_nums=4 * n_embd)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,
        key_mask_strength: float = 1.0,
    ) -> torch.Tensor:
        """``attn_mask`` 为 SDPA 原生掩码，``key_mask`` 为逐键布尔或概率掩码。"""
        added = x + self.self_attention(
            self.attention_norm(x),
            attn_mask=attn_mask,
            key_mask=key_mask,
            key_mask_strength=key_mask_strength,
        )
        x = x + self.feed_forward(self.feed_forward_norm(added))
        return x
