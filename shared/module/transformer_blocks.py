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
    """Transformer 块：带因果掩码的注意力与前馈网络，二者均为残差连接。"""

    def __init__(self, n_embd: int, n_head: int):
        super().__init__()

        self.attention = CausalSelfAttention(
            num_heads=n_head,
            head_size=n_embd // n_head,
            n_embd=n_embd,
        )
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
            x,
            attn_mask=attn_mask,
            is_causal=is_causal,
            key_mask=key_mask,
            key_mask_strength=key_mask_strength,
        )
        x = x + self.feed_forward(x)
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
            x,
            kv_cache,
            attn_mask,
            key_mask=key_mask,
            key_mask_strength=key_mask_strength,
        )
        x = x + attn_out
        x = x + self.feed_forward(x)
        return x, kv


class CrossAttentionBlock(nn.Module):
    """跨序列注意力块：用序列 a 的信息更新序列 b 的表示。"""

    def __init__(self, a_embd: int, b_embd: int, n_head: int, head_size: int):
        super().__init__()

        self.attention = CrossAttention(
            num_heads=n_head,
            head_size=head_size,
            a_embd=a_embd,
            b_embd=b_embd,
        )
        self.feed_forward = FeedForward(n_embd=b_embd, active_nums=2 * b_embd)

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,
        key_mask_strength: float = 1.0,
    ) -> torch.Tensor:
        """``attn_mask`` 为 SDPA 原生掩码，``key_mask`` 为对序列 a 的逐键掩码。"""
        b = b + self.attention(
            a,
            b,
            attn_mask=attn_mask,
            key_mask=key_mask,
            key_mask_strength=key_mask_strength,
        )
        b = b + self.feed_forward(b)
        return b


class DecoderBlock(nn.Module):
    """共享解码器块：因果自注意力、对源记忆的交叉注意力、前馈网络。"""

    def __init__(self, n_embd: int, n_head: int):
        super().__init__()

        self.self_attention = CausalSelfAttention(
            num_heads=n_head,
            head_size=n_embd // n_head,
            n_embd=n_embd,
        )
        self.cross_attention = CrossAttention(
            num_heads=n_head,
            head_size=n_embd // n_head,
            a_embd=n_embd,
            b_embd=n_embd,
        )
        self.feed_forward = FeedForward(n_embd=n_embd, active_nums=4 * n_embd)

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
    ) -> torch.Tensor:
        """``*_attn_mask`` 为 SDPA 原生掩码，``*_key_mask`` 为逐键布尔或概率掩码。"""
        x = x + self.self_attention(
            x,
            attn_mask=self_attn_mask,
            is_causal=True,
            key_mask=self_key_mask,
            key_mask_strength=self_key_mask_strength,
        )
        x = x + self.cross_attention(
            memory,
            x,
            attn_mask=cross_attn_mask,
            key_mask=cross_key_mask,
            key_mask_strength=cross_key_mask_strength,
        )
        x = x + self.feed_forward(x)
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
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """增量解码一步：x 为 (B, 1, C)，cross_kv 已由整段 memory 预计算。"""
        attn_out, new_self_kv = self.self_attention.forward_step(
            x,
            self_kv,
            self_attn_mask,
            key_mask=self_key_mask,
            key_mask_strength=self_key_mask_strength,
        )
        x = x + attn_out
        x = x + self.cross_attention.forward_cached(
            x,
            cross_kv,
            attn_mask=cross_attn_mask,
            key_mask=cross_key_mask,
            key_mask_strength=cross_key_mask_strength,
        )
        x = x + self.feed_forward(x)
        return x, new_self_kv


class SingleHeadCrossAttentionBlock(nn.Module):
    """轻量跨序列注意力块：序列 a 不经过 key 与 value 的投影直接参与注意力。"""

    def __init__(self, a_embd: int, b_embd: int):
        super().__init__()

        self.attention = SingleHeadCrossAttention(
            a_embd=a_embd,
            b_embd=b_embd,
        )
        self.feed_forward = FeedForward(n_embd=b_embd, active_nums=4 * b_embd)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        b = b + self.attention(a, b)
        b = b + self.feed_forward(b)
        return b


class BidirectionalAttentionBlock(nn.Module):
    """无因果掩码的自注意力块。"""

    def __init__(self, n_embd: int, n_head: int, head_size: int):
        super().__init__()

        self.self_attention = BidirectionalSelfAttention(
            num_heads=n_head,
            head_size=head_size,
            n_embd=n_embd,
        )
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
            x,
            attn_mask=attn_mask,
            key_mask=key_mask,
            key_mask_strength=key_mask_strength,
        )
        x = x + self.feed_forward(added)
        return x
