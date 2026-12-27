import torch
from torch import nn
from torch.nn import functional as F

from .attention_masks import mask_bias

_CAUSAL_MASK_CACHE: dict[tuple[int, int, torch.device, torch.dtype], torch.Tensor] = {}


def _causal_mask(
    length: int,
    source_length: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    key = (length, source_length, device, dtype)
    cached = _CAUSAL_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    causal = torch.ones((length, source_length), dtype=torch.bool, device=device).tril()
    if dtype == torch.bool:
        mask = causal
    else:
        mask = torch.zeros((length, source_length), dtype=dtype, device=device)
        mask.masked_fill_(~causal, float("-inf"))
    if len(_CAUSAL_MASK_CACHE) >= 512:
        _CAUSAL_MASK_CACHE.clear()
    _CAUSAL_MASK_CACHE[key] = mask
    return mask


def _resolve_attn_mask(
    attn_mask: torch.Tensor | None,
    key_mask: torch.Tensor | None,
    key_mask_strength: float = 1.0,
) -> torch.Tensor | None:
    """返回 SDPA 原生掩码；``key_mask`` 是逐键布尔或概率掩码。"""
    if key_mask is None:
        return attn_mask
    if attn_mask is not None:
        raise ValueError("attn_mask 与 key_mask 不能同时提供")
    return mask_bias(key_mask, strength=key_mask_strength)


def _match_mask_dtype(
    attn_mask: torch.Tensor | None,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """浮点加性掩码需与 query 同 dtype，布尔掩码保持不变。"""
    if attn_mask is None or attn_mask.dtype == torch.bool or attn_mask.dtype == dtype:
        return attn_mask
    return attn_mask.to(dtype=dtype)


class CrossAttentionHead(nn.Module):
    """序列 a 直接作为 key 与 value 的单头跨序列注意力。"""

    def __init__(self, a_dim: int, b_dim: int):
        super().__init__()
        self.a_dim = a_dim
        self.query_projection = nn.Linear(b_dim, a_dim, bias=False)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        q = self.query_projection(b)  # (B, b_size, a_dim)
        wei = q @ a.transpose(
            -2, -1
        )  # (B, b_size, a_dim) @ (B, a_dim, a_size) -> (B, b_size, a_size)
        wei = F.softmax(wei * self.a_dim**-0.5, dim=-1)  # (B, b_size, a_size)
        out = wei @ a  # (B, b_size, a_size) @ (B, a_size, a_dim) -> (B, b_size, a_dim)
        return out


def _split_heads(t: torch.Tensor, num_heads: int, head_size: int) -> torch.Tensor:
    B, T, _ = t.shape
    return t.view(B, T, num_heads, head_size).transpose(1, 2)


def _merge_heads(t: torch.Tensor) -> torch.Tensor:
    B, _, T, _ = t.shape
    return t.transpose(1, 2).reshape(B, T, -1)


class CausalSelfAttention(nn.Module):
    """带因果掩码的多头自注意力：qkv 融合为单次投影，多头一次 SDPA 完成。"""

    def __init__(self, num_heads: int, head_size: int, n_embd: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.inner_dim = num_heads * head_size
        self.qkv_projection = nn.Linear(n_embd, 3 * self.inner_dim, bias=False)
        self.output_projection = nn.Linear(self.inner_dim, n_embd, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = True,
        key_mask: torch.Tensor | None = None,
        key_mask_strength: float = 1.0,
    ) -> torch.Tensor:
        """``attn_mask`` 为 SDPA 原生掩码，``key_mask`` 为逐键布尔或概率掩码。"""
        T = x.shape[1]
        q, k, v = self.qkv_projection(x).split(self.inner_dim, dim=-1)
        q = _split_heads(q, self.num_heads, self.head_size)
        k = _split_heads(k, self.num_heads, self.head_size)
        v = _split_heads(v, self.num_heads, self.head_size)
        attn_mask = _match_mask_dtype(
            _resolve_attn_mask(attn_mask, key_mask, key_mask_strength),
            q.dtype,
        )
        if attn_mask is not None and is_causal:
            causal_mask = _causal_mask(T, T, x.device, attn_mask.dtype)
            if attn_mask.dtype == torch.bool:
                attn_mask = attn_mask & causal_mask
            else:
                attn_mask = attn_mask + causal_mask
            is_causal = False
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=is_causal
        )
        return self.output_projection(_merge_heads(out))

    def forward_step(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None,
        attn_mask: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,
        key_mask_strength: float = 1.0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """增量前向：x 为单个位置 (B, 1, C)，返回输出与更新后的 (k, v) 缓存。"""
        q, k, v = self.qkv_projection(x).split(self.inner_dim, dim=-1)
        q = _split_heads(q, self.num_heads, self.head_size)
        k = _split_heads(k, self.num_heads, self.head_size)
        v = _split_heads(v, self.num_heads, self.head_size)
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        # 当前位置位于序列末尾，对已有前缀全可见，无需因果掩码
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=_match_mask_dtype(
                _resolve_attn_mask(attn_mask, key_mask, key_mask_strength),
                q.dtype,
            ),
        )
        return self.output_projection(_merge_heads(out)), (k, v)


class BidirectionalSelfAttention(nn.Module):
    """无因果掩码的多头自注意力，投影融合为单个 qkv 线性层。"""

    def __init__(self, num_heads: int, head_size: int, n_embd: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.inner_dim = num_heads * head_size
        self.qkv_projection = nn.Linear(n_embd, 3 * self.inner_dim, bias=False)
        self.output_projection = nn.Linear(self.inner_dim, n_embd, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,
        key_mask_strength: float = 1.0,
    ) -> torch.Tensor:
        """``attn_mask`` 为 SDPA 原生掩码，``key_mask`` 为逐键布尔或概率掩码。"""
        q, k, v = self.qkv_projection(x).split(self.inner_dim, dim=-1)
        q = _split_heads(q, self.num_heads, self.head_size)
        k = _split_heads(k, self.num_heads, self.head_size)
        v = _split_heads(v, self.num_heads, self.head_size)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=_match_mask_dtype(
                _resolve_attn_mask(attn_mask, key_mask, key_mask_strength),
                q.dtype,
            ),
        )
        return self.output_projection(_merge_heads(out))


class CrossAttention(nn.Module):
    """以序列 b 为 query、序列 a 为 key 与 value 的多头注意力。"""

    def __init__(self, num_heads: int, head_size: int, a_embd: int, b_embd: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.inner_dim = num_heads * head_size
        self.query_projection = nn.Linear(b_embd, self.inner_dim, bias=False)
        self.key_value_projection = nn.Linear(a_embd, 2 * self.inner_dim, bias=False)
        self.output_projection = nn.Linear(self.inner_dim, b_embd, bias=False)

    def project_key_value(self, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k, v = self.key_value_projection(a).split(self.inner_dim, dim=-1)
        return (
            _split_heads(k, self.num_heads, self.head_size),
            _split_heads(v, self.num_heads, self.head_size),
        )

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,
        key_mask_strength: float = 1.0,
    ) -> torch.Tensor:
        """``attn_mask`` 为 SDPA 原生掩码，``key_mask`` 为对序列 a 的逐键掩码。"""
        q = _split_heads(self.query_projection(b), self.num_heads, self.head_size)
        k, v = self.project_key_value(a)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=_match_mask_dtype(
                _resolve_attn_mask(attn_mask, key_mask, key_mask_strength),
                q.dtype,
            ),
        )
        return self.output_projection(_merge_heads(out))

    def forward_cached(
        self,
        b: torch.Tensor,
        kv: tuple[torch.Tensor, torch.Tensor],
        attn_mask: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,
        key_mask_strength: float = 1.0,
    ) -> torch.Tensor:
        """``attn_mask`` 为 SDPA 原生掩码，``key_mask`` 为对缓存 key 的逐键掩码。"""
        q = _split_heads(self.query_projection(b), self.num_heads, self.head_size)
        out = F.scaled_dot_product_attention(
            q,
            kv[0],
            kv[1],
            attn_mask=_match_mask_dtype(
                _resolve_attn_mask(attn_mask, key_mask, key_mask_strength),
                q.dtype,
            ),
        )
        return self.output_projection(_merge_heads(out))


class SingleHeadCrossAttention(nn.Module):
    """单头轻量跨序列注意力，序列 a 直接作为 key 与 value。"""

    def __init__(self, a_embd: int, b_embd: int):
        super().__init__()
        self.attention_head = CrossAttentionHead(a_embd, b_embd)
        self.output_projection = nn.Linear(a_embd, b_embd, bias=False)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        out = self.attention_head(a, b)  # (B, b_size, a_dim)
        out = self.output_projection(out)  # (B, b_size, b_embd)
        return out
