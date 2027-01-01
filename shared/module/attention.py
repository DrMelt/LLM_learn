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


def merge_causal_mask(attn_mask: torch.Tensor, length: int) -> torch.Tensor:
    """把加性/布尔掩码与同长度因果掩码合并，供多层共享避免逐层重复构造。"""
    if attn_mask.dtype == torch.bool:
        return attn_mask & _causal_mask(length, length, attn_mask.device, torch.bool)
    causal = _causal_mask(length, length, attn_mask.device, attn_mask.dtype)
    return attn_mask + causal


def key_mask_to_attn_mask(
    key_mask: torch.Tensor,
    key_mask_strength: float = 1.0,
) -> torch.Tensor:
    """把逐键布尔或概率掩码转换为可复用的 SDPA 原生掩码。"""
    if key_mask_strength < 0.0:
        raise ValueError("strength 不能为负")
    if key_mask.dtype == torch.bool:
        # 布尔掩码保持布尔：SDPA 优先走原生掩码路径，避免物化浮点偏置
        return key_mask.unsqueeze(1).unsqueeze(1)
    return mask_bias(key_mask, strength=key_mask_strength)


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
    return key_mask_to_attn_mask(key_mask, key_mask_strength)


def _match_mask_dtype(
    attn_mask: torch.Tensor | None,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """浮点加性掩码需与 query 同 dtype，布尔掩码保持不变。"""
    if attn_mask is None or attn_mask.dtype == torch.bool or attn_mask.dtype == dtype:
        return attn_mask
    return attn_mask.to(dtype=dtype)


def _sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None,
    *,
    is_causal: bool = False,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """调用 SDPA；若后端不接受布尔掩码，则回退为兼容的加性掩码。"""
    try:
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            is_causal=is_causal,
            enable_gqa=enable_gqa,
        )
    except torch.OutOfMemoryError:
        # 显存不足不是“不支持布尔掩码”，直接向上抛出，避免二次分配掩盖 OOM
        raise
    except (RuntimeError, NotImplementedError):
        if attn_mask is None or attn_mask.dtype != torch.bool:
            raise
        additive = torch.zeros(
            attn_mask.shape,
            dtype=q.dtype,
            device=attn_mask.device,
        )
        # 用 -inf 保持布尔掩码语义：全屏蔽行与布尔掩码一致输出 0
        additive.masked_fill_(~attn_mask, float("-inf"))
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=additive,
            is_causal=is_causal,
            enable_gqa=enable_gqa,
        )


def _validate_head_config(
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    """校验 query 头数、kv 头数与每头维度，要求 q 头数能被 kv 头数整除。"""
    if num_q_heads < 1 or num_kv_heads < 1 or head_dim < 1:
        raise ValueError("num_q_heads、num_kv_heads 与 head_dim 必须大于 0")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads 必须能被 num_kv_heads 整除")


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


def _split_heads(t: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    B, T, _ = t.shape
    return t.view(B, T, num_heads, head_dim).transpose(1, 2)


def _merge_heads(t: torch.Tensor) -> torch.Tensor:
    B, _, T, _ = t.shape
    return t.transpose(1, 2).reshape(B, T, -1)


class CausalSelfAttention(nn.Module):
    """带因果掩码的多头自注意力：qkv 融合为单次投影，多头一次 SDPA 完成。

    ``num_q_heads`` 为 query 头数，``num_kv_heads`` 为 key/value 头数；
    q 头数须能被 kv 头数整除以支持 GQA，二者相等时退化为标准 MHA。
    """

    def __init__(
        self,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        n_embd: int,
    ):
        super().__init__()
        _validate_head_config(num_q_heads, num_kv_heads, head_dim)
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_dim = num_q_heads * head_dim
        self.kv_dim = num_kv_heads * head_dim
        self.qkv_projection = nn.Linear(
            n_embd,
            self.q_dim + 2 * self.kv_dim,
            bias=False,
        )
        self.output_projection = nn.Linear(self.q_dim, n_embd, bias=False)
        self._enable_gqa = num_q_heads != num_kv_heads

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
        q, k, v = self.qkv_projection(x).split(
            (self.q_dim, self.kv_dim, self.kv_dim),
            dim=-1,
        )
        q = _split_heads(q, self.num_q_heads, self.head_dim)
        k = _split_heads(k, self.num_kv_heads, self.head_dim)
        v = _split_heads(v, self.num_kv_heads, self.head_dim)
        attn_mask = _match_mask_dtype(
            _resolve_attn_mask(attn_mask, key_mask, key_mask_strength),
            q.dtype,
        )
        if attn_mask is not None and is_causal:
            attn_mask = merge_causal_mask(attn_mask, T)
            is_causal = False
        out = _sdpa(
            q,
            k,
            v,
            attn_mask,
            is_causal=is_causal,
            enable_gqa=self._enable_gqa,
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
        q, k, v = self.qkv_projection(x).split(
            (self.q_dim, self.kv_dim, self.kv_dim),
            dim=-1,
        )
        q = _split_heads(q, self.num_q_heads, self.head_dim)
        k = _split_heads(k, self.num_kv_heads, self.head_dim)
        v = _split_heads(v, self.num_kv_heads, self.head_dim)
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        # 当前位置位于序列末尾，对已有前缀全可见，无需因果掩码
        out = _sdpa(
            q,
            k,
            v,
            _match_mask_dtype(
                _resolve_attn_mask(attn_mask, key_mask, key_mask_strength),
                q.dtype,
            ),
            enable_gqa=self._enable_gqa,
        )
        return self.output_projection(_merge_heads(out)), (k, v)


class BidirectionalSelfAttention(nn.Module):
    """无因果掩码的多头自注意力，投影融合为单个 qkv 线性层。

    ``num_q_heads`` 为 query 头数，``num_kv_heads`` 为 key/value 头数；
    q 头数须能被 kv 头数整除以支持 GQA，二者相等时退化为标准 MHA。
    """

    def __init__(
        self,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        n_embd: int,
    ):
        super().__init__()
        _validate_head_config(num_q_heads, num_kv_heads, head_dim)
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_dim = num_q_heads * head_dim
        self.kv_dim = num_kv_heads * head_dim
        self.qkv_projection = nn.Linear(
            n_embd,
            self.q_dim + 2 * self.kv_dim,
            bias=False,
        )
        self.output_projection = nn.Linear(self.q_dim, n_embd, bias=False)
        self._enable_gqa = num_q_heads != num_kv_heads

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,
        key_mask_strength: float = 1.0,
    ) -> torch.Tensor:
        """``attn_mask`` 为 SDPA 原生掩码，``key_mask`` 为逐键布尔或概率掩码。"""
        q, k, v = self.qkv_projection(x).split(
            (self.q_dim, self.kv_dim, self.kv_dim),
            dim=-1,
        )
        q = _split_heads(q, self.num_q_heads, self.head_dim)
        k = _split_heads(k, self.num_kv_heads, self.head_dim)
        v = _split_heads(v, self.num_kv_heads, self.head_dim)
        out = _sdpa(
            q,
            k,
            v,
            _match_mask_dtype(
                _resolve_attn_mask(attn_mask, key_mask, key_mask_strength),
                q.dtype,
            ),
            enable_gqa=self._enable_gqa,
        )
        return self.output_projection(_merge_heads(out))


def _apply_value_gate(
    values: torch.Tensor, value_gate: torch.Tensor | None
) -> torch.Tensor:
    """用逐键概率门控缩放 value，不改变注意力打分分布。"""
    if value_gate is None:
        return values
    gate = value_gate.to(device=values.device, dtype=values.dtype)
    if gate.dim() == 2:
        gate = gate[:, None, :, None]
    elif gate.dim() == 4:
        gate = gate.transpose(-1, -2)
    else:
        raise ValueError("value_gate 形状应为 (B, T) 或 (B, 1, 1, T)")
    return values * gate


class CrossAttention(nn.Module):
    """以序列 b 为 query、序列 a 为 key 与 value 的多头注意力。

    ``num_q_heads`` 为 query 头数，``num_kv_heads`` 为 key/value 头数；
    q 头数须能被 kv 头数整除以支持 GQA，二者相等时退化为标准 MHA。
    ``value_gate`` 为可选的逐键乘法门控（形状 ``(B, T)``），在 softmax
    之后缩放 value 通道，与 QK 打分解耦。
    """

    def __init__(
        self,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        a_embd: int,
        b_embd: int,
    ):
        super().__init__()
        _validate_head_config(num_q_heads, num_kv_heads, head_dim)
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_dim = num_q_heads * head_dim
        self.kv_dim = num_kv_heads * head_dim
        self.query_projection = nn.Linear(b_embd, self.q_dim, bias=False)
        self.key_value_projection = nn.Linear(a_embd, 2 * self.kv_dim, bias=False)
        self.output_projection = nn.Linear(self.q_dim, b_embd, bias=False)
        self._enable_gqa = num_q_heads != num_kv_heads

    def project_key_value(self, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k, v = self.key_value_projection(a).split(
            (self.kv_dim, self.kv_dim),
            dim=-1,
        )
        return (
            _split_heads(k, self.num_kv_heads, self.head_dim),
            _split_heads(v, self.num_kv_heads, self.head_dim),
        )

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
        """硬掩码前向，可选双路径软掩码反向。

        ``attn_mask`` 为 SDPA 原生掩码，``key_mask`` 为对序列 a 的逐键硬掩码。
        ``soft_key_log_mask`` 为对数存活概率，软路径用乘法值门控
        ``exp(soft_key_log_mask * strength)`` 缩放 value 通道构造；前向严格等于
        硬路径，反向经软路径回传梯度（含 stop logits）。

        相比加性 ``log_mask_bias``，值门控不改变 QK 打分，且不会在注意力分布
        饱和时把停止头梯度压到消失。
        """
        q = _split_heads(
            self.query_projection(b),
            self.num_q_heads,
            self.head_dim,
        )
        k, v = self.project_key_value(a)
        v = _apply_value_gate(v, value_gate)
        hard_out = _sdpa(
            q,
            k,
            v,
            _match_mask_dtype(
                _resolve_attn_mask(attn_mask, key_mask, key_mask_strength),
                q.dtype,
            ),
            enable_gqa=self._enable_gqa,
        )
        if soft_key_log_mask is None:
            out = hard_out
        else:
            soft_gate = torch.exp(soft_key_log_mask.float() * key_mask_strength)
            soft_out = _sdpa(
                q,
                k,
                _apply_value_gate(v, soft_gate),
                None,
                enable_gqa=self._enable_gqa,
            )
            # 前向严格等于硬路径，反向仅经软路径回传梯度（含 stop logits）
            out = soft_out + (hard_out - soft_out).detach()
        return self.output_projection(_merge_heads(out))

    def forward_cached(
        self,
        b: torch.Tensor,
        kv: tuple[torch.Tensor, torch.Tensor],
        attn_mask: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,
        key_mask_strength: float = 1.0,
        value_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``attn_mask`` 为 SDPA 原生掩码，``key_mask`` 为对缓存 key 的逐键掩码。"""
        q = _split_heads(
            self.query_projection(b),
            self.num_q_heads,
            self.head_dim,
        )
        out = _sdpa(
            q,
            kv[0],
            _apply_value_gate(kv[1], value_gate),
            _match_mask_dtype(
                _resolve_attn_mask(attn_mask, key_mask, key_mask_strength),
                q.dtype,
            ),
            enable_gqa=self._enable_gqa,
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
