import torch
from torch import nn
from torch.nn import functional as F

from .device import DEVICE


class FeatureActivation(nn.Module):
    """把输入向量映射为特征向量：先降维再升维，末尾接 SiLU 激活。"""

    def __init__(self, input_dim: int, feature_dim: int):
        super().__init__()
        self.activation = nn.Sequential(
            nn.Linear(input_dim, feature_dim // 4, bias=False),
            nn.Linear(feature_dim // 4, feature_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x)


class SharedWeightLinear(nn.Module):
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


class CharacterEmbedder(nn.Module):
    """字符嵌入与位置嵌入相加，``unembed`` 复用字符嵌入权重。

    位置索引按 ``arange_length`` 进制拆成多位数字，逐位查表后经 ``position_carry`` 累加，
    位置表因此只需要 ``arange_length`` 行即可覆盖更长序列。
    """

    def __init__(self, vocab_size: int, n_embd: int):
        super().__init__()
        self.arange_length = 2**4

        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(self.arange_length, n_embd)
        self.position_carry = nn.Linear(n_embd, n_embd, bias=False)

        self.unembeder = nn.Linear(n_embd, vocab_size, bias=False)
        self.unembeder.weight = self.token_embedding_table.weight

    def _positional_embedding(self, T: int) -> torch.Tensor:  # (1, T, C)
        base: int = self.arange_length

        # 按 base 进制拆位，最低位在前，至少保留一位
        temp: torch.Tensor = torch.arange(T, device=DEVICE, dtype=torch.long)  # （T,）
        digits: list[torch.Tensor] = []
        while True:
            digits.append(temp % base)
            temp = temp // base
            if temp.max().item() == 0:
                break

        # 从最高位开始，每经过一位先由 position_carry 传递上一位的状态
        digits = digits[::-1]
        C: int = self.position_embedding_table.embedding_dim
        state: torch.Tensor = torch.zeros((T, C), device=DEVICE)
        for idxs in digits:
            state = self.position_carry(state)
            state = state + self.position_embedding_table(idxs)

        # (1, T, C)，在 batch 维度上广播
        return state.unsqueeze(0)

    def _positional_embedding_reverse(self, T: int) -> torch.Tensor:
        pos_emb = self._positional_embedding(T)  # (1, T, C)
        return pos_emb.flip(dims=[1])

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.embed(idx)

    def embed(self, idx: torch.Tensor) -> torch.Tensor:
        _B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)  # (B,T,C)
        pos_emb = self._positional_embedding_reverse(T)
        x = tok_emb + pos_emb  # (B,T,C)
        return x

    def unembed(self, x: torch.Tensor) -> torch.Tensor:
        return self.unembeder(x)


class AdaptiveVectorModifier(nn.Module):
    """用输入生成小矩阵作用于特征，把修改量投影回输入维度后与输入相加。"""

    def __init__(self, vector_dim: int, modifier_dim: int):
        super().__init__()
        self.vector_dim = vector_dim
        self.modifier_dim = modifier_dim

        self.adaptive_matrix = nn.Sequential(
            nn.Linear(modifier_dim, modifier_dim * 4),
            nn.SiLU(),
            nn.Linear(modifier_dim * 4, modifier_dim * modifier_dim),
        )
        self.vector_map = SharedWeightLinear(vector_dim, modifier_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pre_shape = x.shape[:-1]
        x = x.view(-1, self.vector_dim)
        # (..., vector_dim) -> (..., feature_dim)
        features = self.vector_map.a_to_b(x)
        # (..., feature_dim) -> (..., feature_dim, feature_dim)
        adaptive_matrix = self.adaptive_matrix(features).view(
            -1, self.modifier_dim, self.modifier_dim
        )
        # (..., feature_dim, feature_dim) @ (..., feature_dim) -> (..., feature_dim)
        features = torch.matmul(adaptive_matrix, features.unsqueeze(-1)).squeeze(-1)
        # (..., feature_dim) -> (..., vector_dim)
        modified_features = self.vector_map.b_to_a(features)
        x = x + modified_features
        return x.view(pre_shape + (self.vector_dim,))


class ForgetModule(nn.Module):
    """遗忘模块：用 Tanh 门与共享权重的升降维投影控制 inference_vec 的保留比例。"""

    def __init__(self, vec_dim: int):
        super().__init__()

        self.forget_gate = nn.Sequential(nn.Linear(vec_dim, vec_dim), nn.Tanh())
        self.trans = SharedWeightLinear(vec_dim, vec_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fr = self.forget_gate(x)
        x = self.trans.a_to_b(x)
        x = x * fr
        x = self.trans.b_to_a(x)
        return x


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


class Head_A2B_Lite(nn.Module):
    """序列 a 直接作为 key 与 value 的单头跨序列注意力。"""

    def __init__(self, a_n_embd: int, b_n_embd: int):
        super().__init__()
        self.a_n_embd = a_n_embd
        self.query = nn.Linear(b_n_embd, a_n_embd, bias=False)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        q = self.query(b)  # (B, b_size, a_n_embd)
        wei = q @ a.transpose(
            -2, -1
        )  # (B, b_size, a_n_embd) @ (B, a_n_embd, a_size) -> (B, b_size, a_size)
        wei = F.softmax(wei * self.a_n_embd**-0.5, dim=-1)  # (B, b_size, a_size)
        out = (
            wei @ a
        )  # (B, b_size, a_size) @ (B, a_size, a_n_embd) -> (B, b_size, a_n_embd)
        return out


def _split_heads(
    t: torch.Tensor, num_heads: int, head_size: int
) -> torch.Tensor:
    B, T, _ = t.shape
    return t.view(B, T, num_heads, head_size).transpose(1, 2)


def _merge_heads(t: torch.Tensor) -> torch.Tensor:
    B, _, T, _ = t.shape
    return t.transpose(1, 2).reshape(B, T, -1)


class MultiHeadAttention(nn.Module):
    """带因果掩码的多头自注意力：qkv 融合为单次投影，多头一次 SDPA 完成。"""

    def __init__(self, num_heads: int, head_size: int, n_embd: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.inner_dim = num_heads * head_size
        self.qkv = nn.Linear(n_embd, 3 * self.inner_dim, bias=False)
        self.proj = nn.Linear(self.inner_dim, n_embd, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = True,
    ) -> torch.Tensor:
        T = x.shape[1]
        q, k, v = self.qkv(x).split(self.inner_dim, dim=-1)
        q = _split_heads(q, self.num_heads, self.head_size)
        k = _split_heads(k, self.num_heads, self.head_size)
        v = _split_heads(v, self.num_heads, self.head_size)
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
        return self.proj(_merge_heads(out))

    def forward_step(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """增量前向：x 为单个位置 (B, 1, C)，返回输出与更新后的 (k, v) 缓存。"""
        q, k, v = self.qkv(x).split(self.inner_dim, dim=-1)
        q = _split_heads(q, self.num_heads, self.head_size)
        k = _split_heads(k, self.num_heads, self.head_size)
        v = _split_heads(v, self.num_heads, self.head_size)
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        # 当前位置位于序列末尾，对已有前缀全可见，无需因果掩码
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.proj(_merge_heads(out)), (k, v)


class MultiHeadAttention_CompleteInformation(nn.Module):
    """无因果掩码的多头自注意力，投影融合为单个 qkv 线性层。"""

    def __init__(self, num_heads: int, head_size: int, n_embd: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.inner_dim = num_heads * head_size
        self.qkv = nn.Linear(n_embd, 3 * self.inner_dim, bias=False)
        self.proj = nn.Linear(self.inner_dim, n_embd, bias=False)

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        q, k, v = self.qkv(x).split(self.inner_dim, dim=-1)
        q = _split_heads(q, self.num_heads, self.head_size)
        k = _split_heads(k, self.num_heads, self.head_size)
        v = _split_heads(v, self.num_heads, self.head_size)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.proj(_merge_heads(out))


class MultiHeadAttention_A2B(nn.Module):
    """以序列 b 为 query、序列 a 为 key 与 value 的多头注意力。"""

    def __init__(self, num_heads: int, head_size: int, a_embd: int, b_embd: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.inner_dim = num_heads * head_size
        self.query = nn.Linear(b_embd, self.inner_dim, bias=False)
        self.kv = nn.Linear(a_embd, 2 * self.inner_dim, bias=False)
        self.proj = nn.Linear(self.inner_dim, b_embd, bias=False)

    def project_kv(self, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k, v = self.kv(a).split(self.inner_dim, dim=-1)
        return (
            _split_heads(k, self.num_heads, self.head_size),
            _split_heads(v, self.num_heads, self.head_size),
        )

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = _split_heads(self.query(b), self.num_heads, self.head_size)
        k, v = self.project_kv(a)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.proj(_merge_heads(out))

    def forward_cached(
        self, b: torch.Tensor, kv: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        q = _split_heads(self.query(b), self.num_heads, self.head_size)
        out = F.scaled_dot_product_attention(q, kv[0], kv[1])
        return self.proj(_merge_heads(out))


class MultiHeadAttention_A2B_Lite(nn.Module):
    """单头轻量跨序列注意力，序列 a 直接作为 key 与 value。"""

    def __init__(self, a_embd: int, b_embd: int):
        super().__init__()
        self.head = Head_A2B_Lite(a_embd, b_embd)
        self.proj = nn.Linear(a_embd, b_embd, bias=False)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        out = self.head(a, b)  # (B, b_size, a_n_embd)
        out = self.proj(out)  # (B, b_size, b_embd)
        return out


class FeedFoward(nn.Module):
    """前馈网络：线性升维、SiLU 激活、线性降维。"""

    def __init__(self, n_embd: int, active_nums: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, active_nums),
            nn.SiLU(),
            nn.Linear(active_nums, n_embd, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """Transformer 块：带因果掩码的注意力与前馈网络，二者均为残差连接。"""

    def __init__(self, n_embd: int, n_head: int):
        super().__init__()

        self.sa = MultiHeadAttention(
            num_heads=n_head,
            head_size=n_embd // n_head,
            n_embd=n_embd,
        )
        self.ffwd = FeedFoward(n_embd=n_embd, active_nums=4 * n_embd)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = True,
    ) -> torch.Tensor:
        x = x + self.sa(x, attn_mask=attn_mask, is_causal=is_causal)
        x = x + self.ffwd(x)
        return x

    def forward_step(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, kv = self.sa.forward_step(x, kv_cache, attn_mask)
        x = x + attn_out
        x = x + self.ffwd(x)
        return x, kv


class Block_A2B(nn.Module):
    """跨序列注意力块：用序列 a 的信息更新序列 b 的表示。"""

    def __init__(self, a_embd: int, b_embd: int, n_head: int, head_size: int):
        super().__init__()

        self.sa = MultiHeadAttention_A2B(
            num_heads=n_head,
            head_size=head_size,
            a_embd=a_embd,
            b_embd=b_embd,
        )
        self.ffwd = FeedFoward(n_embd=b_embd, active_nums=2 * b_embd)

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = b + self.sa(a, b, attn_mask=attn_mask)
        b = b + self.ffwd(b)
        return b


class Block_Decoder(nn.Module):
    """共享解码器块：因果自注意力、对源记忆的交叉注意力、前馈网络。"""

    def __init__(self, n_embd: int, n_head: int):
        super().__init__()

        self.self_sa = MultiHeadAttention(
            num_heads=n_head,
            head_size=n_embd // n_head,
            n_embd=n_embd,
        )
        self.cross_sa = MultiHeadAttention_A2B(
            num_heads=n_head,
            head_size=n_embd // n_head,
            a_embd=n_embd,
            b_embd=n_embd,
        )
        self.ffwd = FeedFoward(n_embd=n_embd, active_nums=4 * n_embd)

    def forward(
        self,
        memory: torch.Tensor,
        x: torch.Tensor,
        self_attn_mask: torch.Tensor | None = None,
        cross_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.self_sa(x, attn_mask=self_attn_mask, is_causal=True)
        x = x + self.cross_sa(memory, x, attn_mask=cross_attn_mask)
        x = x + self.ffwd(x)
        return x

    def forward_step(
        self,
        x: torch.Tensor,
        self_kv: tuple[torch.Tensor, torch.Tensor] | None,
        cross_kv: tuple[torch.Tensor, torch.Tensor],
        self_attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """增量解码一步：x 为 (B, 1, C)，cross_kv 已由整段 memory 预计算。"""
        attn_out, new_self_kv = self.self_sa.forward_step(x, self_kv, self_attn_mask)
        x = x + attn_out
        x = x + self.cross_sa.forward_cached(x, cross_kv)
        x = x + self.ffwd(x)
        return x, new_self_kv


class Block_A2B_Lite(nn.Module):
    """轻量跨序列注意力块：序列 a 不经过 key 与 value 的投影直接参与注意力。"""

    def __init__(self, a_embd: int, b_embd: int):
        super().__init__()

        self.sa = MultiHeadAttention_A2B_Lite(
            a_embd=a_embd,
            b_embd=b_embd,
        )
        self.ffwd = FeedFoward(n_embd=b_embd, active_nums=4 * b_embd)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        b = b + self.sa(a, b)
        b = b + self.ffwd(b)
        return b


class Block_Self(nn.Module):
    """无因果掩码的自注意力块。"""

    def __init__(self, n_embd: int, n_head: int, head_size: int):
        super().__init__()

        self.self_sa = MultiHeadAttention_CompleteInformation(
            num_heads=n_head,
            head_size=head_size,
            n_embd=n_embd,
        )
        self.ffwd = FeedFoward(n_embd=n_embd, active_nums=4 * n_embd)

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        added = x + self.self_sa(x, attn_mask=attn_mask)
        x = x + self.ffwd(added)
        return x


class Vec2Word(nn.Module):
    """把 inference_vec 解码为各 forecast step 的字符分布。"""

    def __init__(
        self, infer_embd_dim: int, token_dim: int, vocab_size: int, forecast_steps: int
    ):
        super().__init__()
        self.forecast_steps = forecast_steps
        # 位置嵌入生成 forecast step 的 query (forecast_steps, token_dim)
        self.position_embedding_table = nn.Embedding(forecast_steps, token_dim)
        # 用 ``MultiHeadAttention_A2B`` 从 ``inference_vec`` 中抽取 forecast_steps 个输出
        self.attention_a2b = MultiHeadAttention_A2B(
            num_heads=4,
            head_size=infer_embd_dim // 4,
            a_embd=infer_embd_dim,
            b_embd=token_dim,
        )
        self.vec_to_word = nn.Linear(token_dim, vocab_size, bias=False)

    def forward(self, inference_vec: torch.Tensor) -> torch.Tensor:
        # inference_vec: (B, inference_vec 个数, infer_embd_dim)
        B = inference_vec.shape[0]

        positions = torch.arange(
            self.forecast_steps, device=DEVICE
        )  # (forecast_steps, token_dim)
        query_vec = (
            self.position_embedding_table(positions).unsqueeze(0).expand(B, -1, -1)
        )  # (B, forecast_steps, token_dim)
        attended_vec = self.attention_a2b(
            inference_vec, query_vec
        )  # (B, forecast_steps, token_dim)
        logits = self.vec_to_word(attended_vec)  # (B, forecast_steps, vocab_size)
        return logits
