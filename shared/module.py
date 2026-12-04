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


class Head(nn.Module):
    """带因果掩码的单头自注意力。

    掩码与 ``head_size**-0.5`` 的缩放都交给 ``scaled_dot_product_attention`` 承担，
    避免物化 (B, T, T) 的注意力矩阵，显存从 O(B·T²) 降到 O(B·T)。
    ``block_size`` 仅为兼容调用方签名而保留，不再参与计算。
    """

    def __init__(self, n_embd: int, head_size: int, block_size: int):
        super().__init__()
        self.head_size = head_size
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        # self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 输入 (B, T, C)，输出 (B, T, head_size)
        q = self.query(x)  # (B, T, hs)
        k = self.key(x)  # (B, T, hs)
        val = self.value(x)  # (B, T, hs)
        # is_causal=True 等价于原来的严格上三角 -inf 掩码
        return F.scaled_dot_product_attention(q, k, val, is_causal=True)


class Head_CompleteInformation(nn.Module):
    """无因果掩码的单头自注意力。"""

    def __init__(self, n_embd: int, head_size: int):
        super().__init__()
        self.head_size = head_size
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.query(x)  # (B, T, hs)
        k = self.key(x)  # (B, T, hs)
        val = self.value(x)  # (B, T, hs)
        # 全序列可见，无需掩码；缩放由 SDPA 按 head_size**-0.5 处理
        return F.scaled_dot_product_attention(q, k, val)


class Head_A2B(nn.Module):
    """序列 a 提供 key 与 value、序列 b 提供 query 的单头注意力。"""

    def __init__(self, a_n_embd: int, b_n_embd: int, head_size: int):
        super().__init__()
        self.head_size = head_size
        self.key = nn.Linear(a_n_embd, head_size, bias=False)
        self.query = nn.Linear(b_n_embd, head_size, bias=False)
        self.value = nn.Linear(a_n_embd, head_size, bias=False)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        q = self.query(b)  # (B, b_size, hs)
        k = self.key(a)  # (B, a_size, hs)
        val = self.value(a)  # (B, a_size, hs)
        # 跨序列注意力无掩码；缩放由 SDPA 按 head_size**-0.5 处理
        return F.scaled_dot_product_attention(q, k, val)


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


class MultiHeadAttention(nn.Module):
    """多个带因果掩码的自注意力头并行计算后拼接投影。"""

    def __init__(self, num_heads: int, head_size: int, n_embd: int, block_size: int):
        super().__init__()
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size) for _ in range(num_heads)]
        )
        self.proj = nn.Linear(head_size * num_heads, n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([head(x) for head in self.heads], dim=-1)
        out = self.proj(out)
        return out


class MultiHeadAttention_CompleteInformation(nn.Module):
    """多个无因果掩码的自注意力头并行计算后拼接投影。"""

    def __init__(self, num_heads: int, head_size: int, n_embd: int):
        super().__init__()
        self.heads = nn.ModuleList(
            [Head_CompleteInformation(n_embd, head_size) for _ in range(num_heads)]
        )
        self.proj = nn.Linear(head_size * num_heads, n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([head(x) for head in self.heads], dim=-1)
        out = self.proj(out)
        return out


class MultiHeadAttention_A2B(nn.Module):
    """以序列 b 为 query、序列 a 为 key 与 value 的多头注意力。"""

    def __init__(self, num_heads: int, head_size: int, a_embd: int, b_embd: int):
        super().__init__()
        self.heads = nn.ModuleList(
            [Head_A2B(a_embd, b_embd, head_size) for _ in range(num_heads)]
        )
        self.proj = nn.Linear(head_size * num_heads, b_embd, bias=False)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        out = torch.cat([head(a, b) for head in self.heads], dim=-1)
        out = self.proj(out)  # (B, b_size, b_embd)
        return out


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

    def __init__(self, n_embd: int, n_head: int, block_size: int):
        super().__init__()

        self.sa = MultiHeadAttention(
            num_heads=n_head,
            head_size=n_embd // n_head,
            n_embd=n_embd,
            block_size=block_size,
        )
        self.ffwd = FeedFoward(n_embd=n_embd, active_nums=4 * n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.sa(x)
        x = x + self.ffwd(x)
        return x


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

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        b = b + self.sa(a, b)
        b = b + self.ffwd(b)
        return b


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        added = x + self.self_sa(x)
        x = x + self.ffwd(added)
        return x


class Vec2Word(nn.Module):
    """把 inference_vec 解码为各 forecast step 的字符分布。"""

    def __init__(
        self, infer_embd_dim: int, token_dim: int, vocab_size: int, forecast_steps: int
    ):
        super().__init__()
        self.forecast_steps = forecast_steps
        self.infer_embd_dim = infer_embd_dim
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


class Vec2Word_ChainRule(nn.Module):
    """把 inference_vec 解码为各 forecast step 的字符分布，step k 以 ``y_<k`` 为条件。

    step k 的 query 由 forecast 位置嵌入与前缀状态相加得到；前缀状态由
    ``start_embedding`` 与 ``y_<k`` 的字符嵌入（逐位加位置嵌入）经因果自注意力聚合，
    因此第 k 位只含 y_0 … y_{k-1}，logits 对应 ``p(y_k | inference_vec, y_<k)``。
    """

    def __init__(
        self,
        infer_embd_dim: int,
        token_dim: int,
        vocab_size: int,
        forecast_steps: int,
        n_layer_prefix: int = 1,
        prefix_head_nums: int = 4,
    ):
        super().__init__()
        self.forecast_steps = forecast_steps
        self.infer_embd_dim = infer_embd_dim
        # 位置嵌入：既生成 forecast step 的 query，也标记前缀 token 的位置
        self.position_embedding_table = nn.Embedding(forecast_steps, token_dim)
        # 前缀字符嵌入，训练时是真值 y_<k
        self.target_embedding = nn.Embedding(vocab_size, token_dim)
        # 空前缀的起始向量；nn.Parameter 不在 _init_weights 覆盖范围，需就地初始化
        self.start_embedding = nn.Parameter(torch.empty(token_dim))
        nn.init.normal_(self.start_embedding, mean=0.0, std=0.02)
        # 前缀的因果自注意力，序列长度固定为 forecast_steps
        self.prefix_blocks = nn.ModuleList(
            [
                Block(
                    n_embd=token_dim,
                    n_head=prefix_head_nums,
                    block_size=forecast_steps,
                )
                for _ in range(n_layer_prefix)
            ]
        )
        # 用 ``MultiHeadAttention_A2B`` 从 ``inference_vec`` 中抽取 forecast_steps 个输出
        self.attention_a2b = MultiHeadAttention_A2B(
            num_heads=4,
            head_size=infer_embd_dim // 4,
            a_embd=infer_embd_dim,
            b_embd=token_dim,
        )
        self.vec_to_word = nn.Linear(token_dim, vocab_size, bias=False)

    def _prefix_states(self, prefix_tokens: torch.Tensor) -> torch.Tensor:
        """prefix_tokens: (B, forecast_steps-1) 的 y_<k，右移一位并前置起始向量。

        逐位加位置嵌入，否则前缀顺序在注意力中会丢失（前序 token 置换不变）。
        """
        B = prefix_tokens.shape[0]
        pos_emb = self.position_embedding_table(
            torch.arange(self.forecast_steps, device=prefix_tokens.device)
        )  # (forecast_steps, token_dim)
        start = (
            self.start_embedding.unsqueeze(0).expand(B, 1, -1) + pos_emb[0]
        )  # (B, 1, token_dim)
        if self.forecast_steps > 1:
            x = torch.cat(
                [start, self.target_embedding(prefix_tokens) + pos_emb[1:]], dim=1
            )  # (B, forecast_steps, token_dim)
        else:
            x = start
        for layer in self.prefix_blocks:
            x = layer(x)
        return x  # (B, forecast_steps, token_dim)

    def forward(
        self, inference_vec: torch.Tensor, prefix_tokens: torch.Tensor | None = None
    ) -> torch.Tensor:
        """inference_vec: (B, n, infer_embd_dim)。``prefix_tokens`` 为 None 时按空前缀处理，
        此时只有第 0 个 forecast step 的结果有意义。"""
        B = inference_vec.shape[0]
        if prefix_tokens is None:
            prefix_tokens = torch.zeros(
                (B, max(self.forecast_steps - 1, 0)),
                dtype=torch.long,
                device=inference_vec.device,
            )
        prefix = self._prefix_states(prefix_tokens)  # (B, forecast_steps, token_dim)
        positions = torch.arange(self.forecast_steps, device=inference_vec.device)
        query_vec = (
            self.position_embedding_table(positions).unsqueeze(0).expand(B, -1, -1)
            + prefix
        )  # (B, forecast_steps, token_dim)
        attended_vec = self.attention_a2b(
            inference_vec, query_vec
        )  # (B, forecast_steps, token_dim)
        logits = self.vec_to_word(attended_vec)  # (B, forecast_steps, vocab_size)
        return logits
