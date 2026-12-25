import torch
from torch import nn

from ..device import DEVICE


class CharacterEmbedder(nn.Module):
    """字符嵌入与位置嵌入相加，``unembed`` 复用字符嵌入权重。

    位置索引按 ``position_table_size`` 进制拆成多位数字，逐位查表后经
    ``position_carry`` 累加，位置表因此只需要 ``position_table_size`` 行即可覆盖更长序列。
    """

    def __init__(self, vocab_size: int, n_embd: int):
        super().__init__()
        self.position_table_size = 2**4

        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(self.position_table_size, n_embd)
        self.position_carry = nn.Linear(n_embd, n_embd, bias=False)

        self.unembed_projection = nn.Linear(n_embd, vocab_size, bias=False)
        self.unembed_projection.weight = self.token_embedding_table.weight

    def _positional_embedding(self, T: int) -> torch.Tensor:  # (1, T, C)
        base: int = self.position_table_size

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
        return self.unembed_projection(x)
