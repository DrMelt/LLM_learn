from collections.abc import Iterable


class CharacterMapper:
    """字符 ↔ 索引映射器。

    词表结构（前 ``reserved_slots`` 个位置固定预留）：
    - 索引 0 : ``<PAD>``   — 填充符号
    - 索引 1 : ``<UNK>``   — 未知字符
    - 索引 2 : ``<EOS>``   — 解码结束符号
    - 索引 3 … ``reserved_slots-1`` : ``<RESERVED_n>`` — 占位符，供后续扩展
    - 索引 ``reserved_slots`` … : 实际字符
    """

    max_vocab_size: int
    reserved_slots: int
    pad_token: str
    unk_token: str
    eos_token: str
    chars: list[str]
    stoi: dict[str, int]
    itos: dict[int, str]

    def __init__(
        self,
        chars_in: Iterable[str],
        max_vocab_size: int | None = None,
        reserved_slots: int = 32,
    ):
        self.reserved_slots = reserved_slots
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.eos_token = "<EOS>"

        if max_vocab_size is None:
            # 未指定上限时，按实际字符数精确设表，避免为未使用槽位分配模型参数
            unique_chars = list(dict.fromkeys(chars_in))
            max_vocab_size = reserved_slots + len(unique_chars)
            chars_in = unique_chars
        elif max_vocab_size < reserved_slots:
            raise ValueError("max_vocab_size 不能小于 reserved_slots")

        self.max_vocab_size = max_vocab_size
        self.chars = self._build_vocab(chars_in)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    def _build_vocab(self, chars_in: Iterable[str]) -> list[str]:
        """构建词表：先插入预留符号，再依次加入实际字符。"""
        seen: set[str] = set()
        chars: list[str] = []

        fixed_tokens = (self.pad_token, self.unk_token, self.eos_token)
        for token in fixed_tokens:
            seen.add(token)
            chars.append(token)

        for i in range(len(fixed_tokens), self.reserved_slots):
            token = f"<RESERVED_{i}>"
            seen.add(token)
            chars.append(token)

        for c in chars_in:
            if len(chars) >= self.max_vocab_size:
                break
            if c in seen:
                continue
            seen.add(c)
            chars.append(c)

        return chars

    def encode(self, string: str) -> list[int]:
        """把字符串转成索引列表。遇到表外字符时动态加入词表（未达上限），否则映射为 ``<UNK>``。"""
        return [self._encode_char(c) for c in string]

    def _encode_char(self, ch: str) -> int:
        """单字符编码。若字符不在词表中且未达上限，则动态追加。"""
        if ch in self.stoi:
            return self.stoi[ch]
        if len(self.chars) >= self.max_vocab_size:
            return self.stoi[self.unk_token]

        idx = len(self.chars)
        self.chars.append(ch)
        self.stoi[ch] = idx
        self.itos[idx] = ch
        return idx

    def decode(self, str_code: list[int]) -> str:
        """把索引列表转回字符串。索引出界的项替换为 ``<UNK>``。"""
        return "".join(self.itos.get(i, self.unk_token) for i in str_code)
