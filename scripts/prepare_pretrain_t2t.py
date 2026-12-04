import json
import pickle
from typing import Any

import torch

from shared.data import CharacterMapper
from shared.paths import DATA_BUFFER, INPUTS


def main() -> None:
    """读取 pretrain_t2t.jsonl 的 text 字段，产出词表与训练、验证张量列表。"""
    jsonl_path = INPUTS / "pretrain_t2t.jsonl"

    all_texts: list[str] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj: dict[str, Any] = json.loads(line)
            all_texts.append(obj.get("text", ""))

    # 按条目数切分训练集和验证集
    split_idx = int(len(all_texts) * 0.9)
    text_train_entries = all_texts[:split_idx]
    text_val_entries = all_texts[split_idx:]

    # 收集所有字符构建词表
    all_chars: set[str] = set()
    for text in all_texts:
        all_chars.update(text)
    character_mapper: CharacterMapper = CharacterMapper(chars_in=all_chars)

    # 每个条目独立编码为张量，保持列表结构
    train_data = [
        torch.tensor(character_mapper.encode(text), dtype=torch.long)
        for text in text_train_entries
    ]
    val_data = [
        torch.tensor(character_mapper.encode(text), dtype=torch.long)
        for text in text_val_entries
    ]

    buffer_dir = DATA_BUFFER / "pretrain_t2t_mini"
    buffer_dir.mkdir(parents=True, exist_ok=True)

    with open(buffer_dir / "character_mapper.pkl", "wb") as f:
        pickle.dump(character_mapper, f)

    torch.save(train_data, buffer_dir / "train_data.pt")
    torch.save(val_data, buffer_dir / "val_data.pt")


if __name__ == "__main__":
    main()
