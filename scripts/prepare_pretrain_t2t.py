import argparse
import json
import pickle
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch

from shared.data import CharacterMapper
from shared.paths import DATA_BUFFER, INPUTS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="把 jsonl 文本转为词表与训练、验证张量列表"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=INPUTS / "pretrain_t2t.jsonl",
        help="输入 jsonl 路径，每行包含 text 字段",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_BUFFER / "pretrain_t2t_mini",
        help="输出目录",
    )
    parser.add_argument(
        "--max-entries",
        type=int,
        default=20000,
        help="最多保留的条目数，0 表示全部",
    )
    return parser.parse_args()


def iter_texts(jsonl_path: Path) -> Iterator[str]:
    """逐行读取 jsonl 的 text 字段，跳过空行。"""
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj: dict[str, Any] = json.loads(line)
            yield obj.get("text", "")


def load_texts(jsonl_path: Path, max_entries: int) -> list[str]:
    """读取文本，max_entries 大于 0 时按文件偏移跳读采样控制规模。"""
    if max_entries <= 0:
        return list(iter_texts(jsonl_path))

    file_size = jsonl_path.stat().st_size
    stride = max(file_size // max_entries, 1)
    texts: list[str] = []
    with jsonl_path.open("rb") as f:
        for i in range(max_entries):
            f.seek(i * stride)
            if i > 0:
                f.readline()
            line = f.readline().strip()
            if not line:
                continue
            obj: dict[str, Any] = json.loads(line.decode("utf-8"))
            texts.append(obj.get("text", ""))
    return texts


def main() -> None:
    args = parse_args()

    all_texts: list[str] = load_texts(args.input, args.max_entries)
    if len(all_texts) < 2:
        raise ValueError(f"{args.input} 中的文本条目不足")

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

    buffer_dir = args.output_dir
    buffer_dir.mkdir(parents=True, exist_ok=True)

    with open(buffer_dir / "character_mapper.pkl", "wb") as f:
        pickle.dump(character_mapper, f)

    torch.save(train_data, buffer_dir / "train_data.pt")
    torch.save(val_data, buffer_dir / "val_data.pt")


if __name__ == "__main__":
    main()
