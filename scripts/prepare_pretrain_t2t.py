import argparse
import pickle
import re
from collections import Counter
from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import torch

from shared.data import CharacterMapper
from shared.paths import DATA_BUFFER, INPUTS

ARTICLE_HEADING_RE = re.compile(r"^ = [^=\n].* = $")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="把 WikiText-103 raw 转为词表与训练、验证张量列表"
    )
    parser.add_argument(
        "--train-file",
        type=Path,
        default=INPUTS / "wikitext-103-raw" / "wiki.train.raw",
        help="WikiText-103 raw 训练集文件",
    )
    parser.add_argument(
        "--valid-file",
        type=Path,
        default=INPUTS / "wikitext-103-raw" / "wiki.valid.raw",
        help="WikiText-103 raw 验证集文件",
    )
    parser.add_argument(
        "--test-file",
        type=Path,
        default=INPUTS / "wikitext-103-raw" / "wiki.test.raw",
        help="WikiText-103 raw 测试集文件",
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
        default=0,
        help="每个 split 最多保留的条目数，0 表示全部",
    )
    parser.add_argument(
        "--min-article-chars",
        type=int,
        default=128,
        help="过滤短于该字符数的文章，用于跳过原始文件中的伪标题行",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=0,
        help="最多保留的字符数（不含预留符号），0 表示保留全部字符",
    )
    return parser.parse_args()


def iter_articles(path: Path, min_chars: int) -> Iterator[str]:
    """按 WikiText-103 raw 的顶级标题切分文章，逐行流式产出以降低内存占用。"""
    if not path.exists():
        raise FileNotFoundError(f"输入文件不存在: {path}")

    current: list[str] = []
    prev_line: str | None = None
    found = False
    seen_heading = False

    with path.open("r", encoding="utf-8") as f:
        cur = f.readline()
        while cur:
            cur = cur.rstrip("\r\n")
            nxt = f.readline()
            nxt_line = nxt.rstrip("\r\n") if nxt else None

            is_heading = ARTICLE_HEADING_RE.match(cur) is not None
            prev_blank = prev_line is None or not prev_line.strip()
            next_blank = nxt_line is None or not nxt_line.strip()
            if is_heading and prev_blank and next_blank:
                seen_heading = True
                article = "\n".join(current).strip()
                if len(article) >= min_chars:
                    found = True
                    yield article
                current = [cur]
            else:
                current.append(cur)

            prev_line = cur
            cur = nxt_line

    if seen_heading and current:
        article = "\n".join(current).strip()
        if len(article) >= min_chars:
            found = True
            yield article
    if not found:
        raise ValueError(f"{path} 中没有解析出文章")


def iter_limited(path: Path, min_chars: int, max_entries: int) -> Iterator[str]:
    """按条目上限截断文章迭代器，max_entries 为 0 表示不限制。"""
    articles = iter_articles(path, min_chars)
    if max_entries > 0:
        return islice(articles, max_entries)
    return articles


def encoding_dtype(vocab_size: int) -> torch.dtype:
    """按词表大小选择最紧凑的有符号整型，减少保存与加载内存。"""
    if vocab_size <= 32767:
        return torch.int16
    if vocab_size <= 2147483647:
        return torch.int32
    return torch.long


def count_split(path: Path, min_chars: int, max_entries: int) -> tuple[int, int]:
    """统计一个 split 的条目数与总字符数。"""
    entries = 0
    chars = 0
    for text in iter_limited(path, min_chars, max_entries):
        entries += 1
        chars += len(text)
    return entries, chars


def encode_split(
    path: Path,
    min_chars: int,
    max_entries: int,
    character_mapper: CharacterMapper,
    dtype: torch.dtype,
) -> list[torch.Tensor]:
    return [
        torch.tensor(character_mapper.encode(text), dtype=dtype)
        for text in iter_limited(path, min_chars, max_entries)
    ]


def main() -> None:
    args = parse_args()

    train_entries, train_chars = count_split(
        args.train_file, args.min_article_chars, args.max_entries
    )
    val_entries, val_chars = count_split(
        args.valid_file, args.min_article_chars, args.max_entries
    )
    test_entries, test_chars = count_split(
        args.test_file, args.min_article_chars, args.max_entries
    )
    if train_entries < 2 or val_entries < 2 or test_entries < 2:
        raise ValueError("训练集、验证集或测试集条目不足")

    # 词表由 train + valid 共同统计；测试集中的未见字符按规范编码为 <UNK>
    char_counts: Counter[str] | None = None
    if args.vocab_size > 0:
        char_counts = Counter()
        for path in (args.train_file, args.valid_file):
            for text in iter_limited(path, args.min_article_chars, args.max_entries):
                char_counts.update(text)
        ordered_chars = [ch for ch, _ in char_counts.most_common(args.vocab_size)]
        char_kind_count = len(char_counts)
    else:
        all_chars: set[str] = set()
        for path in (args.train_file, args.valid_file):
            for text in iter_limited(path, args.min_article_chars, args.max_entries):
                all_chars.update(text)
        ordered_chars = sorted(all_chars)
        char_kind_count = len(all_chars)
    character_mapper: CharacterMapper = CharacterMapper(chars_in=ordered_chars)
    print(
        f"条目数: train {train_entries} (字符 {train_chars}), "
        f"valid {val_entries} (字符 {val_chars}), "
        f"test {test_entries} (字符 {test_chars})"
    )
    print(f"字符种类: {char_kind_count}, 实际词表大小: {len(character_mapper.chars)}")

    # 每个文章独立编码为张量，保持列表结构；使用紧凑整型以节省内存
    dtype = encoding_dtype(len(character_mapper.chars))
    train_data = encode_split(
        args.train_file,
        args.min_article_chars,
        args.max_entries,
        character_mapper,
        dtype,
    )
    val_data = encode_split(
        args.valid_file,
        args.min_article_chars,
        args.max_entries,
        character_mapper,
        dtype,
    )
    test_data = encode_split(
        args.test_file,
        args.min_article_chars,
        args.max_entries,
        character_mapper,
        dtype,
    )
    print(f"张量 dtype: {dtype}")

    buffer_dir = args.output_dir
    buffer_dir.mkdir(parents=True, exist_ok=True)

    with open(buffer_dir / "character_mapper.pkl", "wb") as f:
        pickle.dump(character_mapper, f)

    torch.save(train_data, buffer_dir / "train_data.pt")
    torch.save(val_data, buffer_dir / "val_data.pt")
    torch.save(test_data, buffer_dir / "test_data.pt")


if __name__ == "__main__":
    main()
