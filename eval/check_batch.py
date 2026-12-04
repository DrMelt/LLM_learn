import pickle

import torch

from shared.data import CharacterMapper, get_batch
from shared.paths import DATA_BUFFER


def check_batch() -> None:
    # 构造一个 CharacterMapper，用于编码文本
    mapper = CharacterMapper(chars_in="abcdefghijklmnopqrstuvwxyz")

    # 构造训练数据：3 个长度不同的条目
    entries = [
        torch.tensor(mapper.encode("abcdefghij"), dtype=torch.long),  # 长度 10
        torch.tensor(mapper.encode("klmnopqrstuvwxyz"), dtype=torch.long),  # 长度 16
        torch.tensor(mapper.encode("abc"), dtype=torch.long),  # 长度 3，需要填充
    ]

    block_size = 8
    batch_size = 4
    target_len = 4
    target_offset = 1
    pad_value = mapper.stoi[mapper.pad_token]

    print(f"pad_token: {mapper.pad_token!r}, pad_value: {pad_value}")
    print(
        f"unk_token:  {mapper.unk_token!r}, unk_value:  {mapper.stoi[mapper.unk_token]}"
    )
    print(f"entries lengths: {[e.size(0) for e in entries]}")
    print(
        f"block_size={block_size}, batch_size={batch_size}, target_len={target_len}, target_offset={target_offset}"
    )
    print(f"min_len={max(block_size, target_offset + target_len)}")
    print("-" * 60)

    x, y = get_batch(
        data=entries,
        block_size=block_size,
        batch_size=batch_size,
        target_len=target_len,
        target_offset=target_offset,
        pad_value=pad_value,
    )

    print(f"x shape: {x.shape}")
    print(f"y shape: {y.shape}")
    print("-" * 60)

    for i in range(batch_size):
        xi = x[i].tolist()
        yi = y[i].tolist()
        print(f"batch {i}:")
        print(f"  x (decoded): {mapper.decode(xi)!r}")
        print(f"  y (decoded): {mapper.decode(yi)!r}")

        # 统计 pad 数量
        pad_count = sum(1 for v in xi if v == pad_value)
        if pad_count:
            print(f"  -> 包含 {pad_count} 个 pad (PAD)")

        # 校验 y 与 x 的偏移关系
        for j, y_idx in enumerate(yi):
            expected = xi[target_offset + j]
            if y_idx != expected:
                print(f"  [WARN] y[{j}]={y_idx} != x[{target_offset + j}]={expected}")
        print()


def check_pretrain_t2t_mini() -> None:
    """检查 pretrain_t2t_mini 数据集的读取和采样，数据来自 data_buffer。"""
    buffer_dir = DATA_BUFFER / "pretrain_t2t_mini"

    with open(buffer_dir / "character_mapper.pkl", "rb") as f:
        mapper: CharacterMapper = pickle.load(f)
    print(f"词表大小: {len(mapper.chars)}")
    print(f"pad_token: {mapper.pad_token!r} -> index {mapper.stoi[mapper.pad_token]}")
    print(f"unk_token: {mapper.unk_token!r} -> index {mapper.stoi[mapper.unk_token]}")

    train_data: list[torch.Tensor] = torch.load(
        buffer_dir / "train_data.pt", weights_only=False
    )
    val_data: list[torch.Tensor] = torch.load(
        buffer_dir / "val_data.pt", weights_only=False
    )
    print(f"加载完成 — 训练集 {len(train_data)} 个条目, 验证集 {len(val_data)} 个条目")

    print(
        f"训练集长度分布: min={min(e.size(0) for e in train_data)}, "
        f"max={max(e.size(0) for e in train_data)}, "
        f"avg={sum(e.size(0) for e in train_data) / len(train_data):.1f}"
    )
    print("-" * 60)

    block_size = 64
    batch_size = 4
    target_len = 64
    target_offset = 1
    pad_value = mapper.stoi[mapper.pad_token]

    print(
        f"采样参数: block_size={block_size}, batch_size={batch_size}, target_len={target_len}, target_offset={target_offset}"
    )
    print(f"min_len={max(block_size, target_offset + target_len)}")
    print("-" * 60)

    x, y = get_batch(
        data=train_data,
        block_size=block_size,
        batch_size=batch_size,
        target_len=target_len,
        target_offset=target_offset,
        pad_value=pad_value,
    )

    print(f"x shape: {x.shape}")
    print(f"y shape: {y.shape}")
    print("-" * 60)

    for i in range(batch_size):
        xi = x[i].tolist()
        yi = y[i].tolist()
        pad_count = sum(1 for v in xi if v == pad_value)

        print(f"batch {i}: {'[含填充]' if pad_count else '[无填充]'}")
        print(f"  x 前 30 字符: {mapper.decode(xi[:30])!r}")
        print(f"  y 前 30 字符: {mapper.decode(yi[:30])!r}")
        if pad_count:
            print(f"  -> 包含 {pad_count} 个 pad")
        print()


if __name__ == "__main__":
    print("=" * 60)
    print("检查 1: 简单构造数据")
    print("=" * 60)
    check_batch()

    print("\n" + "=" * 60)
    print("检查 2: pretrain_t2t_mini 数据集")
    print("=" * 60)
    check_pretrain_t2t_mini()
