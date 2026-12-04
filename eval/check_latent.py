import argparse
import pickle
from pathlib import Path

import torch
from torch.nn import functional as F

from llm_translator import LLMTranslatorModel
from shared.data import CharacterMapper, get_batch
from shared.device import DEVICE
from shared.paths import DATA_BUFFER, PROJECT_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="检查高效语言向量的位置区分与维度利用")
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "llm_translator" / "model" / "model.pth",
        help="模型文件路径，相对路径按项目根解析",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_BUFFER / "pretrain_t2t_mini",
        help="包含 character_mapper.pkl 与数据张量的目录",
    )
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--block-size",
        type=int,
        default=0,
        help="上下文长度，0 表示使用模型的最大上下文长度",
    )
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> None:
    args = parse_args()
    model = torch.load(resolve(args.model), weights_only=False).to(DEVICE).eval()
    assert isinstance(model, LLMTranslatorModel)

    data_dir = resolve(args.data_dir)
    with (data_dir / "character_mapper.pkl").open("rb") as f:
        mapper: CharacterMapper = pickle.load(f)
    data = torch.load(data_dir / f"{args.split}_data.pt")

    block_size = args.block_size or model.max_data_len
    data = [entry for entry in data if entry.size(0) >= block_size + 1]
    if not data:
        raise ValueError(f"{args.split} 数据中没有长度达到 {block_size + 1} 的条目")

    x, _ = get_batch(
        data=data,
        block_size=block_size,
        batch_size=args.batch_size,
        target_len=1,
        target_offset=block_size,
    )

    with torch.no_grad():
        latent = model.translator(model.encoder(x))
        norm = F.normalize(latent, dim=-1)
        similarity = norm @ norm.transpose(-1, -2)
        positions = latent.shape[1]
        mask = ~torch.eye(positions, dtype=torch.bool)
        off_diagonal = similarity[:, mask].mean()
        adjacent = similarity.diagonal(offset=1, dim1=-2, dim2=-1).mean()

        flat = latent.reshape(-1, latent.shape[-1])
        centered = flat - flat.mean(dim=0)
        covariance = centered.t() @ centered / (centered.shape[0] - 1)
        eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
        effective_dim = (eigenvalues.sum() ** 2) / (eigenvalues**2).sum().clamp_min(
            1e-12
        )
        std = flat.std(dim=0)

    print(
        f"数据: {args.split}, 条目 {len(data)}, 上下文长度 {block_size}, "
        f"batch {args.batch_size}"
    )
    print(
        f"词表: {len(mapper.chars)}, 高效语言维度: {model.latent_dim}, "
        f"位置数: {positions}"
    )
    print(f"非相邻相似度: {float(off_diagonal):.4f}")
    print(f"相邻相似度: {float(adjacent):.4f}")
    print(f"相邻与非相邻差值: {float(adjacent - off_diagonal):.4f}")
    print(f"有效维度: {float(effective_dim):.2f} / {model.latent_dim}")
    print(
        f"各维标准差 均值 {float(std.mean()):.4f} "
        f"最小 {float(std.min()):.4f} 最大 {float(std.max()):.4f}"
    )


if __name__ == "__main__":
    main()
