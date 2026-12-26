import argparse
from pathlib import Path

import torch

from llm_translator import LLMTranslatorModel
from shared.data import get_autoencode_batch, load_data_tensors
from shared.device import DEVICE
from shared.paths import DATA_BUFFER, PROJECT_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="检查高效语言长度与向量利用")
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="模型文件路径（.pth），相对路径按项目根解析",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_BUFFER / "wikitext-103-raw",
        help="包含数据张量的目录",
    )
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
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
    if (
        not hasattr(model, "encoder_blocks")
        or hasattr(model, "direction_embedding")
        or not hasattr(model, "eos_id")
        or not hasattr(model, "latent_dim")
        or not hasattr(model, "latent_decoder_blocks")
    ):
        raise RuntimeError("checkpoint 与当前结构不兼容，请重新训练")

    mapper = model.vocab_map
    data_dir = resolve(args.data_dir)
    data = load_data_tensors(data_dir / f"{args.split}_data.pt")

    max_content_len = model.max_data_len - 1
    block_size = min(args.block_size or max_content_len, max_content_len)
    data = [entry for entry in data if entry.size(0) >= block_size]
    if not data:
        raise ValueError(f"{args.split} 数据中没有长度达到 {block_size} 的条目")

    x, _, has_padding, _ = get_autoencode_batch(
        data=data,
        block_size=block_size,
        batch_size=args.batch_size,
        pad_value=model.pad_id,
        return_padding=True,
    )

    with torch.no_grad():
        z, stop_prob, valid_hard = model.encode_efficient(x, has_padding=has_padding)
        valid_z = z[valid_hard]
        if valid_z.shape[0] < 2:
            raise ValueError("有效高效向量不足，无法统计")
        lengths = valid_hard.sum(dim=1).to(torch.float32)
        std = valid_z.std(dim=0)
        centered = valid_z - valid_z.mean(dim=0, keepdim=True)
        covariance = centered.t() @ centered / (valid_z.shape[0] - 1)
        eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
        effective_dim = (eigenvalues.sum() ** 2) / (eigenvalues**2).sum().clamp_min(
            1e-12
        )
        off_diagonal = (
            (covariance - torch.diag_embed(covariance.diagonal())).pow(2).mean()
        )
        valid_ratio = valid_hard.to(torch.float32).mean(dim=0)

    print(
        f"数据: {args.split}, 条目 {len(data)}, 上下文长度 {block_size}, "
        f"batch {args.batch_size}"
    )
    print(
        f"词表: {len(mapper.chars)}, 语言嵌入维度: {model.n_embd}, "
        f"潜向量维度: {model.latent_dim}, 最大高效长度: {model.max_latent_len}"
    )
    print(
        f"有效长度: 均值 {float(lengths.mean()):.2f}, "
        f"最小 {float(lengths.min()):.0f}, 最大 {float(lengths.max()):.0f}"
    )
    print(f"停止概率均值: {float(stop_prob.mean()):.4f}")
    print(f"协方差非对角平方均值: {float(off_diagonal):.4f}")
    print(f"有效维度: {float(effective_dim):.2f} / {model.latent_dim}")
    print(
        f"各维标准差 均值 {float(std.mean()):.4f} "
        f"最小 {float(std.min()):.4f} 最大 {float(std.max()):.4f}"
    )
    preview = min(model.max_latent_len, 32)
    print(
        f"前 {preview} 个位置的有效比例: "
        + " ".join(f"{float(v):.3f}" for v in valid_ratio[:preview])
    )


if __name__ == "__main__":
    main()
