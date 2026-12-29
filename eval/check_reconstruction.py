import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from llm_translator import LLMTranslatorModel
from shared.data import get_autoencode_batch, load_data_tensors
from shared.device import DEVICE
from shared.paths import DATA_BUFFER, PROJECT_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="按自编码口径评估重建损失与准确率")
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
    parser.add_argument("--iters", type=int, default=20, help="评估 batch 数")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--block-size",
        type=int,
        default=0,
        help="重建长度，0 表示取模型最大上下文长度",
    )
    parser.add_argument("--show", type=int, default=3, help="打印的样例条数")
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
        or not hasattr(model, "latent_output_projection")
        or not hasattr(model, "latent_logvar_projection")
        or not hasattr(model, "human_output_projection")
        or not hasattr(model, "human_norm")
        or not hasattr(model, "head_dim")
        or not hasattr(model, "latent_head_dim")
        or not hasattr(model, "num_q_heads")
        or not hasattr(model, "num_kv_heads")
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

    ce_sum = 0.0
    correct = 0
    total = 0
    stop_overall_sum = 0.0
    stop_recall_sum = 0.0
    samples: list[str] = []

    with torch.no_grad():
        for _ in range(args.iters):
            x, y, has_padding, _ = get_autoencode_batch(
                data=data,
                block_size=block_size,
                batch_size=args.batch_size,
                pad_value=model.pad_id,
                return_padding=True,
                eos_id=model.eos_id,
            )
            logits, stop_overall, stop_recall = model.eval_reconstruction(
                x, y, has_padding=has_padding
            )
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                ignore_index=model.pad_id,
            )
            ce_sum += float(loss)

            pred = logits.argmax(dim=-1)
            valid = x != model.pad_id
            correct += int(((pred[:, : x.shape[1]] == x) & valid).sum())
            total += int(valid.sum())

            stop_overall_sum += stop_overall
            stop_recall_sum += stop_recall

            if len(samples) < args.show:
                for i in range(min(args.show - len(samples), x.shape[0])):
                    valid_i = valid[i]
                    pred_ids = pred[i, : x.shape[1]][valid_i].tolist()
                    if model.eos_id in pred_ids:
                        pred_ids = pred_ids[: pred_ids.index(model.eos_id)]
                    samples.append(
                        "输入: "
                        + mapper.decode(x[i][valid_i].tolist())
                        + "\n重建: "
                        + mapper.decode(pred_ids)
                    )

    print(
        f"数据: {args.split}, 条目 {len(data)}, batch {args.batch_size} × {args.iters}, "
        f"重建长度 {block_size}, 词表 {len(mapper.chars)}"
    )
    print(f"交叉熵: {ce_sum / max(args.iters, 1):.4f}")
    print(f"字符准确率: {correct / max(total, 1):.4f}")
    print(f"EOS 整体准确率: {stop_overall_sum / max(args.iters, 1):.4f}")
    print(f"EOS 最后一列召回率: {stop_recall_sum / max(args.iters, 1):.4f}")
    for text in samples:
        print("\n" + text)


if __name__ == "__main__":
    main()
