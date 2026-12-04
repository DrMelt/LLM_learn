import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from shared.data import get_batch
from shared.device import DEVICE
from shared.model_base import LLM_ModelBase
from shared.paths import DATA_BUFFER, PROJECT_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="按训练口径评估每个 forecast step 的预测准确率"
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="模型文件路径（.pth），相对路径按项目根解析",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_BUFFER / "pretrain_t2t_mini",
        help="包含数据张量与 character_mapper.pkl 的目录",
    )
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--iters", type=int, default=20, help="评估 batch 数")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--block-size",
        type=int,
        default=0,
        help="上下文长度，0 表示取模型最大上下文长度（模型未记录时为 512）",
    )
    parser.add_argument("--show", type=int, default=3, help="打印的样例条数")
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> None:
    args = parse_args()
    model = torch.load(resolve(args.model), weights_only=False).to(DEVICE).eval()
    assert isinstance(model, LLM_ModelBase)

    mapper = model.vocab_map  # 与 eval/generate.py 一致，用模型自带词表
    data_dir = resolve(args.data_dir)
    data = torch.load(data_dir / f"{args.split}_data.pt", weights_only=False)

    block_size = args.block_size or getattr(model, "max_data_len", 512)
    steps = model.out_nums  # forecast steps，翻译架构为 4
    # 过滤掉会被填充的条目，避免 <PAD> 参与准确率统计
    data = [entry for entry in data if entry.size(0) >= block_size + steps]
    if not data:
        raise ValueError(
            f"{args.split} 数据中没有长度达到 {block_size + steps} 的条目"
        )

    hit1 = torch.zeros(steps)
    hit5 = torch.zeros(steps)
    ce = torch.zeros(steps)
    total = 0
    samples: list[str] = []

    with torch.no_grad():
        for _ in range(args.iters):
            x, y = get_batch(
                data=data,
                block_size=block_size,
                batch_size=args.batch_size,
                target_len=steps,
                target_offset=model._target_offset_func(block_size),
            )
            logits, _ = model(x, y)  # (B * out_nums, vocab_size)
            vocab_size = logits.shape[-1]
            logits = logits.view(-1, steps, vocab_size)  # (B, out_nums, vocab_size)
            y = y.view(-1, steps)  # (B, out_nums)

            ce += (
                F.cross_entropy(
                    logits.reshape(-1, vocab_size),
                    y.reshape(-1),
                    reduction="none",
                )
                .view(-1, steps)
                .sum(0)
                .cpu()
            )

            top = logits.topk(5, dim=-1).indices  # (B, out_nums, 5)
            hit1 += (top[..., 0] == y).sum(0).float().cpu()
            hit5 += (top == y.unsqueeze(-1)).any(-1).sum(0).float().cpu()
            total += x.shape[0]

            for i in range(min(args.show, x.shape[0])):
                samples.append(
                    "上下文尾部: "
                    + mapper.decode(x[i, -20:].tolist())
                    + "\n  预测: "
                    + mapper.decode(top[i, :, 0].tolist())
                    + "\n  真实: "
                    + mapper.decode(y[i].tolist())
                )

    print(
        f"数据: {args.split}, 条目 {len(data)}, batch {args.batch_size} × {args.iters}, "
        f"上下文 {block_size}, forecast steps {steps}, 词表 {len(mapper.chars)}"
    )
    print(f"{'step':>5}{'top-1':>9}{'top-5':>9}{'ce':>10}")
    for step in range(steps):
        print(
            f"{step:>5}{hit1[step] / total:>9.4f}{hit5[step] / total:>9.4f}"
            f"{ce[step] / total:>10.4f}"
        )
    print(f"整体 perplexity: {float(torch.exp(ce.sum() / (total * steps))):.3f}")
    for text in samples:
        print("\n" + text)


if __name__ == "__main__":
    main()