import argparse
from pathlib import Path

import torch
from torchview import draw_graph

from shared.paths import PROJECT_ROOT

from .. import LLMTranslatorModel

SUPPORTED_FORMATS: frozenset[str] = frozenset({"png", "svg", "pdf"})
DEFAULT_TEXT: str = "hello world, this is llm translator."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用 torchview 绘制 llm_translator 的计算图"
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "llm_translator" / "model" / "model_0.pth",
        help="模型 checkpoint 路径，相对路径按项目根解析",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "输出文件路径，后缀 .png/.svg/.pdf 决定输出格式；"
            "缺省时保存到 llm_translator/figures/output/torchview_llm_translator_*.png"
        ),
    )
    parser.add_argument("--depth", type=int, default=1, help="展示的模块嵌套深度")
    parser.add_argument(
        "--direction",
        choices=("TB", "LR"),
        default="TB",
        help="图布局方向，TB 为自顶向下，LR 为从左到右",
    )
    parser.add_argument("--seq-len", type=int, default=16, help="示例输入序列长度")
    parser.add_argument("--batch-size", type=int, default=1, help="示例输入批量大小")
    parser.add_argument(
        "--text",
        default=DEFAULT_TEXT,
        help="用于构造示例输入 idx 的文本",
    )
    parser.add_argument(
        "--with-loss",
        action="store_true",
        help="同时传入 targets，展示含 prior 与正则项的完整训练计算图",
    )
    parser.add_argument(
        "--no-roll",
        dest="roll",
        action="store_false",
        default=True,
        help="关闭 torchview 对重复模块节点的折叠",
    )
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def resolve_output(args: argparse.Namespace) -> tuple[Path, str]:
    tag = "training" if args.with_loss else "forward"
    if args.out is None:
        path = (
            PROJECT_ROOT
            / "llm_translator"
            / "figures"
            / "output"
            / f"torchview_llm_translator_{tag}.png"
        )
    else:
        path = resolve(args.out)
        if path.suffix.removeprefix(".").lower() not in SUPPORTED_FORMATS:
            path = path.with_suffix(".png")
    return path, path.suffix.removeprefix(".").lower()


def load_model(path: Path) -> LLMTranslatorModel:
    model = torch.load(resolve(path), map_location="cpu", weights_only=False)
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
        or not hasattr(model, "prior")
        or not hasattr(model.prior, "logvar_output")
        or not hasattr(model, "head_dim")
        or not hasattr(model, "latent_head_dim")
        or not hasattr(model, "num_q_heads")
        or not hasattr(model, "num_kv_heads")
    ):
        raise RuntimeError("checkpoint 与当前结构不兼容，请重新训练")
    return model.eval()


def build_inputs(
    model: LLMTranslatorModel,
    *,
    text: str,
    seq_len: int,
    batch_size: int,
    with_loss: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
    if batch_size < 1:
        raise ValueError("--batch-size 必须大于 0")
    max_seq_len = model.max_data_len - 1 if with_loss else model.max_data_len
    if seq_len < 1 or seq_len > max_seq_len:
        raise ValueError(f"--seq-len 必须在 1 到 {max_seq_len} 之间")

    mapper = model.vocab_map
    unk_id = mapper.stoi.get(mapper.unk_token, 0)
    ids = [mapper.stoi.get(ch, unk_id) for ch in text][:seq_len]
    if not ids:
        ids = [unk_id]
    ids.extend([model.pad_id] * (seq_len - len(ids)))

    idx = torch.tensor(ids, dtype=torch.long).unsqueeze(0).repeat(batch_size, 1)
    has_padding = bool((idx == model.pad_id).any())
    targets: torch.Tensor | None = None
    if with_loss:
        eos = torch.full((batch_size, 1), model.eos_id, dtype=torch.long)
        targets = torch.cat([idx, eos], dim=1)
    return idx, targets, has_padding


def main() -> None:
    args = parse_args()
    if args.depth < 0:
        raise ValueError("--depth 不能为负")

    model = load_model(args.model)
    out, fmt = resolve_output(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    idx, targets, has_padding = build_inputs(
        model,
        text=args.text,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        with_loss=args.with_loss,
    )
    input_data: dict[str, torch.Tensor] = {"idx": idx}
    if targets is not None:
        input_data["targets"] = targets

    graph = draw_graph(
        model,
        input_data=input_data,
        depth=args.depth,
        device="cpu",
        graph_name=f"llm_translator_{'training' if args.with_loss else 'forward'}",
        graph_dir=args.direction,
        roll=args.roll,
        expand_nested=True,
        hide_module_functions=True,
        hide_inner_tensors=True,
        show_shapes=True,
        mode="eval",
        directory=str(out.parent),
        filename=f"{out.stem}.gv",
        has_padding=has_padding,
    )
    graph.visual_graph.render(outfile=str(out), format=fmt, cleanup=True)

    print(f"模型: {model.__class__.__name__} ({resolve(args.model)})")
    print(
        f"输入: idx={tuple(idx.shape)}, "
        f"targets={None if targets is None else tuple(targets.shape)}, "
        f"has_padding={has_padding}"
    )
    print(
        f"torchview: depth={args.depth}, direction={args.direction}, roll={args.roll}"
    )
    print(f"计算图已生成: {out}")


if __name__ == "__main__":
    main()
