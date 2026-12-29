import argparse
from pathlib import Path

import torch

from llm_translator import LLMTranslatorModel
from shared.device import DEVICE
from shared.paths import PROJECT_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="加载自编码模型并重建输入文本")
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="模型文件路径（.pth），相对路径按项目根解析",
    )
    parser.add_argument(
        "--prompt",
        required=True,
        help="待重建的输入文本",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=0,
        help="重建长度，0 表示与输入等长",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="采样温度，0 表示贪心解码",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="输出文件路径，相对路径按项目根解析；不指定则打印到标准输出",
    )
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> None:
    args = parse_args()
    if args.temperature < 0:
        raise ValueError(f"--temperature 不能小于 0，当前为 {args.temperature}")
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
    character_mapper = model.vocab_map

    context = torch.tensor(
        character_mapper.encode(args.prompt),
        dtype=torch.long,
        device=DEVICE,
    ).view(1, -1)

    steps = args.max_new_tokens if args.max_new_tokens > 0 else context.shape[1] + 1
    with torch.no_grad():
        reconstructed = model.reconstruct(
            context,
            max_new_tokens=steps,
            temperature=args.temperature,
        )[0].tolist()
    if model.eos_id in reconstructed:
        reconstructed = reconstructed[: reconstructed.index(model.eos_id)]
    while reconstructed and reconstructed[-1] == model.pad_id:
        reconstructed.pop()
    output = character_mapper.decode(reconstructed)
    if args.out is None:
        print(output)
    else:
        resolve(args.out).write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
