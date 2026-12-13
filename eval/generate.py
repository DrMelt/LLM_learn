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
        default="换作平时，八寻会等男人醒来后再郑重道歉，但目前时间紧迫",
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
        default=PROJECT_ROOT / "reconstruction.txt",
        help="输出文件路径，相对路径按项目根解析",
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
        or not hasattr(model, "human_stop_head")
    ):
        raise RuntimeError("checkpoint 与当前结构不兼容，请重新训练")
    character_mapper = model.vocab_map

    context = torch.tensor(
        character_mapper.encode(args.prompt),
        dtype=torch.long,
        device=DEVICE,
    ).view(1, -1)

    steps = args.max_new_tokens if args.max_new_tokens > 0 else context.shape[1]
    with torch.no_grad():
        reconstructed = model.reconstruct(
            context,
            max_new_tokens=steps,
            temperature=args.temperature,
        )[0].tolist()
    output = character_mapper.decode(reconstructed)
    resolve(args.out).write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
