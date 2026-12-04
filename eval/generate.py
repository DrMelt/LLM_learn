import argparse
from pathlib import Path

import torch

from shared.device import DEVICE
from shared.model_base import LLM_ModelBase
from shared.paths import PROJECT_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="加载模型并生成续写文本")
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="模型文件路径（.pth），相对路径按项目根解析",
    )
    parser.add_argument(
        "--prompt",
        default="换作平时，八寻会等男人醒来后再郑重道歉，但目前时间紧迫",
        help="生成起始文本",
    )
    parser.add_argument("--max-new-tokens", type=int, default=2000)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "forecast.txt",
        help="输出文件路径，相对路径按项目根解析",
    )
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> None:
    args = parse_args()
    if args.temperature <= 0:
        raise ValueError(f"--temperature 必须大于 0，当前为 {args.temperature}")
    model: LLM_ModelBase = (
        torch.load(resolve(args.model), weights_only=False).to(DEVICE).eval()
    )
    character_mapper = model.vocab_map

    context = torch.tensor(
        character_mapper.encode(args.prompt),
        dtype=torch.long,
        device=DEVICE,
    ).view(1, -1)

    with torch.no_grad():
        generated = model.generate(
            context,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )[0].tolist()
    output = character_mapper.decode(generated)
    resolve(args.out).write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
