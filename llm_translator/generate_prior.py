import argparse
from pathlib import Path

import torch

from shared.device import DEVICE
from shared.paths import DATA_BUFFER, PROJECT_ROOT

from .llm_translator import LLMTranslatorModel
from .prior import EfficientPrior


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从高效向量先验采样并解码人类文本")
    parser.add_argument(
        "--codec",
        type=Path,
        default=PROJECT_ROOT / "llm_translator" / "model" / "model_0.pth",
        help="自编码器 checkpoint 路径",
    )
    parser.add_argument(
        "--prior",
        type=Path,
        default=DATA_BUFFER / "prior_cache" / "prior.pth",
        help="先验模型 checkpoint 路径",
    )
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--max-latent-len", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--stop-threshold", type=float, default=0.5)
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "prior_generations.txt",
    )
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> None:
    args = parse_args()
    codec = torch.load(resolve(args.codec), weights_only=False).to(DEVICE).eval()
    assert isinstance(codec, LLMTranslatorModel)
    if (
        not hasattr(codec, "encoder_blocks")
        or hasattr(codec, "direction_embedding")
        or not hasattr(codec, "human_stop_head")
    ):
        raise RuntimeError("checkpoint 与当前结构不兼容，请重新训练")

    prior = torch.load(resolve(args.prior), weights_only=False).to(DEVICE).eval()
    assert isinstance(prior, EfficientPrior)
    if prior.n_embd != codec.n_embd or prior.max_latent_len != codec.max_latent_len:
        raise RuntimeError("先验与编解码器的配置不一致")

    max_latent_len = args.max_latent_len or prior.max_latent_len
    max_new_tokens = args.max_new_tokens or codec.max_data_len
    outputs: list[str] = []

    with torch.no_grad():
        for index in range(args.count):
            z, valid_mask = prior.generate(
                batch_size=1,
                max_latent_len=max_latent_len,
                stop_threshold=args.stop_threshold,
            )
            human = codec.decode_efficient(
                z,
                valid_mask,
                max_new_tokens=max_new_tokens,
                temperature=args.temperature,
                stop_threshold=args.stop_threshold,
            )
            ids = human[0].tolist()
            while ids and ids[-1] == codec.pad_id:
                ids.pop()
            text = codec.vocab_map.decode(ids)
            outputs.append(f"样本 {index} 有效高效长度 {int(valid_mask[0].sum())}\n{text}")
            print(outputs[-1])

    resolve(args.out).write_text("\n\n".join(outputs), encoding="utf-8")
    print(f"生成结果已保存到 {resolve(args.out)}")


if __name__ == "__main__":
    main()
