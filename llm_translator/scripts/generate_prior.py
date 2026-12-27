import argparse
from pathlib import Path

import torch

from shared.device import DEVICE
from shared.paths import PROJECT_ROOT

from .. import LLMTranslatorModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从高效向量先验采样并解码人类文本")
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "llm_translator" / "model" / "model_0.pth",
        help="联合训练模型 checkpoint 路径",
    )
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--max-latent-len", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--latent-stop-threshold", type=float, default=0.5)
    parser.add_argument("--stop-on-eos", action="store_true", default=True)
    parser.add_argument("--no-stop-on-eos", dest="stop_on_eos", action="store_false")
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
    codec = torch.load(resolve(args.model), weights_only=False).to(DEVICE).eval()
    assert isinstance(codec, LLMTranslatorModel)
    if (
        not hasattr(codec, "encoder_blocks")
        or hasattr(codec, "direction_embedding")
        or not hasattr(codec, "eos_id")
        or not hasattr(codec, "latent_dim")
        or not hasattr(codec, "latent_decoder_blocks")
        or not hasattr(codec, "latent_output_projection")
        or not hasattr(codec, "human_output_projection")
        or not hasattr(codec, "human_norm")
        or not hasattr(codec, "prior")
        or not hasattr(codec, "head_dim")
        or not hasattr(codec, "latent_head_dim")
        or not hasattr(codec, "num_q_heads")
        or not hasattr(codec, "num_kv_heads")
    ):
        raise RuntimeError("checkpoint 与当前结构不兼容，请重新训练")

    prior = codec.prior

    max_latent_len = args.max_latent_len or prior.max_latent_len
    max_new_tokens = args.max_new_tokens or codec.max_data_len
    outputs: list[str] = []

    with torch.no_grad():
        for index in range(args.count):
            z, valid_mask = prior.generate(
                batch_size=1,
                max_latent_len=max_latent_len,
                stop_threshold=args.latent_stop_threshold,
            )
            human = codec.decode_efficient(
                z,
                valid_mask,
                max_new_tokens=max_new_tokens,
                temperature=args.temperature,
                stop_on_eos=args.stop_on_eos,
            )
            ids = human[0].tolist()
            if codec.eos_id in ids:
                ids = ids[: ids.index(codec.eos_id)]
            while ids and ids[-1] == codec.pad_id:
                ids.pop()
            text = codec.vocab_map.decode(ids)
            outputs.append(
                f"样本 {index} 有效高效长度 {int(valid_mask[0].sum())}\n{text}"
            )
            print(outputs[-1])

    resolve(args.out).write_text("\n\n".join(outputs), encoding="utf-8")
    print(f"生成结果已保存到 {resolve(args.out)}")


if __name__ == "__main__":
    main()
