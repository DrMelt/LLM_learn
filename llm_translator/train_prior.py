import argparse
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from shared.data import load_data_tensors, load_torch_mmap
from shared.device import DEVICE
from shared.paths import DATA_BUFFER, PROJECT_ROOT

from .llm_translator import LLMTranslatorModel
from .prior import EfficientPrior


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练高效向量序列先验")
    parser.add_argument(
        "--codec",
        type=Path,
        default=PROJECT_ROOT / "llm_translator" / "model" / "model_0.pth",
        help="自编码器 checkpoint 路径",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_BUFFER / "wikitext-103-raw",
        help="包含 train_data.pt 与 val_data.pt 的目录",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DATA_BUFFER / "prior_cache",
        help="高效向量缓存与先验 checkpoint 输出目录",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cache-batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--mse-weight", type=float, default=1.0)
    parser.add_argument("--stop-weight", type=float, default=0.1)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--head-nums", type=int, default=4)
    parser.add_argument("--max-entries", type=int, default=0)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--log-interval", type=int, default=50)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_codec(path: Path) -> LLMTranslatorModel:
    model = torch.load(resolve(path), weights_only=False).to(DEVICE).eval()
    assert isinstance(model, LLMTranslatorModel)
    if (
        not hasattr(model, "encoder_blocks")
        or hasattr(model, "direction_embedding")
        or not hasattr(model, "eos_id")
    ):
        raise RuntimeError("checkpoint 与当前结构不兼容，请重新训练")
    return model


def make_source_batch(
    entries: list[torch.Tensor], block_size: int, pad_id: int
) -> torch.Tensor:
    rows: list[torch.Tensor] = []
    for entry in entries:
        if entry.size(0) >= block_size:
            span = entry[-block_size:]
        else:
            pad = torch.full(
                (block_size - entry.size(0),), pad_id, dtype=entry.dtype
            )
            span = torch.cat([pad, entry])
        rows.append(span)
    return torch.stack(rows).long()


def build_cache(
    codec: LLMTranslatorModel,
    data: list[torch.Tensor],
    cache_path: Path,
    batch_size: int,
    pad_id: int,
    codec_id: str,
) -> None:
    block_size = codec.max_data_len - 1
    num_entries = len(data)
    # 预分配输出，避免 list 收集后再 cat 造成的峰值内存翻倍
    z_tensor = torch.empty(
        (num_entries, codec.max_latent_len, codec.n_embd), dtype=torch.float16
    )
    mask_tensor = torch.empty((num_entries, codec.max_latent_len), dtype=torch.bool)

    with torch.no_grad():
        for start in range(0, num_entries, batch_size):
            entries = data[start : start + batch_size]
            x = make_source_batch(entries, block_size, pad_id).to(DEVICE)
            z, _, valid = codec.encode_efficient(x)
            end = start + len(entries)
            z_tensor[start:end] = z.detach().to("cpu", torch.float16)
            mask_tensor[start:end] = valid.detach().to("cpu")
            if start % (batch_size * 20) == 0:
                print(f"缓存进度 {end} / {num_entries}")
    config = {
        "n_embd": codec.n_embd,
        "max_latent_len": codec.max_latent_len,
        "pad_id": pad_id,
        "block_size": block_size,
        "codec_id": codec_id,
    }
    torch.save(
        {"z": z_tensor, "valid": mask_tensor, "config": config},
        cache_path,
    )
    print(
        f"缓存完成 {cache_path} z={tuple(z_tensor.shape)} "
        f"valid={tuple(mask_tensor.shape)}"
    )


def load_cache(path: Path) -> tuple[torch.Tensor, torch.Tensor, dict]:
    payload = load_torch_mmap(resolve(path))
    return payload["z"], payload["valid"], payload["config"]


def cache_matches(
    codec: LLMTranslatorModel, config: dict, codec_id: str
) -> bool:
    return (
        config.get("n_embd") == codec.n_embd
        and config.get("max_latent_len") == codec.max_latent_len
        and config.get("pad_id") == codec.pad_id
        and config.get("block_size") == codec.max_data_len - 1
        and config.get("codec_id") == codec_id
    )


def ensure_cache(
    codec: LLMTranslatorModel,
    data_dir: Path,
    cache_dir: Path,
    split: str,
    batch_size: int,
    max_entries: int,
    rebuild: bool,
    codec_id: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    cache_path = cache_dir / f"prior_{split}.pt"
    if not rebuild and cache_path.exists():
        z, valid, config = load_cache(cache_path)
        if cache_matches(codec, config, codec_id):
            print(f"使用缓存 {cache_path}")
            return z, valid
        print(f"缓存配置不一致，重建 {cache_path}")

    data_path = data_dir / f"{split}_data.pt"
    data = load_data_tensors(data_path)
    if max_entries > 0:
        data = data[:max_entries]
    build_cache(
        codec, data, cache_path, batch_size, codec.pad_id, codec_id
    )
    z, valid, _ = load_cache(cache_path)
    return z, valid


def prior_loss(
    prior: EfficientPrior,
    z: torch.Tensor,
    valid: torch.Tensor,
    mse_weight: float,
    stop_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pred_z, stop_logits = prior(z, valid)
    valid_count = valid.sum()
    if int(valid_count) == 0:
        zero = z.new_zeros(())
        return zero, zero, zero, zero

    mse = F.mse_loss(pred_z[valid], z[valid])
    lengths = valid.sum(dim=1)
    last_idx = (lengths - 1).clamp_min(0)
    stop_target = torch.zeros_like(stop_logits)
    stop_target.scatter_(1, last_idx.unsqueeze(1), 1.0)
    stop_all = F.binary_cross_entropy_with_logits(
        stop_logits, stop_target, reduction="none"
    )
    stop_loss = (
        stop_all * valid.to(torch.float32)
    ).sum() / valid_count.to(torch.float32)
    total = mse_weight * mse + stop_weight * stop_loss

    predicted_stop = stop_logits >= 0
    stop_correct = (
        (predicted_stop == stop_target.bool()) & valid
    ).sum().to(torch.float32)
    stop_accuracy = stop_correct / valid_count.to(torch.float32)
    return total, mse, stop_loss, stop_accuracy


@torch.no_grad()
def evaluate_prior(
    prior: EfficientPrior,
    z: torch.Tensor,
    valid: torch.Tensor,
    batch_size: int,
    mse_weight: float,
    stop_weight: float,
) -> tuple[float, float, float, float]:
    prior.eval()
    totals = [0.0, 0.0, 0.0, 0.0]
    count = 0
    for start in range(0, z.shape[0], batch_size):
        zb = z[start : start + batch_size].to(DEVICE, torch.float32)
        vb = valid[start : start + batch_size].to(DEVICE)
        if not bool(vb.any()):
            continue
        loss, mse, stop_loss, stop_accuracy = prior_loss(
            prior, zb, vb, mse_weight, stop_weight
        )
        batch_count = zb.shape[0]
        totals[0] += float(loss) * batch_count
        totals[1] += float(mse) * batch_count
        totals[2] += float(stop_loss) * batch_count
        totals[3] += float(stop_accuracy) * batch_count
        count += batch_count
    prior.train()
    if count == 0:
        return 0.0, 0.0, 0.0, 0.0
    return tuple(value / count for value in totals)  # type: ignore[return-value]


def train_prior(args: argparse.Namespace) -> None:
    cache_dir = resolve(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    codec_path = resolve(args.codec)
    codec = load_codec(args.codec)
    codec_id = f"{codec_path}|{codec_path.stat().st_mtime_ns}"

    train_z, train_valid = ensure_cache(
        codec=codec,
        data_dir=resolve(args.data_dir),
        cache_dir=cache_dir,
        split="train",
        batch_size=args.cache_batch_size,
        max_entries=args.max_entries,
        rebuild=args.rebuild_cache,
        codec_id=codec_id,
    )
    val_z, val_valid = ensure_cache(
        codec=codec,
        data_dir=resolve(args.data_dir),
        cache_dir=cache_dir,
        split="val",
        batch_size=args.cache_batch_size,
        max_entries=args.max_entries,
        rebuild=args.rebuild_cache,
        codec_id=codec_id,
    )

    prior = EfficientPrior(
        n_embd=codec.n_embd,
        head_nums=args.head_nums,
        n_layer=args.n_layer,
        max_latent_len=codec.max_latent_len,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        prior.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = (train_z.shape[0] + args.batch_size - 1) // args.batch_size
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.epochs * steps_per_epoch, 1),
        eta_min=1e-6,
    )

    for epoch in range(args.epochs):
        prior.train()
        permutation = torch.randperm(train_z.shape[0])
        start_time = time.time()
        for step, start in enumerate(range(0, train_z.shape[0], args.batch_size)):
            indices = permutation[start : start + args.batch_size]
            zb = train_z[indices].to(DEVICE, torch.float32)
            vb = train_valid[indices].to(DEVICE)
            if not bool(vb.any()):
                continue
            loss, mse, stop_loss, stop_accuracy = prior_loss(
                prior, zb, vb, args.mse_weight, args.stop_weight
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prior.parameters(), max_norm=2.0)
            optimizer.step()
            scheduler.step()

            if step % args.log_interval == 0:
                print(
                    f"epoch {epoch}\tstep {step}\t"
                    f"loss {float(loss.detach()):.4f}\t"
                    f"mse {float(mse.detach()):.4f}\t"
                    f"stop {float(stop_loss.detach()):.4f}\t"
                    f"stop_acc {float(stop_accuracy):.3f}"
                )

        val_loss, val_mse, val_stop, val_acc = evaluate_prior(
            prior,
            val_z,
            val_valid,
            args.batch_size,
            args.mse_weight,
            args.stop_weight,
        )
        print(
            f"epoch {epoch} 完成\tval_loss {val_loss:.4f}\t"
            f"val_mse {val_mse:.4f}\tval_stop {val_stop:.4f}\t"
            f"val_stop_acc {val_acc:.3f}\t"
            f"{time.time() - start_time:.1f}s"
        )
        torch.save(prior, cache_dir / f"prior_{epoch}.pth")

    torch.save(prior, cache_dir / "prior.pth")
    print(f"先验模型已保存到 {cache_dir / 'prior.pth'}")


def main() -> None:
    train_prior(parse_args())


if __name__ == "__main__":
    main()
