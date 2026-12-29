import argparse
import time
from pathlib import Path

import torch

from shared.data import load_data_tensors, load_torch_mmap
from shared.device import DEVICE
from shared.module.attention_masks import survival_prefix
from shared.paths import DATA_BUFFER, PROJECT_ROOT

from .. import EfficientPrior, LLMTranslatorModel
from ..training import prior_losses

CACHE_VERSION: int = 4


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
    parser.add_argument("--kl-weight", type=float, default=1.0)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--num-q-heads", type=int, default=None)
    parser.add_argument("--num-kv-heads", type=int, default=None)
    parser.add_argument(
        "--head-dim",
        type=int,
        default=None,
        help="每头维度，缺省时沿用 codec 的 latent_head_dim",
    )
    parser.add_argument("--max-entries", type=int, default=0)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--log-interval", type=int, default=50)
    args = parser.parse_args()
    if args.head_dim is not None and args.head_dim < 1:
        parser.error("--head-dim 必须大于 0")
    if args.num_q_heads is not None and args.num_q_heads < 1:
        parser.error("--num-q-heads 必须大于 0")
    if args.num_kv_heads is not None and args.num_kv_heads < 1:
        parser.error("--num-kv-heads 必须大于 0")
    return args


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_codec(path: Path) -> LLMTranslatorModel:
    model = torch.load(resolve(path), weights_only=False).to(DEVICE).eval()
    assert isinstance(model, LLMTranslatorModel)
    if (
        not hasattr(model, "encoder_blocks")
        or hasattr(model, "direction_embedding")
        or not hasattr(model, "eos_id")
        or not hasattr(model, "latent_dim")
        or not hasattr(model, "latent_decoder_blocks")
        or not hasattr(model, "latent_output_projection")
        or not hasattr(model, "latent_logvar_projection")
        or not hasattr(model, "prior")
        or not hasattr(model.prior, "logvar_output")
        or not hasattr(model, "human_output_projection")
        or not hasattr(model, "human_norm")
        or not hasattr(model, "head_dim")
        or not hasattr(model, "latent_head_dim")
        or not hasattr(model, "num_q_heads")
        or not hasattr(model, "num_kv_heads")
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
            pad = torch.full((block_size - entry.size(0),), pad_id, dtype=entry.dtype)
            span = torch.cat([entry, pad])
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
    posterior_mean_tensor = torch.empty(
        (num_entries, codec.max_latent_len, codec.latent_dim), dtype=torch.float16
    )
    posterior_logvar_tensor = torch.empty(
        (num_entries, codec.max_latent_len, codec.latent_dim), dtype=torch.float16
    )
    stop_tensor = torch.empty((num_entries, codec.max_latent_len), dtype=torch.float16)

    with torch.no_grad():
        for start in range(0, num_entries, batch_size):
            entries = data[start : start + batch_size]
            x = make_source_batch(entries, block_size, pad_id).to(DEVICE)
            posterior_mean, posterior_logvar, stop_prob, _ = (
                codec.encode_efficient(x)
            )
            end = start + len(entries)
            posterior_mean_tensor[start:end] = posterior_mean.detach().to(
                "cpu", torch.float16
            )
            posterior_logvar_tensor[start:end] = posterior_logvar.detach().to(
                "cpu", torch.float16
            )
            stop_tensor[start:end] = stop_prob.detach().to("cpu", torch.float16)
            if start % (batch_size * 20) == 0:
                print(f"缓存进度 {end} / {num_entries}")
    config = {
        "latent_dim": codec.latent_dim,
        "max_latent_len": codec.max_latent_len,
        "pad_id": pad_id,
        "block_size": block_size,
        "codec_id": codec_id,
        "cache_version": CACHE_VERSION,
    }
    torch.save(
        {
            "posterior_mean": posterior_mean_tensor,
            "posterior_logvar": posterior_logvar_tensor,
            "stop_prob": stop_tensor,
            "config": config,
        },
        cache_path,
    )
    print(
        f"缓存完成 {cache_path} "
        f"posterior_mean={tuple(posterior_mean_tensor.shape)} "
        f"posterior_logvar={tuple(posterior_logvar_tensor.shape)} "
        f"stop_prob={tuple(stop_tensor.shape)}"
    )


def load_cache(path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    payload = load_torch_mmap(resolve(path))
    return (
        payload["posterior_mean"],
        payload["posterior_logvar"],
        payload["stop_prob"],
        payload["config"],
    )


def cache_matches(codec: LLMTranslatorModel, config: dict, codec_id: str) -> bool:
    return (
        config.get("cache_version") == CACHE_VERSION
        and config.get("latent_dim") == codec.latent_dim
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cache_path = cache_dir / f"prior_{split}.pt"
    if not rebuild and cache_path.exists():
        try:
            posterior_mean, posterior_logvar, stop_prob, config = load_cache(
                cache_path
            )
        except (KeyError, RuntimeError, ValueError):
            print(f"缓存格式过旧，重建 {cache_path}")
        else:
            if cache_matches(codec, config, codec_id):
                print(f"使用缓存 {cache_path}")
                return posterior_mean, posterior_logvar, stop_prob
            print(f"缓存配置不一致，重建 {cache_path}")

    data_path = data_dir / f"{split}_data.pt"
    data = load_data_tensors(data_path)
    if max_entries > 0:
        data = data[:max_entries]
    build_cache(codec, data, cache_path, batch_size, codec.pad_id, codec_id)
    posterior_mean, posterior_logvar, stop_prob, _ = load_cache(cache_path)
    return posterior_mean, posterior_logvar, stop_prob


def prior_loss(
    prior: EfficientPrior,
    posterior_mean: torch.Tensor,
    posterior_logvar: torch.Tensor,
    stop_prob: torch.Tensor,
    kl_weight: float,
    *,
    sample: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """训练/评估先验：后验 q(z|x) 与先验 p(z|z_<t) 的加权 KL。

    ``sample=True`` 时从后验重参数化采样前缀 z（与联合训练一致），
    否则使用确定性均值 posterior_mean（与联合训练评估一致）。
    """
    z = (
        posterior_mean
        + torch.exp(0.5 * posterior_logvar) * torch.randn_like(posterior_mean)
        if sample
        else posterior_mean
    )
    soft_prefix = survival_prefix(stop_prob.detach().clamp(0.0, 1.0))
    loss, kl, mse, _ = prior_losses(
        prior,
        z,
        posterior_mean,
        posterior_logvar,
        soft_prefix,
        kl_weight,
    )
    return loss, kl, mse


@torch.no_grad()
def evaluate_prior(
    prior: EfficientPrior,
    posterior_mean: torch.Tensor,
    posterior_logvar: torch.Tensor,
    stop_prob: torch.Tensor,
    batch_size: int,
    kl_weight: float,
) -> tuple[float, float, float]:
    prior.eval()
    totals = [0.0, 0.0, 0.0]
    count = 0
    for start in range(0, posterior_mean.shape[0], batch_size):
        mean_batch = posterior_mean[start : start + batch_size].to(
            DEVICE, torch.float32
        )
        logvar_batch = posterior_logvar[start : start + batch_size].to(
            DEVICE, torch.float32
        )
        stop_batch = stop_prob[start : start + batch_size].to(DEVICE, torch.float32)
        loss, kl, mse = prior_loss(
            prior,
            mean_batch,
            logvar_batch,
            stop_batch,
            kl_weight,
            sample=False,
        )
        batch_count = mean_batch.shape[0]
        totals[0] += float(loss) * batch_count
        totals[1] += float(kl) * batch_count
        totals[2] += float(mse) * batch_count
        count += batch_count
    prior.train()
    if count == 0:
        return 0.0, 0.0, 0.0
    return (
        totals[0] / count,
        totals[1] / count,
        totals[2] / count,
    )


def train_prior(args: argparse.Namespace) -> None:
    cache_dir = resolve(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    codec_path = resolve(args.codec)
    codec = load_codec(args.codec)
    codec_id = f"{codec_path}|{codec_path.stat().st_mtime_ns}"

    train_mean, train_logvar, train_stop = ensure_cache(
        codec=codec,
        data_dir=resolve(args.data_dir),
        cache_dir=cache_dir,
        split="train",
        batch_size=args.cache_batch_size,
        max_entries=args.max_entries,
        rebuild=args.rebuild_cache,
        codec_id=codec_id,
    )
    val_mean, val_logvar, val_stop = ensure_cache(
        codec=codec,
        data_dir=resolve(args.data_dir),
        cache_dir=cache_dir,
        split="val",
        batch_size=args.cache_batch_size,
        max_entries=args.max_entries,
        rebuild=args.rebuild_cache,
        codec_id=codec_id,
    )

    num_q_heads = (
        codec.num_q_heads if args.num_q_heads is None else args.num_q_heads
    )
    num_kv_heads = (
        codec.num_kv_heads if args.num_kv_heads is None else args.num_kv_heads
    )
    prior = EfficientPrior(
        n_embd=codec.latent_dim,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=codec.latent_head_dim if args.head_dim is None else args.head_dim,
        n_layer=args.n_layer,
        max_latent_len=codec.max_latent_len,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        prior.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = (
        train_mean.shape[0] + args.batch_size - 1
    ) // args.batch_size
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.epochs * steps_per_epoch, 1),
        eta_min=1e-6,
    )

    for epoch in range(args.epochs):
        prior.train()
        permutation = torch.randperm(train_mean.shape[0])
        start_time = time.time()
        for step, start in enumerate(
            range(0, train_mean.shape[0], args.batch_size)
        ):
            indices = permutation[start : start + args.batch_size]
            mean_batch = train_mean[indices].to(DEVICE, torch.float32)
            logvar_batch = train_logvar[indices].to(DEVICE, torch.float32)
            stop_batch = train_stop[indices].to(DEVICE, torch.float32)
            loss, kl, mse = prior_loss(
                prior,
                mean_batch,
                logvar_batch,
                stop_batch,
                args.kl_weight,
                sample=True,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prior.parameters(), max_norm=2.0)
            optimizer.step()
            scheduler.step()

            if step % args.log_interval == 0:
                print(
                    f"epoch {epoch}\tstep {step}\t"
                    f"loss {float(loss.detach()):.3f}\t"
                    f"kl {float(kl.detach()):.3f}\t"
                    f"mse {float(mse.detach()):.3f}"
                )

        val_loss, val_kl, val_mse = evaluate_prior(
            prior,
            val_mean,
            val_logvar,
            val_stop,
            args.batch_size,
            args.kl_weight,
        )
        print(
            f"epoch {epoch} 完成\tval_loss {val_loss:.3f}\t"
            f"val_kl {val_kl:.3f}\tval_mse {val_mse:.3f}\t"
            f"{time.time() - start_time:.1f}s"
        )
        torch.save(prior, cache_dir / f"prior_{epoch}.pth")

    torch.save(prior, cache_dir / "prior.pth")
    print(f"先验模型已保存到 {cache_dir / 'prior.pth'}")


def main() -> None:
    train_prior(parse_args())


if __name__ == "__main__":
    main()
