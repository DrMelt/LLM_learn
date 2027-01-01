import argparse
import pickle
from contextlib import suppress
from pathlib import Path

import torch
from rich.cells import cell_len
from rich.text import Text

from shared import model_env
from shared.data import CharacterMapper
from shared.device import DEVICE
from shared.paths import DATA_BUFFER, PROJECT_ROOT

from .. import LLMTranslatorModel


def _bf16_supported(device: torch.device) -> bool:
    if device.type == "cuda":
        # 排除仅靠软件模拟 BF16 的老架构，确保确实能获得硬件加速
        return torch.cuda.is_bf16_supported(including_emulation=False)
    if device.type == "cpu":
        caps = torch.cpu.get_capabilities()
        return bool(
            caps.get("avx512_bf16")
            or caps.get("amx_bf16")
            or caps.get("bf16")
            or caps.get("sve_bf16")
            or caps.get("sve2_bf16")
        )
    return torch.amp.is_autocast_available(device.type)


def _configure_matmul_precision(
    device: torch.device, enabled: bool = True
) -> None:
    """配置加速器的 FP32 矩阵乘精度；CPU 保持 PyTorch 默认精度。"""
    if device.type == "cpu":
        return
    torch.set_float32_matmul_precision("high" if enabled else "highest")
    # 原生全局接口不一定覆盖第三方加速器（如 MUSA），
    # 对暴露 allow_tf32 的后端同步设置其精度开关。
    backend_names = [device.type]
    if device.type == "musa":
        backend_names.extend(("musa", "mudnn"))
    for backend_name in dict.fromkeys(backend_names):
        backend = getattr(torch.backends, backend_name, None)
        if backend is None:
            continue
        for target in (getattr(backend, "matmul", None), backend):
            if target is None:
                continue
            with suppress(Exception):
                if hasattr(target, "allow_tf32"):
                    target.allow_tf32 = enabled


def _fp16_supported(device: torch.device) -> bool:
    if device.type == "cuda":
        if not torch.cuda.is_available() or not torch.amp.is_autocast_available(
            device.type
        ):
            return False
        # FP16 Tensor Core 需要 Volta（sm70）及以上架构
        major, _minor = torch.cuda.get_device_capability(device)
        return major >= 7
    if device.type == "cpu":
        caps = torch.cpu.get_capabilities()
        return bool(
            caps.get("avx512_fp16")
            or caps.get("amx_fp16")
            or caps.get("fp16_arith")
        )
    if device.type == "mps":
        return torch.backends.mps.is_available() and torch.amp.is_autocast_available(
            device.type
        )
    return torch.amp.is_autocast_available(device.type)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 llm_translator 自编码模型")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="快速验证模式：小批量、短序列、少量步数且不保存模型",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="训练总步数（必须大于 0，且与 --total-steps 一致；缺省时由 --total-steps 推导）",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="单次前向批量")
    parser.add_argument("--accum-steps", type=int, default=None, help="梯度累积步数")
    parser.add_argument(
        "--eval-interval", type=int, default=None, help="评估与日志间隔"
    )
    parser.add_argument("--eval-iters", type=int, default=None, help="评估迭代数")
    parser.add_argument("--eval-batch-size", type=int, default=None, help="评估批量")
    parser.add_argument(
        "--max-data-len", type=int, default=None, help="训练片段最大长度"
    )
    parser.add_argument(
        "--data-limit", type=int, default=None, help="仅使用前 N 条数据，0 表示全部"
    )
    parser.add_argument(
        "--save-iters", type=int, default=None, help="模型保存间隔，0 表示不保存"
    )
    parser.add_argument(
        "--load-model",
        action="store_true",
        help="从模型目录最新 checkpoint 续训",
    )
    parser.add_argument("--warmup-iters", type=int, default=None, help="学习率预热步数")
    parser.add_argument(
        "--total-steps",
        type=int,
        default=None,
        help="WSD 学习率调度的总步数（预热 + 稳定 + 衰减）",
    )
    parser.add_argument(
        "--stable-frac",
        type=float,
        default=None,
        help="WSD 稳定段终点占总步数的比例，其后线性衰减到 --decay-eta-min",
    )
    parser.add_argument(
        "--decay-eta-min",
        type=float,
        default=None,
        help="WSD 衰减末段的学习率下限",
    )
    parser.add_argument(
        "--length-price",
        type=float,
        default=None,
        help="长度价格，需远小于重建 CE 收益以免潜向量长度塌缩",
    )
    parser.add_argument(
        "--length-price-warmup-iters",
        type=int,
        default=None,
        help="长度价格从 0 线性升到目标值的步数，0 表示直接使用目标值",
    )
    parser.add_argument(
        "--stop-loss-weight",
        type=float,
        default=None,
        help="内容充分性停止监督（BCE）的权重，0 表示关闭",
    )
    parser.add_argument(
        "--stop-sufficiency-lambda",
        type=float,
        default=None,
        help="可微期望目标 E_q[CE(K)+λK] 中每个潜位置的长度代价 λ",
    )
    parser.add_argument(
        "--stop-sufficiency-lambda-warmup-iters",
        type=int,
        default=None,
        help="充分性目标中长度惩罚 λ 从 0 线性升到目标值的步数，0 表示直接使用目标值",
    )
    parser.add_argument(
        "--stop-sufficiency-temperature",
        type=float,
        default=None,
        help="局部边界软标签 BCE 的温度 T，越小目标越接近硬 0/1",
    )
    parser.add_argument(
        "--stop-sufficiency-interval",
        type=int,
        default=None,
        help="每隔多少步执行一次局部三点充分性探针",
    )
    parser.add_argument(
        "--stop-sufficiency-samples",
        type=int,
        default=None,
        help="每次充分性探针采样的样本数，0 表示整个 batch",
    )
    parser.add_argument(
        "--position-variance-weight",
        type=float,
        default=None,
        help="逐位置方差下限 hinge 的权重，0 表示关闭",
    )
    parser.add_argument(
        "--prefix-truncation-prob",
        type=float,
        default=None,
        help="训练期随机截断潜前缀到 k∈[8,L] 的概率，0 表示关闭",
    )
    parser.add_argument(
        "--prob-mask-strength",
        type=float,
        default=None,
        help="软路径掩码强度，缩放双路径反向的乘法值门控 p ** strength，1 为原始 p",
    )
    parser.add_argument(
        "--prob-mask-strength-warmup-iters",
        type=int,
        default=None,
        help="概率掩码强度从 0 线性升到目标值的步数，0 表示直接使用目标值",
    )
    parser.add_argument(
        "--grad-log-interval",
        type=int,
        default=None,
        help="梯度贡献统计间隔，0 表示关闭（默认与 eval_interval 对齐）",
    )
    parser.add_argument(
        "--length-bucket-size",
        type=int,
        default=None,
        help="批内变长采样的长度桶宽，0 表示逐样本独立采样",
    )
    parser.add_argument(
        "--num-q-heads",
        type=int,
        default=None,
        help="注意力 query 头数",
    )
    parser.add_argument(
        "--num-kv-heads",
        type=int,
        default=None,
        help="注意力 key/value 头数，缺省时与 query 头数相同",
    )
    parser.add_argument(
        "--head-dim",
        type=int,
        default=None,
        help="人类语言侧注意力每头维度，不通过 n_embd / num_q_heads 推导",
    )
    parser.add_argument(
        "--latent-head-dim",
        type=int,
        default=None,
        help="潜向量侧注意力每头维度，不通过 latent_dim / num_q_heads 推导",
    )
    parser.add_argument(
        "--model-dir", type=Path, default=None, help="模型保存/加载目录"
    )
    precision_group = parser.add_mutually_exclusive_group()
    precision_group.add_argument(
        "--bf16",
        action="store_true",
        help="启用 BF16 混合精度（autocast）加速训练，参数、梯度与评估保持 FP32"
        "（需要设备原生 BF16 支持）",
    )
    precision_group.add_argument(
        "--fp16",
        action="store_true",
        help="启用 FP16 混合精度（autocast + GradScaler）加速训练，参数、梯度与评估"
        "保持 FP32（需要设备原生 FP16 支持）",
    )
    parser.add_argument(
        "--fp16-init-scale",
        type=float,
        default=1024.0,
        help="FP16 GradScaler 初始损失缩放倍数，仅 --fp16 时生效（默认 1024）",
    )
    parser.add_argument(
        "--no-tf32",
        action="store_true",
        help="禁用加速器上 FP32 矩阵乘的 TF32 加速（默认开启）",
    )
    args = parser.parse_args()
    warmup_explicit = args.warmup_iters is not None

    normal_defaults = {
        "batch_size": 64,
        "accum_steps": 8,
        "eval_interval": 100,
        "eval_iters": 20,
        "eval_batch_size": 16,
        "max_data_len": 256,
        "data_limit": 0,
        "save_iters": 1000,
        "warmup_iters": 4096,
        "stable_frac": 0.8,
        "decay_eta_min": 1e-5,
        "length_price": 0.002,
        "length_price_warmup_iters": 1000,
        "prob_mask_strength": 1.0,
        "prob_mask_strength_warmup_iters": 0,
        "stop_loss_weight": 0.1,
        "stop_sufficiency_lambda": 0.1,
        "stop_sufficiency_lambda_warmup_iters": 2000,
        "stop_sufficiency_temperature": 0.05,
        "stop_sufficiency_interval": 4,
        "stop_sufficiency_samples": 8,
        "position_variance_weight": 0.5,
        "prefix_truncation_prob": 0.1,
        "grad_log_interval": 100,
        "length_bucket_size": 32,
        "num_q_heads": 4,
        "num_kv_heads": 4,
        "head_dim": 16,
        "latent_head_dim": 32,
    }
    quick_defaults = {
        "batch_size": 16,
        "accum_steps": 1,
        "eval_interval": 5,
        "eval_iters": 2,
        "eval_batch_size": 4,
        "max_data_len": 64,
        "data_limit": 2000,
        "save_iters": 0,
        "warmup_iters": 10,
        "stable_frac": 0.75,
        "decay_eta_min": 1e-5,
        "length_price": 0.002,
        "length_price_warmup_iters": 10,
        "prob_mask_strength": 1.0,
        "prob_mask_strength_warmup_iters": 0,
        "stop_loss_weight": 0.1,
        "stop_sufficiency_lambda": 0.1,
        "stop_sufficiency_lambda_warmup_iters": 10,
        "stop_sufficiency_temperature": 0.05,
        "stop_sufficiency_interval": 4,
        "stop_sufficiency_samples": 4,
        "position_variance_weight": 0.5,
        "prefix_truncation_prob": 0.1,
        "grad_log_interval": 5,
        "length_bucket_size": 32,
        "num_q_heads": 4,
        "num_kv_heads": 4,
        "head_dim": 16,
        "latent_head_dim": 32,
    }
    defaults = quick_defaults if args.quick else normal_defaults
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    default_steps = 20 if args.quick else 160000
    if args.max_steps is None:
        args.max_steps = (
            args.total_steps if args.total_steps is not None else default_steps
        )
    if args.total_steps is None:
        args.total_steps = args.max_steps if args.max_steps > 0 else default_steps

    if args.max_data_len < 2 or args.max_data_len > 256:
        parser.error("--max-data-len 必须在 2 到 256 之间")
    if args.max_steps < 0 or args.data_limit < 0 or args.warmup_iters < 1:
        parser.error("--max-steps、--data-limit 不能为负，--warmup-iters 必须大于 0")
    if args.max_steps == 0:
        parser.error("WSD 调度需要有限的训练步数，--max-steps 必须大于 0")
    if args.grad_log_interval < 0:
        parser.error("--grad-log-interval 不能为负")
    if args.total_steps < 2:
        parser.error("--max-steps 与 --total-steps 必须大于 1")
    if args.max_steps != args.total_steps:
        parser.error("--max-steps 必须与 --total-steps 相同")
    # 未显式指定 warmup 时，为短训练自动收缩到总步数的约 1/10
    if not warmup_explicit and args.warmup_iters >= args.total_steps:
        args.warmup_iters = max(1, args.total_steps // 10)
    if args.warmup_iters >= args.total_steps:
        parser.error("--warmup-iters 必须小于 --total-steps")
    if not 0.0 < args.stable_frac <= 1.0:
        parser.error("--stable-frac 必须位于 (0, 1] 之间")
    if args.decay_eta_min < 0:
        parser.error("--decay-eta-min 不能为负")
    stable_steps = int(round(args.total_steps * args.stable_frac))
    if stable_steps < args.warmup_iters:
        parser.error("--stable-frac 过小，稳定段必须不短于预热步数")
    if args.length_bucket_size < 0:
        parser.error("--length-bucket-size 不能为负")
    if args.num_q_heads < 1 or args.num_kv_heads < 1:
        parser.error("--num-q-heads 与 --num-kv-heads 必须大于 0")
    if args.num_q_heads % args.num_kv_heads != 0:
        parser.error("--num-q-heads 必须能被 --num-kv-heads 整除")
    if args.head_dim < 1 or args.latent_head_dim < 1:
        parser.error("--head-dim 与 --latent-head-dim 必须大于 0")
    if args.length_price < 0 or args.length_price_warmup_iters < 0:
        parser.error("--length-price 与 --length-price-warmup-iters 不能为负")
    if args.prob_mask_strength < 0 or args.prob_mask_strength_warmup_iters < 0:
        parser.error(
            "--prob-mask-strength 与 --prob-mask-strength-warmup-iters 不能为负"
        )
    if args.stop_loss_weight < 0:
        parser.error("--stop-loss-weight 不能为负")
    if args.stop_sufficiency_lambda < 0:
        parser.error("--stop-sufficiency-lambda 不能为负")
    if args.stop_sufficiency_lambda_warmup_iters < 0:
        parser.error("--stop-sufficiency-lambda-warmup-iters 不能为负")
    if args.stop_sufficiency_temperature <= 0:
        parser.error("--stop-sufficiency-temperature 必须大于 0")
    if args.stop_sufficiency_interval < 1:
        parser.error("--stop-sufficiency-interval 必须大于 0")
    if args.stop_sufficiency_samples < 0:
        parser.error("--stop-sufficiency-samples 不能为负")
    if args.position_variance_weight < 0:
        parser.error("--position-variance-weight 不能为负")
    if not 0.0 <= args.prefix_truncation_prob <= 1.0:
        parser.error("--prefix-truncation-prob 必须位于 [0, 1] 之间")
    if args.bf16 and not _bf16_supported(DEVICE):
        parser.error(f"--bf16 需要设备支持 BF16 autocast，当前设备: {DEVICE}")
    if args.fp16 and not _fp16_supported(DEVICE):
        parser.error(f"--fp16 需要设备支持 FP16 autocast，当前设备: {DEVICE}")
    if args.fp16_init_scale <= 0:
        parser.error("--fp16-init-scale 必须大于 0")
    args.precision = "fp16" if args.fp16 else "bf16" if args.bf16 else "fp32"

    if args.model_dir is None:
        dir_name = "model_quick" if args.quick else "model"
        args.model_dir = PROJECT_ROOT / "llm_translator" / dir_name
    else:
        args.model_dir = (
            args.model_dir
            if args.model_dir.is_absolute()
            else PROJECT_ROOT / args.model_dir
        )
    args.log_dir = (
        PROJECT_ROOT
        / "tf-logs"
        / ("llm_translator_quick" if args.quick else "llm_translator")
    )
    return args


def _print_kv_section(title: str, rows: list[tuple[str, str]]) -> None:
    """按统一风格输出分组信息：标题加粗，键值左对齐，长值按项折行。"""
    width = model_env.CONSOLE.width
    model_env.CONSOLE.print(Text(""), soft_wrap=True)
    model_env.CONSOLE.print(Text(title, style="bold cyan"), soft_wrap=True)
    for key, value in rows:
        for line in _format_kv_line(key, value, width):
            model_env.CONSOLE.print(line, soft_wrap=True)


def _format_kv_line(key: str, value: str, width: int, indent: int = 14) -> list[Text]:
    """把以双空格分隔的 ``key=value`` 列表排成对齐多行，避免折断键值内部。"""
    prefix = f"{key:<12}  "
    available = max(width - len(prefix), 1)
    items: list[Text] = []
    for token in value.split("  "):
        if not token:
            continue
        if cell_len(token) <= available:
            items.append(Text(token))
        else:
            items.extend(model_env.wrap_text(Text(token), available))
    return model_env.pack_items(prefix, items, width, indent, prefix_style="cyan")


def _print_launch_info(args: argparse.Namespace, train_env: model_env.TrainEnv) -> None:
    """输出设备、路径、模型超参数与完整训练配置。"""
    device_rows: list[tuple[str, str]] = [
        ("device", str(train_env.device)),
    ]
    if train_env.device.type == "cuda":
        device_rows.append(
            ("gpu", torch.cuda.get_device_name(train_env.device))
        )
    no_tf32 = getattr(args, "no_tf32", False)
    precision_label = {
        "fp32": (
            "fp32 (TF32 matmul)"
            if train_env.device.type != "cpu" and not no_tf32
            else "fp32"
        ),
        "bf16": "bf16 (autocast)",
        "fp16": (
            "fp16 (autocast + GradScaler, "
            f"init_scale={args.fp16_init_scale:g})"
        ),
    }[args.precision]
    device_rows.extend(
        [
            ("precision", precision_label),
            ("model_dir", str(args.model_dir)),
            ("log_dir", str(args.log_dir)),
        ]
    )
    _print_kv_section("运行环境", device_rows)

    assert train_env.model is not None
    model = train_env.model
    model_rows: list[tuple[str, str]] = []
    if isinstance(model, LLMTranslatorModel):
        model_rows.extend(
            [
                (
                    "n_embd",
                    (
                        f"n_embd={model.n_embd}  latent_dim={model.latent_dim}  "
                        f"num_q_heads={model.num_q_heads}  "
                        f"num_kv_heads={model.num_kv_heads}  "
                        f"head_dim={model.head_dim}  "
                        f"latent_head_dim={model.latent_head_dim}"
                    ),
                ),
                (
                    "layers",
                    (
                        f"encoder={len(model.encoder_blocks)}  "
                        f"latent_decoder={len(model.latent_decoder_blocks)}  "
                        f"decoder={len(model.decoder_blocks)}  "
                        f"prior={len(model.prior.blocks)}"
                    ),
                ),
                (
                    "lengths",
                    (
                        f"max_data_len={model.max_data_len}  "
                        f"max_latent_len={model.max_latent_len}  "
                        f"stop_threshold={model.stop_threshold}"
                    ),
                ),
                (
                    "weights",
                    (
                        f"eos={model.eos_weight}  "
                        f"prior_kl={model.prior_kl_weight}"
                    ),
                ),
                (
                    "regularizer",
                    (
                        f"var={model.regularizer.variance_weight}  "
                        f"cov={model.regularizer.covariance_weight}  "
                        f"mean={model.regularizer.mean_weight}  "
                        f"norm={model.regularizer.norm_weight}  "
                        f"var_target={model.regularizer.variance_target}  "
                        f"pos_var={model.regularizer.position_variance_weight}"
                    ),
                ),
            ]
        )
        if args.load_model:
            model_rows.append(("checkpoint", f"续训自 {args.model_dir}"))
        else:
            model_rows.append(("checkpoint", "新建模型"))
    _print_kv_section("模型", model_rows)

    effective_batch = args.batch_size * args.accum_steps
    train_rows: list[tuple[str, str]] = [
        (
            "batch",
            (
                f"batch_size={args.batch_size}  accum_steps={args.accum_steps}  "
                f"effective_batch={effective_batch}"
            ),
        ),
        (
            "eval",
            (
                f"eval_interval={args.eval_interval}  eval_iters={args.eval_iters}  "
                f"eval_batch_size={args.eval_batch_size}"
            ),
        ),
        (
            "schedule",
            (
                f"max_steps={args.max_steps}  save_iters={args.save_iters}  "
                f"warmup_iters={args.warmup_iters}  total_steps={args.total_steps}  "
                f"stable_frac={args.stable_frac:g}  "
                f"decay_eta_min={args.decay_eta_min:g}"
            ),
        ),
        (
            "data",
            (
                f"max_data_len={args.max_data_len}  data_limit={args.data_limit or 'all'}  "
                f"length_bucket_size={args.length_bucket_size}"
            ),
        ),
        (
            "length_price",
            (
                f"target={args.length_price}  "
                f"warmup_iters={args.length_price_warmup_iters}"
            ),
        ),
        (
            "mask_strength",
            (
                f"target={args.prob_mask_strength}  "
                f"warmup_iters={args.prob_mask_strength_warmup_iters}"
            ),
        ),
        (
            "stop_supervision",
            (
                f"weight={args.stop_loss_weight}  "
                f"lambda={args.stop_sufficiency_lambda}  "
                f"lambda_warmup={args.stop_sufficiency_lambda_warmup_iters}  "
                f"temperature={args.stop_sufficiency_temperature}  "
                f"interval={args.stop_sufficiency_interval}  "
                f"samples={args.stop_sufficiency_samples or 'all'}"
            ),
        ),
        (
            "prefix_truncation",
            f"prob={args.prefix_truncation_prob}",
        ),
        (
            "grad_log",
            f"grad_log_interval={args.grad_log_interval}"
            + ("（关闭）" if args.grad_log_interval == 0 else ""),
        ),
    ]
    assert train_env.train_data is not None and train_env.val_data is not None
    train_rows.append(
        (
            "dataset",
            f"train={len(train_env.train_data)}  val={len(train_env.val_data)}",
        )
    )
    _print_kv_section("训练配置", train_rows)

    if (
        args.grad_log_interval > 0
        and args.eval_interval > 0
        and args.eval_interval % args.grad_log_interval != 0
    ):
        warning = Text(
            f"提示：grad_log_interval={args.grad_log_interval} 不整除 "
            f"eval_interval={args.eval_interval}，评估时的梯度诊断可能不是当前步；"
            "可将 grad_log_interval 设为 eval_interval 的约数。",
            style="yellow",
        )
        for line in model_env.wrap_text(warning, model_env.CONSOLE.width):
            model_env.CONSOLE.print(line, soft_wrap=True)


def train() -> None:
    args = parse_args()
    model_dir = args.model_dir
    data_dir = DATA_BUFFER / "wikitext-103-raw"

    train_env = model_env.TrainEnv()
    _configure_matmul_precision(train_env.device, enabled=not args.no_tf32)
    train_env.setup_tensorboard(args.log_dir)

    if not args.load_model:
        with (data_dir / "character_mapper.pkl").open("rb") as f:
            character_mapper: CharacterMapper = pickle.load(f)
        model = LLMTranslatorModel(
            character_mapper,
            n_embd=64,
            latent_dim=128,
            num_q_heads=args.num_q_heads,
            num_kv_heads=args.num_kv_heads,
            head_dim=args.head_dim,
            latent_head_dim=args.latent_head_dim,
            n_layer_encode=4,
            n_layer_decode=2,
            max_latent_len=32,
            max_data_len=256,
            stop_threshold=0.5,
            length_price=args.length_price,
            latent_variance_weight=0.5,
            latent_covariance_weight=0.5,
            latent_mean_weight=0.2,
            latent_norm_weight=0.0,
            variance_target=0.5,
            eos_weight=1.0,
            prior_n_layer=4,
            prior_kl_weight=0.1,
            prob_mask_strength=args.prob_mask_strength,
            latent_position_variance_weight=args.position_variance_weight,
        )
        train_env.set_model(model)
    else:
        train_env.load_latest_model(save_dir=model_dir)
        if isinstance(train_env.model, LLMTranslatorModel) and (
            not hasattr(train_env.model, "head_dim")
            or not hasattr(train_env.model, "latent_head_dim")
            or not hasattr(train_env.model, "num_q_heads")
            or not hasattr(train_env.model, "num_kv_heads")
            or not hasattr(train_env.model, "latent_output_projection")
            or not hasattr(train_env.model, "latent_logvar_projection")
            or not hasattr(train_env.model, "human_output_projection")
            or not hasattr(train_env.model, "human_norm")
            or not hasattr(train_env.model, "latent_norm")
            or getattr(train_env.model.latent_norm, "weight", None) is not None
            or not hasattr(train_env.model, "prior")
            or not hasattr(train_env.model.prior, "logvar_output")
            or not hasattr(train_env.model, "stop_norm")
            or not hasattr(train_env.model, "stop_content_head")
            or not hasattr(train_env.model, "stop_position_bias")
        ):
            raise RuntimeError("checkpoint 与当前结构不兼容，请重新训练")
    assert train_env.model is not None
    if args.load_model and train_env.model.iter_n >= args.total_steps:
        raise RuntimeError(
            f"checkpoint 步数 {train_env.model.iter_n} 已达到 --total-steps {args.total_steps}，"
            "请增大 --total-steps 或新建模型"
        )
    train_env.model.grad_log_interval = args.grad_log_interval
    train_env.model.length_price = args.length_price
    train_env.model.length_price_warmup_iters = args.length_price_warmup_iters
    train_env.model.prob_mask_strength = args.prob_mask_strength
    train_env.model.prob_mask_strength_warmup_iters = (
        args.prob_mask_strength_warmup_iters
    )
    train_env.model.length_bucket_size = args.length_bucket_size
    train_env.model.precision = args.precision
    train_env.model.stop_loss_weight = args.stop_loss_weight
    train_env.model.stop_sufficiency_lambda = args.stop_sufficiency_lambda
    train_env.model.stop_sufficiency_lambda_warmup_iters = (
        args.stop_sufficiency_lambda_warmup_iters
    )
    train_env.model.stop_sufficiency_temperature = args.stop_sufficiency_temperature
    train_env.model.stop_sufficiency_interval = args.stop_sufficiency_interval
    train_env.model.stop_sufficiency_samples = args.stop_sufficiency_samples
    train_env.model.prefix_truncation_prob = args.prefix_truncation_prob
    train_env.model.regularizer.position_variance_weight = (
        args.position_variance_weight
    )
    train_env.model_summary(input_size=(1, args.max_data_len))

    train_env.setup_optimizers(
        learning_rate=2e-4,
        warmup_iters=args.warmup_iters,
        precision=args.precision,
        fp16_init_scale=args.fp16_init_scale,
        total_steps=args.total_steps,
        stable_steps=int(round(args.total_steps * args.stable_frac)),
        decay_eta_min=args.decay_eta_min,
    )

    train_env.load_data(
        data_dir / "train_data.pt",
        data_dir / "val_data.pt",
    )
    if args.data_limit > 0:
        assert train_env.train_data is not None
        assert train_env.val_data is not None
        train_env.train_data = train_env.train_data[: args.data_limit]
        train_env.val_data = train_env.val_data[: args.data_limit]

    _print_launch_info(args, train_env)

    train_env.train_loop(
        save_iters=args.save_iters,
        eval_interval=args.eval_interval,
        batch_size=args.batch_size,  # 第二段在完整上下文上输出词表分布，单批显存需求高于旧结构
        eval_iters=args.eval_iters,
        max_data_len=args.max_data_len,
        save_dir=model_dir,
        accum_steps=args.accum_steps,  # 正常模式有效 batch = 64 * 8 = 512
        eval_batch_size=args.eval_batch_size,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    train()
