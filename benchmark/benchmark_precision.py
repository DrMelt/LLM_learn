"""测试不同数值精度下的矩阵乘算力。

在指定设备上对 FP64、FP32（IEEE/TF32）、FP16、BF16 与 FP8 做
方阵乘法基准测试，输出耗时与 TFLOPS；不可用精度会跳过并说明。
"""

import argparse
import importlib
import importlib.util
import math
import os
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text
from torch.nn import functional as F

CONSOLE: Console = Console(highlight=False, soft_wrap=True)
DEFAULT_SIZE: int = 4096
PRECISION_ORDER: tuple[str, ...] = ("fp64", "fp32", "tf32", "fp16", "bf16", "fp8")
PRECISION_LABELS: dict[str, str] = {
    "fp64": "FP64",
    "fp32": "FP32 (IEEE)",
    "tf32": "FP32 (TF32)",
    "fp16": "FP16",
    "bf16": "BF16",
    "fp8": "FP8",
}
PRECISION_DTYPES: dict[str, torch.dtype] = {
    "fp64": torch.float64,
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}
FP8_CANDIDATE_NAMES: tuple[str, ...] = (
    "float8_e4m3fn",
    "float8_e4m3fnuz",
    "float8_e5m2",
    "float8_e5m2fnuz",
)
FP8_LABELS: dict[str, str] = {
    "float8_e4m3fn": "FP8 (E4M3)",
    "float8_e4m3fnuz": "FP8 (E4M3FNUZ)",
    "float8_e5m2": "FP8 (E5M2)",
    "float8_e5m2fnuz": "FP8 (E5M2FNUZ)",
}
# 第三方 PyTorch 后端需要先导入以注册设备类型
OPTIONAL_BACKENDS: dict[str, tuple[str, ...]] = {
    "musa": ("torch_musa",),
    "xla": ("torch_xla", "torch_xla.core.xla_model"),
}
BACKEND_STATE: dict[str, bool] = {}


def ensure_backend(device_type: str) -> bool:
    """按需导入并注册第三方后端，返回是否可用。"""
    if device_type not in OPTIONAL_BACKENDS:
        return True
    if device_type in BACKEND_STATE:
        return BACKEND_STATE[device_type]
    modules = OPTIONAL_BACKENDS[device_type]
    try:
        if importlib.util.find_spec(modules[0]) is None:
            BACKEND_STATE[device_type] = False
            return False
    except Exception:
        BACKEND_STATE[device_type] = False
        return False
    ok = True
    for module_name in modules:
        try:
            importlib.import_module(module_name)
        except Exception:
            ok = False
            break
    BACKEND_STATE[device_type] = ok
    return ok


def parse_device_spec(spec: str) -> torch.device:
    """解析设备字符串，并在需要时导入注册 TPU/MUSA 后端。"""
    normalized = spec.strip()
    if not normalized:
        raise RuntimeError("设备字符串为空")
    if normalized.lower() == "auto":
        return auto_device()
    device_type = normalized.split(":", 1)[0].lower()
    if device_type in ("tpu", "xla"):
        if not ensure_backend("xla"):
            raise RuntimeError("无法加载 torch_xla，无法使用 TPU/XLA 设备")
        if device_type == "tpu":
            normalized = "xla" + normalized[len("tpu") :]
    elif device_type in OPTIONAL_BACKENDS:
        if not ensure_backend(device_type):
            raise RuntimeError(
                f"无法加载 {OPTIONAL_BACKENDS[device_type][0]}，"
                f"无法使用 {device_type.upper()} 设备"
            )
    return torch.device(normalized)


def _xla_model_module() -> object | None:
    if not ensure_backend("xla"):
        return None
    return sys.modules.get("torch_xla.core.xla_model")


def _xla_runtime_module() -> object | None:
    if not ensure_backend("xla"):
        return None
    xla = sys.modules.get("torch_xla")
    return getattr(xla, "runtime", None) if xla is not None else None


def _xla_synchronize() -> None:
    xla = sys.modules.get("torch_xla")
    sync = getattr(xla, "sync", None) if xla is not None else None
    if callable(sync):
        try:
            sync(wait=True)
            return
        except TypeError:
            try:
                sync()
                return
            except Exception:
                pass
        except Exception:
            pass
    xm = _xla_model_module()
    if xm is not None:
        mark_step = getattr(xm, "mark_step", None)
        if callable(mark_step):
            try:
                mark_step()
            except Exception:
                pass


def _xla_available(device: torch.device) -> bool:
    runtime = _xla_runtime_module()
    device_count = getattr(runtime, "device_count", None)
    if callable(device_count):
        try:
            count = int(device_count())
            if count <= 0:
                return False
            if device.index is not None and not 0 <= device.index < count:
                return False
            return True
        except Exception:
            pass
    xm = _xla_model_module()
    xla_device = getattr(xm, "xla_device", None) if xm is not None else None
    if not callable(xla_device):
        return False
    try:
        index = device.index if device.index is not None else 0
        try:
            return xla_device(index) is not None
        except TypeError:
            return xla_device() is not None
    except Exception:
        return False


class _XlaBackend:
    """兼容 torch_xla 的简单后端代理。"""

    @staticmethod
    def is_available() -> bool:
        return _xla_available(torch.device("xla"))

    @staticmethod
    def device_count() -> int:
        runtime = _xla_runtime_module()
        for method_name in ("device_count", "world_size"):
            method = getattr(runtime, method_name, None) if runtime else None
            if callable(method):
                try:
                    return int(method())
                except Exception:
                    continue
        xm = _xla_model_module()
        for method_name in ("xrt_world_size", "get_xla_device_count"):
            method = getattr(xm, method_name, None) if xm else None
            if callable(method):
                try:
                    return int(method())
                except Exception:
                    continue
        return 0

    @staticmethod
    def current_device() -> int:
        runtime = _xla_runtime_module()
        for method_name in ("local_ordinal", "global_ordinal"):
            method = getattr(runtime, method_name, None) if runtime else None
            if callable(method):
                try:
                    return int(method())
                except Exception:
                    continue
        return 0

    @staticmethod
    def synchronize(device: torch.device | None = None) -> None:
        _xla_synchronize()

    @staticmethod
    def get_device_name(device: torch.device | int | None = None) -> str:
        runtime = _xla_runtime_module()
        device_type = getattr(runtime, "device_type", None) if runtime else None
        if callable(device_type):
            try:
                value = device_type()
                if value:
                    return str(value).upper()
            except Exception:
                pass
        return "XLA"


_XLA_BACKEND: _XlaBackend = _XlaBackend()


@dataclass
class BenchResult:
    key: str
    label: str
    latency_ms: float | None = None
    tflops: float | None = None
    parallelism: float | None = None
    note: str = ""

    @property
    def measured(self) -> bool:
        return self.tflops is not None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="测试各数值精度下的矩阵乘算力（TFLOPS）"
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="测试设备；auto 自动选择可用加速器，否则使用 CPU；"
        "支持 tpu、xla、musa、cuda、xpu、mps、cpu 等；"
        "TPU 需安装 torch_xla，MUSA 需安装 torch_musa",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=0,
        help=f"方阵边长 N；0 表示使用默认 {DEFAULT_SIZE}",
    )
    parser.add_argument("--warmup", type=int, default=3, help="预热迭代次数")
    parser.add_argument("--iters", type=int, default=10, help="计时迭代次数")
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="CPU 线程数；0 表示使用全部逻辑核心",
    )
    parser.add_argument(
        "--precisions",
        default="all",
        help="逗号分隔的精度列表，可选 "
        + ",".join(PRECISION_ORDER)
        + "；all 表示全部",
    )
    args = parser.parse_args()

    if args.size < 0:
        parser.error("--size 不能为负")
    if 0 < args.size < 16:
        parser.error("--size 至少为 16")
    if args.warmup < 0:
        parser.error("--warmup 不能为负")
    if args.iters < 1:
        parser.error("--iters 必须大于 0")
    if args.threads < 0:
        parser.error("--threads 不能为负")
    try:
        requested_device = (
            None if args.device == "auto" else parse_device_spec(args.device)
        )
    except (RuntimeError, ValueError) as exc:
        parser.error(f"无效设备 {args.device!r}: {exc}")
    if requested_device is not None and not device_is_available(requested_device):
        parser.error(f"设备不可用: {args.device}")

    precision_names: list[str] = []
    if args.precisions.strip().lower() == "all":
        precision_names = list(PRECISION_ORDER)
    else:
        seen: set[str] = set()
        for item in args.precisions.split(","):
            name = item.strip().lower()
            if not name:
                continue
            if name not in PRECISION_ORDER:
                parser.error(
                    f"未知精度 {name!r}，可选：{', '.join(PRECISION_ORDER)}"
                )
            if name not in seen:
                seen.add(name)
                precision_names.append(name)
        if not precision_names:
            parser.error("至少需要指定一个精度")
    args.precision_names = precision_names
    return args


def device_is_available(device: torch.device) -> bool:
    if device.type == "cpu":
        return True
    if device.type == "xla":
        return _xla_available(device)
    if device.type == "musa" and not ensure_backend("musa"):
        return False
    backend = _device_module(device)
    probed = False
    if backend is not None:
        is_available = getattr(backend, "is_available", None)
        if callable(is_available):
            probed = True
            try:
                if not is_available():
                    return False
            except Exception:
                return False
        device_count = getattr(backend, "device_count", None)
        if callable(device_count):
            probed = True
            try:
                count = int(device_count())
            except Exception:
                count = None
            if count is not None:
                if count <= 0:
                    return False
                if device.index is not None and not 0 <= device.index < count:
                    return False
    if probed:
        return True
    try:
        torch.empty(1, device=device)
    except Exception:
        return False
    return True


def auto_device() -> torch.device:
    accelerator = getattr(torch, "accelerator", None)
    current = getattr(accelerator, "current_accelerator", None)
    if callable(current):
        try:
            candidate = current(check_available=True)
        except TypeError:
            try:
                candidate = current()
            except Exception:
                candidate = None
        except Exception:
            candidate = None
        if candidate is not None:
            device = torch.device(candidate)
            if device_is_available(device):
                return device
    for name in ("cuda", "musa", "xpu", "mps", "mtia", "xla"):
        if name in OPTIONAL_BACKENDS and not ensure_backend(name):
            continue
        try:
            device = torch.device(name)
        except Exception:
            continue
        if device_is_available(device):
            return device
    return torch.device("cpu")


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return auto_device()
    return parse_device_spec(name)


def configure_cpu_threads(requested: int) -> int:
    """设置 CPU 矩阵乘的线程数，0 表示使用全部逻辑核心。"""
    available = os.cpu_count() or 1
    threads = requested if requested > 0 else available
    torch.set_num_threads(max(threads, 1))
    return torch.get_num_threads()


def _device_module(device: torch.device) -> object | None:
    """返回设备类型对应的 torch 后端模块。"""
    if device.type == "xla":
        return _XLA_BACKEND
    if device.type == "musa" and not ensure_backend("musa"):
        return None
    get_device_module = getattr(torch, "get_device_module", None)
    if callable(get_device_module):
        try:
            module = get_device_module(device)
        except Exception:
            module = None
        if module is not None:
            return module
    return getattr(torch, device.type, None)


def _synchronize(device: torch.device) -> None:
    """兼容不同后端签名的设备同步。"""
    if device.type == "cpu":
        return
    if device.type == "xla":
        _xla_synchronize()
        return
    module = _device_module(device)
    synchronize = getattr(module, "synchronize", None)
    if not callable(synchronize):
        return
    try:
        synchronize(device)
    except TypeError:
        synchronize()


def _device_index(device: torch.device, module: object | None) -> int:
    """解析设备索引，缺省时使用后端的当前设备。"""
    if device.index is not None:
        return device.index
    current_device = getattr(module, "current_device", None)
    if callable(current_device):
        try:
            return int(current_device())
        except Exception:
            pass
    accelerator = getattr(torch, "accelerator", None)
    current_index = getattr(accelerator, "current_device_index", None)
    if callable(current_index):
        try:
            return int(current_index())
        except Exception:
            pass
    return 0


def _brief_error(exc: BaseException) -> str:
    lines = str(exc).strip().splitlines()
    detail = lines[0] if lines else ""
    message = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
    return message if len(message) <= 160 else message[:157] + "..."


def _probe_dtype(device: torch.device, dtype: torch.dtype) -> tuple[bool, str]:
    try:
        x = torch.ones((16, 16), device=device, dtype=dtype)
        y = torch.mm(x, x)
        _synchronize(device)
        if not bool(torch.isfinite(y.float()).all()):
            return False, "运算结果包含非有限值"
    except Exception as exc:
        return False, _brief_error(exc)
    return True, ""


def _tf32_supported(device: torch.device) -> tuple[bool, str]:
    """通过实际矩阵乘结果探测高精度 FP32 模式是否生效。"""
    previous = torch.get_float32_matmul_precision()
    try:
        a = torch.randn((128, 128), device=device, dtype=torch.float32)
        b = torch.randn((128, 128), device=device, dtype=torch.float32)
        torch.set_float32_matmul_precision("highest")
        reference = torch.mm(a, b)
        torch.set_float32_matmul_precision("high")
        candidate = torch.mm(a, b)
        _synchronize(device)
        if not bool(torch.isfinite(reference).all()) or not bool(
            torch.isfinite(candidate).all()
        ):
            return False, "探测结果包含非有限值"
        if torch.equal(candidate, reference):
            return False, "当前设备未启用高精度 FP32 矩阵乘"
    except Exception as exc:
        return False, _brief_error(exc)
    finally:
        torch.set_float32_matmul_precision(previous)
    return True, ""


def _fp8_dtype_candidates() -> list[tuple[str, torch.dtype]]:
    candidates: list[tuple[str, torch.dtype]] = []
    for name in FP8_CANDIDATE_NAMES:
        dtype = getattr(torch, name, None)
        if isinstance(dtype, torch.dtype):
            candidates.append((name, dtype))
    return candidates


def _make_fp8_scaled_mm_runner(
    device: torch.device, size: int, dtype: torch.dtype
) -> tuple[Callable[[], None] | None, str]:
    scaled_mm = getattr(torch, "_scaled_mm", None)
    if not callable(scaled_mm):
        return None, "当前 PyTorch 未提供 _scaled_mm"
    last_reason = ""
    for out_dtype in (torch.bfloat16, torch.float16, torch.float32):
        try:
            probe_a = torch.ones((16, 16), device=device, dtype=torch.float32).to(
                dtype
            )
            probe_b = torch.ones((16, 16), device=device, dtype=torch.float32).to(
                dtype
            )
            scale_a = torch.ones(1, dtype=torch.float32, device=device)
            scale_b = torch.ones(1, dtype=torch.float32, device=device)
            probe_out = scaled_mm(
                probe_a,
                probe_b.t(),
                scale_a,
                scale_b,
                out_dtype=out_dtype,
            )
            _synchronize(device)
            if not bool(torch.isfinite(probe_out.float()).all()):
                continue
        except Exception as exc:
            last_reason = _brief_error(exc)
            continue
        try:
            a = torch.randn((size, size), device=device, dtype=torch.float32).to(
                dtype
            )
            b = torch.randn((size, size), device=device, dtype=torch.float32).to(
                dtype
            )
            out = torch.empty((size, size), device=device, dtype=out_dtype)
            try:
                scaled_mm(
                    a,
                    b.t(),
                    scale_a,
                    scale_b,
                    out_dtype=out_dtype,
                    out=out,
                )
                _synchronize(device)
                use_out = True
            except (TypeError, RuntimeError):
                out = scaled_mm(
                    a,
                    b.t(),
                    scale_a,
                    scale_b,
                    out_dtype=out_dtype,
                )
                _synchronize(device)
                use_out = False
            if not bool(torch.isfinite(out.float()).all()):
                return None, "运算结果包含非有限值"
            if use_out:
                out_buf = out

                def run_scaled_out() -> None:
                    scaled_mm(
                        a,
                        b.t(),
                        scale_a,
                        scale_b,
                        out_dtype=out_dtype,
                        out=out_buf,
                    )

                return run_scaled_out, ""

            def run_scaled() -> None:
                scaled_mm(
                    a,
                    b.t(),
                    scale_a,
                    scale_b,
                    out_dtype=out_dtype,
                )

            return run_scaled, ""
        except Exception as exc:
            last_reason = _brief_error(exc)
            continue
    return None, last_reason or "当前设备不支持 FP8 缩放矩阵乘"


def _make_fp8_matmul_runner(
    device: torch.device, size: int, dtype: torch.dtype
) -> tuple[Callable[[], None] | None, str]:
    try:
        probe_a = torch.ones((16, 16), device=device, dtype=torch.float32).to(dtype)
        probe_b = torch.ones((16, 16), device=device, dtype=torch.float32).to(dtype)
        probe_out = torch.mm(probe_a, probe_b)
        _synchronize(device)
        if not bool(torch.isfinite(probe_out.float()).all()):
            return None, "运算结果包含非有限值"
    except Exception as exc:
        return None, _brief_error(exc)
    try:
        a = torch.randn((size, size), device=device, dtype=torch.float32).to(dtype)
        b = torch.randn((size, size), device=device, dtype=torch.float32).to(dtype)
        if device.type == "cpu":
            weight = b.t().contiguous()
            F.linear(a, weight)

            def run_linear() -> None:
                F.linear(a, weight)

            return run_linear, ""
        out = torch.empty((size, size), device=device, dtype=dtype)
        try:
            torch.mm(a, b, out=out)

            def run_mm_out() -> None:
                torch.mm(a, b, out=out)

            return run_mm_out, ""
        except (TypeError, RuntimeError):
            torch.mm(a, b)

            def run_mm() -> None:
                torch.mm(a, b)

            return run_mm, ""
    except Exception as exc:
        return None, _brief_error(exc)


def _prepare_fp8_runner(
    device: torch.device, size: int
) -> tuple[str, Callable[[], None] | None, str]:
    """自动探测当前设备支持的 FP8 数据类型与矩阵乘路径。"""
    reasons: list[str] = []
    for name, dtype in _fp8_dtype_candidates():
        runner, reason = _make_fp8_scaled_mm_runner(device, size, dtype)
        if runner is None:
            runner, fallback_reason = _make_fp8_matmul_runner(device, size, dtype)
            if runner is None:
                reason = fallback_reason or reason
        if runner is not None:
            label = FP8_LABELS.get(name, f"FP8 ({name})")
            return label, runner, ""
        if reason and reason not in reasons:
            reasons.append(reason)
    if not reasons:
        reasons.append("当前 PyTorch 构建未提供 float8 数据类型")
    return "FP8", None, f"当前设备不支持 FP8 矩阵乘（{reasons[0]}）"


def _mm_out_supported(device: torch.device, dtype: torch.dtype) -> bool:
    if device.type == "cpu":
        return False
    try:
        x = torch.ones((16, 16), device=device, dtype=dtype)
        out = torch.empty_like(x)
        torch.mm(x, x, out=out)
        _synchronize(device)
        return bool(torch.isfinite(out.float()).all())
    except Exception:
        return False


def _make_matmul_runner(
    device: torch.device, size: int, dtype: torch.dtype
) -> Callable[[], None]:
    def random_matrix() -> torch.Tensor:
        if dtype in (torch.float32, torch.float64):
            return torch.randn((size, size), device=device, dtype=dtype)
        return torch.randn((size, size), device=device, dtype=torch.float32).to(dtype)

    a = random_matrix()
    b = random_matrix()
    if device.type == "cpu":
        # CPU 上 torch.mm 的 FP16 会走单线程回退路径；F.linear 会进入
        # MKL/oneDNN 的多线程 GEMM，等价于 a @ b（weight 取 b 的转置）。
        weight = b.t().contiguous()

        def run_cpu() -> None:
            F.linear(a, weight)

        return run_cpu

    if _mm_out_supported(device, dtype):
        out = torch.empty((size, size), device=device, dtype=dtype)

        def run_out() -> None:
            torch.mm(a, b, out=out)

        return run_out

    def run_mm() -> None:
        torch.mm(a, b)

    return run_mm


@contextmanager
def _matmul_precision(precision: str) -> Iterator[None]:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def _time_callable(
    fn: Callable[[], None],
    device: torch.device,
    warmup: int,
    iters: int,
) -> tuple[float, float | None]:
    for _ in range(warmup):
        fn()
    _synchronize(device)
    if device.type == "xla":
        total_ms = 0.0
        for _ in range(iters):
            start_wall = time.perf_counter()
            fn()
            _synchronize(device)
            total_ms += (time.perf_counter() - start_wall) * 1000.0
        return total_ms / iters, None
    if device.type != "cpu":
        event_class = getattr(torch, "Event", None)
        try:
            start = event_class(device=device, enable_timing=True)
            end = event_class(device=device, enable_timing=True)
            start.record()
            for _ in range(iters):
                fn()
            end.record()
            _synchronize(device)
            elapsed_ms = float(start.elapsed_time(end)) / iters
            if elapsed_ms > 0 and math.isfinite(elapsed_ms):
                return elapsed_ms, None
        except Exception:
            pass
        _synchronize(device)
    start_wall = time.perf_counter()
    start_cpu = time.process_time()
    for _ in range(iters):
        fn()
    if device.type != "cpu":
        _synchronize(device)
    wall = time.perf_counter() - start_wall
    cpu = time.process_time() - start_cpu
    elapsed_ms = wall * 1000.0 / iters
    parallelism = cpu / wall if device.type == "cpu" and wall > 0 else None
    return elapsed_ms, parallelism


def _measure(
    key: str,
    label: str,
    runner: Callable[[], None],
    device: torch.device,
    size: int,
    warmup: int,
    iters: int,
) -> BenchResult:
    elapsed_ms, parallelism = _time_callable(runner, device, warmup, iters)
    elapsed_ms = max(elapsed_ms, 1e-6)
    tflops = 2.0 * size**3 / (elapsed_ms / 1000.0) / 1e12
    return BenchResult(key, label, elapsed_ms, tflops, parallelism)


def benchmark_precision(
    key: str,
    device: torch.device,
    size: int,
    warmup: int,
    iters: int,
) -> BenchResult:
    label = PRECISION_LABELS[key]
    try:
        if key == "fp64":
            ok, reason = _probe_dtype(device, torch.float64)
            if not ok:
                return BenchResult(key, label, note=reason)
            runner = _make_matmul_runner(device, size, torch.float64)
            return _measure(key, label, runner, device, size, warmup, iters)

        if key == "fp32":
            ok, reason = _probe_dtype(device, torch.float32)
            if not ok:
                return BenchResult(key, label, note=reason)
            with _matmul_precision("highest"):
                runner = _make_matmul_runner(device, size, torch.float32)
                return _measure(key, label, runner, device, size, warmup, iters)

        if key == "tf32":
            ok, reason = _tf32_supported(device)
            if not ok:
                return BenchResult(key, label, note=reason)
            with _matmul_precision("high"):
                runner = _make_matmul_runner(device, size, torch.float32)
                return _measure(key, label, runner, device, size, warmup, iters)

        if key in ("fp16", "bf16"):
            dtype = PRECISION_DTYPES[key]
            ok, reason = _probe_dtype(device, dtype)
            if not ok:
                return BenchResult(key, label, note=reason)
            runner = _make_matmul_runner(device, size, dtype)
            return _measure(key, label, runner, device, size, warmup, iters)

        if key == "fp8":
            label, runner, reason = _prepare_fp8_runner(device, size)
            if runner is None:
                return BenchResult(key, label, note=reason)
            return _measure(key, label, runner, device, size, warmup, iters)
    except Exception as exc:
        return BenchResult(key, label, note=f"运行失败: {_brief_error(exc)}")
    return BenchResult(key, label, note="未知精度")


def _device_name(module: object | None, device: torch.device, index: int) -> str:
    get_device_name = getattr(module, "get_device_name", None)
    if callable(get_device_name):
        try:
            name = get_device_name(index)
            if name:
                return str(name)
        except Exception:
            pass
    get_device_properties = getattr(module, "get_device_properties", None)
    if callable(get_device_properties):
        try:
            properties = get_device_properties(index)
            if isinstance(properties, dict):
                name = properties.get("name")
            else:
                name = getattr(properties, "name", None)
            if name:
                return str(name)
        except Exception:
            pass
    return device.type


def _device_capability(module: object | None, device: torch.device, index: int) -> str:
    get_device_capability = getattr(module, "get_device_capability", None)
    if callable(get_device_capability):
        try:
            capability = get_device_capability(index)
            if isinstance(capability, (tuple, list)) and len(capability) >= 2:
                return f"cc {capability[0]}.{capability[1]}"
            if isinstance(capability, dict):
                major = capability.get("major")
                minor = capability.get("minor")
                if major is not None and minor is not None:
                    return f"cc {major}.{minor}"
        except Exception:
            pass
    return ""


def _device_memory_gib(module: object | None, device: torch.device, index: int) -> str:
    if module is _XLA_BACKEND:
        runtime = _xla_runtime_module()
        info = getattr(runtime, "memory_info", None) if runtime else None
        if callable(info):
            try:
                free_memory, total_memory = info(device)
                if int(total_memory) > 0:
                    return f"{int(total_memory) / 1024**3:.1f} GiB"
            except Exception:
                pass
        return ""
    total_memory: int | None = None
    get_device_properties = getattr(module, "get_device_properties", None)
    if callable(get_device_properties):
        try:
            properties = get_device_properties(index)
            if isinstance(properties, dict):
                total_memory = properties.get("total_memory")
            else:
                total_memory = getattr(properties, "total_memory", None)
        except Exception:
            total_memory = None
    if total_memory is None:
        mem_get_info = getattr(module, "mem_get_info", None)
        if callable(mem_get_info):
            try:
                info = mem_get_info(device)
                if isinstance(info, tuple) and len(info) >= 2:
                    total_memory = info[1]
            except Exception:
                total_memory = None
    if total_memory is None:
        recommended = getattr(module, "recommended_max_memory", None)
        if callable(recommended):
            try:
                total_memory = recommended()
            except Exception:
                total_memory = None
    if total_memory is None:
        return ""
    return f"{total_memory / 1024**3:.1f} GiB"


def _format_device_info(device: torch.device) -> str:
    if device.type == "cpu":
        threads = torch.get_num_threads()
        try:
            capability = torch.backends.cpu.get_cpu_capability()
        except Exception:
            capability = ""
        suffix = f", {capability}" if capability else ""
        return f"cpu ({threads} 线程{suffix})"
    if device.type == "xla":
        name = _device_name(_XLA_BACKEND, device, 0)
        index = _device_index(device, _XLA_BACKEND)
        memory = _device_memory_gib(_XLA_BACKEND, device, index)
        detail = f" ({memory})" if memory else ""
        return f"xla:{index}  {name}{detail}"

    module = _device_module(device)
    index = _device_index(device, module)
    name = _device_name(module, device, index)
    capability = _device_capability(module, device, index)
    memory = _device_memory_gib(module, device, index)
    details = [part for part in (capability, memory) if part]
    detail = f" ({', '.join(details)})" if details else ""
    return f"{device.type}:{index}  {name}{detail}"


def _format_flops(flops: int) -> str:
    if flops >= 10**12:
        return f"{flops / 10**12:.2f} TFLOP"
    if flops >= 10**9:
        return f"{flops / 10**9:.2f} GFLOP"
    return f"{flops / 10**6:.2f} MFLOP"


def _format_tflops(value: float) -> str:
    if value >= 1000:
        return f"{value:,.1f}"
    if value >= 100:
        return f"{value:.1f}"
    if value >= 1:
        return f"{value:.2f}"
    if value >= 0.01:
        return f"{value:.3f}"
    return f"{value:.4g}"


def _print_environment(
    device: torch.device, size: int, warmup: int, iters: int
) -> None:
    flops = 2 * size**3
    CONSOLE.print(
        Text.assemble(
            ("设备  ", "bold cyan"),
            (_format_device_info(device), ""),
        )
    )
    CONSOLE.print(
        Text.assemble(
            ("环境  ", "bold cyan"),
            (
                f"PyTorch {torch.__version__}  "
                f"{size}×{size}×{size}  {_format_flops(flops)}/次  "
                f"warmup={warmup}  iters={iters}",
                "",
            ),
        )
    )


def _print_results(results: list[BenchResult]) -> None:
    fp32 = next((r for r in results if r.key == "fp32" and r.measured), None)
    baseline = fp32.tflops if fp32 is not None else None

    table = Table(
        box=box.HORIZONTALS,
        show_edge=False,
        pad_edge=False,
        header_style="bold cyan",
        title="不同精度矩阵乘算力",
        title_justify="left",
    )
    table.add_column("精度", style="cyan", no_wrap=True)
    table.add_column("状态", justify="center", no_wrap=True)
    table.add_column("耗时 (ms)", justify="right", no_wrap=True)
    table.add_column("算力 (TFLOPS)", justify="right", no_wrap=True)
    table.add_column("相对 FP32", justify="right", no_wrap=True)
    table.add_column("并行度", justify="right", no_wrap=True)
    table.add_column("说明", overflow="fold")

    for result in results:
        if (
            result.measured
            and result.tflops is not None
            and result.latency_ms is not None
        ):
            relative = result.tflops / baseline if baseline else None
            parallelism = (
                f"{result.parallelism:.1f}x"
                if result.parallelism is not None
                else "-"
            )
            table.add_row(
                result.label,
                Text("已测", style="green"),
                f"{result.latency_ms:.3f}",
                _format_tflops(result.tflops),
                f"{relative:.2f}x" if relative is not None else "-",
                parallelism,
                "",
            )
        else:
            table.add_row(
                result.label,
                Text("跳过", style="yellow"),
                "-",
                "-",
                "-",
                "-",
                Text(result.note, style="dim"),
            )
    CONSOLE.print(table)

    measured = [r for r in results if r.measured and r.tflops is not None]
    if measured:
        fastest = max(measured, key=lambda r: r.tflops or 0.0)
        fastest_tflops = fastest.tflops or 0.0
        extra = ""
        if baseline and fastest.key != "fp32":
            extra = f"，约为 FP32 的 {fastest_tflops / baseline:.2f}x"
        CONSOLE.print(
            Text(
                f"最快: {fastest.label}  "
                f"{_format_tflops(fastest_tflops)} TFLOPS{extra}"
            )
        )
    CONSOLE.print(
        Text(
            "说明: 精度支持通过实际计算探测；TF32 检测高精度 FP32 模式"
            "是否生效；FP8 自动探测可用的 float8 类型与 GEMM 路径；"
            "TPU/XLA 每次迭代同步计时；MUSA 使用 torch_musa 后端；"
            "CPU 使用 F.linear 多线程 GEMM；TFLOPS = 2·N³ / 单次耗时；"
            "并行度 = CPU 时间 / 墙钟时间。",
            style="dim",
        )
    )


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    if device.type == "cpu":
        configure_cpu_threads(args.threads)
    elif args.threads > 0:
        print("警告: --threads 仅对 CPU 设备生效，已忽略", file=sys.stderr)
    size = args.size or DEFAULT_SIZE
    torch.manual_seed(0)

    _print_environment(device, size, args.warmup, args.iters)
    results = [
        benchmark_precision(name, device, size, args.warmup, args.iters)
        for name in args.precision_names
    ]
    _print_results(results)


if __name__ == "__main__":
    main()
