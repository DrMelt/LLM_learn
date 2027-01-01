import math
import re
import time
from collections.abc import Iterable
from pathlib import Path
from typing import cast

import torch
from rich import box
from rich.cells import cell_len
from rich.console import Console, Group
from rich.table import Table
from rich.text import Text
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, LRScheduler
from torch.utils.tensorboard import SummaryWriter
from torchinfo import summary

from .data import load_data_tensors
from .device import DEVICE
from .model_base import LLM_ModelBase

MODEL_FILE_PATTERN: re.Pattern[str] = re.compile(r"^model_(\d+)\.pth$")
CONSOLE: Console = Console(highlight=False, soft_wrap=True)
# 与 compute_losses 返回的指标键一一对应：父项加粗，子项缩进展示
LOSS_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "token_loss",
        ("content_ce", "eos_ce", "content_loss", "eos_loss"),
    ),
    (
        "length_loss",
        (
            "reward",
            "valid_len",
            "expected_len",
            "expected_len_std",
            "expected_len_ratio",
            "len_corr",
            "stop_prob",
            "stop_prob_std",
            "stop_argmax",
            "stop_entropy",
            "stop_logit_positional_var",
            "stop_logit_sample_var",
            "stop_logit_sample_var_ratio",
            "stop_logit_peak_std",
            "stop_position_bias_norm",
        ),
    ),
    (
        "stop_loss",
        (
            "stop_bce",
            "stop_ce",
            "stop_len_cost",
            "stop_margin_minus",
            "stop_margin_plus",
            "stop_want_long_frac",
            "stop_want_short_frac",
        ),
    ),
    (
        "reg_loss",
        (
            "reg_var_loss",
            "reg_cov_loss",
            "reg_mean_loss",
            "reg_norm_loss",
            "reg_pos_var_loss",
            "var",
            "cov",
            "mean_sq",
            "norm",
            "pos_var",
            "pos_std",
            "pos_std_min",
            "pos_norm_min",
        ),
    ),
    (
        "prior_loss",
        (
            "prior_kl",
            "prior_kl_loss",
            "prior_mse",
            "pos_kl",
            "latent_std",
            "latent_logvar",
            "pos_logvar",
            "pos_logvar_min",
        ),
    ),
)
# 仅展示训练步单值的状态量，评估列永远重复同一常量，单独放入脚注
STEP_ONLY_METRICS: frozenset[str] = frozenset(
    {"price", "mask_strength", "total_loss", "stop_loss_weight"}
)
GRAD_TERM_ORDER: tuple[str, ...] = ("token", "length", "reg", "prior", "stop")
GRAD_GROUP_ORDER: tuple[str, ...] = (
    "human",
    "encoder",
    "latent_decoder",
    "decoder",
    "latent",
    "stop",
    "prior",
)
METRIC_WIDTH: int = 9
SIGNED_WIDTH: int = 9
METRIC_DIGITS: int = 2
# 状态块之间与脚注前使用的视觉分隔
BLANK_LINE: Text = Text("")
LABEL_STYLE: str = "bold cyan"
# 排版换行时避免出现在行首的全角/半角标点
_NO_LINE_START: frozenset[str] = frozenset(
    "，。；：、！？）》】」』”’…—,.!?;:%)]}"
)
SUB_LABEL_STYLE: str = "cyan"
NOTE_STYLE: str = "dim"
CAUTION_STYLE: str = "yellow"


def _metric_value(value: float | torch.Tensor | None, default: float = 0.0) -> float:
    """把指标值统一转换成 Python float，缺失值返回 ``default``。"""
    if value is None:
        return default
    if isinstance(value, torch.Tensor):
        return float(value.detach().item())
    return float(value)


def _format_metric(
    value: float | torch.Tensor | None,
    width: int = METRIC_WIDTH,
    digits: int = METRIC_DIGITS,
) -> Text:
    """把指标值格式化为等宽科学计数法，缺失值显示为 ``--``，非有限值标红。"""
    if value is None:
        return Text(f"{'--':>{width}}", style="bright_black")
    number = _metric_value(value)
    if not math.isfinite(number):
        return Text(f"{number!s:>{width}}", style="bold red")
    return Text(f"{number:{width}.{digits}e}")


def _format_signed(
    value: float | torch.Tensor | None,
    width: int = SIGNED_WIDTH,
    digits: int = METRIC_DIGITS,
) -> Text:
    """格式化带符号指标（余弦/投影占比），使用中性配色避免好坏暗示。"""
    if value is None:
        return Text(f"{'--':>{width}}", style="bright_black")
    number = _metric_value(value)
    if not math.isfinite(number):
        return Text(f"{number!s:>{width}}", style="bold red")
    style = "bright_black" if abs(number) < 1e-4 else ""
    return Text(f"{number:+{width}.{digits}e}", style=style)


def _styled(text: Text, style: str) -> Text:
    """返回应用额外样式后的副本，供整行加粗等场景使用。"""
    if not style:
        return text
    result = text.copy()
    result.stylize(style)
    return result


def _new_status_table(
    title: Text | None = None,
    padding: tuple[int, int] = (0, 1),
) -> Table:
    """创建训练状态表：无外框，使用水平分隔线并左对齐标题。"""
    return Table(
        box=box.HORIZONTALS,
        show_edge=False,
        pad_edge=False,
        collapse_padding=True,
        padding=padding,
        header_style="bold cyan",
        title=title,
        title_justify="left",
        caption_justify="left",
    )


GRAD_SUMMARY_METRICS: frozenset[str] = frozenset(
    {
        "grad_norm_total",
        "grad_norm_pre_clip",
        "grad_norm_post_clip",
        "grad_clip_max_norm",
        "grad_clipped",
        "grad_scale",
        "grad_skipped",
        "grad_stop_token_norm",
        "grad_stop_length_norm",
        "grad_stop_sufficiency_norm",
        "grad_stop_length_ratio",
        "grad_stop_sufficiency_ratio",
        "grad_stop_len_suff_ratio",
    }
)


def _grad_term_stems(metric_names: Iterable[str]) -> list[str]:
    """按固定顺序返回待展示的梯度分项词干，未知词干按字母序追加。"""
    stems: set[str] = set()
    for name in metric_names:
        if not name.startswith("grad_") or name in GRAD_SUMMARY_METRICS:
            continue
        for suffix in ("_norm", "_cos", "_share"):
            if name.endswith(suffix):
                stem = name[len("grad_") : -len(suffix)]
                if not stem.startswith("group_") and not stem.startswith("norm_"):
                    stems.add(stem)
                break
    ordered = [stem for stem in GRAD_TERM_ORDER if stem in stems]
    ordered.extend(sorted(stems - set(GRAD_TERM_ORDER)))
    return ordered


def _grad_group_names(metric_names: Iterable[str]) -> list[str]:
    """按固定顺序返回存在的模块组名，未知模块组按字母序追加。"""
    names = {
        name[len("grad_group_") : -len("_norm")]
        for name in metric_names
        if name.startswith("grad_group_") and name.endswith("_norm")
    }
    ordered = [group for group in GRAD_GROUP_ORDER if group in names]
    ordered.extend(sorted(names - set(GRAD_GROUP_ORDER)))
    return ordered


def _natural_width(table: Table) -> int:
    """表格不做换行时所需的渲染宽度。"""
    measured = table.__rich_measure__(CONSOLE, CONSOLE.options)
    return max(int(measured.maximum), 1)


def wrap_text(text: Text, width: int) -> list[Text]:
    """按显示宽度折行（中文按双宽计算），空文本返回单行空文本。

    优先在空格处换行，避免折断 ``key=value`` 之类的标识符；单个超长 token
    （如路径）才按字符折行。中文按字符折行，不做英文单词回退。
    """
    width = max(width, 1)
    plain = text.plain
    if not plain:
        return [Text("", style=text.style)]
    offsets: list[int] = []
    line_start = 0
    line_cells = 0

    def newline_at(cut: int) -> None:
        nonlocal line_start, line_cells
        offsets.append(cut)
        line_start = cut
        line_cells = 0

    def add_ascii_token(token_start: int, token_end: int) -> None:
        nonlocal line_cells
        token_cells = cell_len(plain[token_start:token_end])
        if line_cells > 0 and line_cells + token_cells > width:
            newline_at(token_start)
        if token_cells <= width:
            line_cells += token_cells
            return
        cursor = token_start
        while cursor < token_end:
            cut = cursor
            cells = 0
            last_break = -1
            while cut < token_end:
                w = cell_len(plain[cut])
                if cells + w > width and cut > cursor:
                    break
                cells += w
                if plain[cut] in "/,":
                    last_break = cut + 1
                cut += 1
            if cut < token_end and last_break > cursor:
                cut = last_break
            if cut == cursor:
                cut = cursor + 1
            line_cells = cell_len(plain[cursor:cut])
            if cut < token_end:
                newline_at(cut)
            cursor = cut

    index = 0
    length = len(plain)
    while index < length:
        char = plain[index]
        if char == "\n":
            newline_at(index)
            index += 1
            continue
        if char == " ":
            if line_cells > 0:
                line_cells += 1
                if line_cells > width:
                    newline_at(index)
            index += 1
            continue
        if ord(char) < 128:
            token_start = index
            while (
                index < length
                and plain[index] not in " \n"
                and ord(plain[index]) < 128
            ):
                index += 1
            add_ascii_token(token_start, index)
            continue
        # CJK 等非 ASCII 字符按单字符可断；避免行首出现标点
        char_width = cell_len(char)
        if line_cells > 0 and line_cells + char_width > width:
            cut = index
            if char in _NO_LINE_START and cut - 1 > line_start:
                cut -= 1
            newline_at(cut)
            line_cells = cell_len(plain[cut : index + 1])
        else:
            line_cells += char_width
        index += 1
    lines = list(text.divide(offsets)) if offsets else [text.copy()]
    cleaned: list[Text] = []
    for line in lines:
        line.rstrip()
        if line.plain or not cleaned:
            cleaned.append(line)
    return cleaned or [Text("")]


def _grad_limit(train_metrics: dict[str, float | torch.Tensor]) -> float | None:
    """从梯度指标中恢复裁剪阈值；缺少字段时返回 None。"""
    clip_limit = train_metrics.get("grad_clip_max_norm")
    if clip_limit is None:
        return None
    return _metric_value(clip_limit)


def pack_items(
    prefix: str,
    items: list[Text],
    width: int,
    indent: int,
    prefix_style: str = LABEL_STYLE,
) -> list[Text]:
    """在 ``width`` 内排布带前缀的指标项；按项换行，不拆断数值。"""
    if not items:
        return [Text(prefix, style=prefix_style)]
    lines: list[Text] = []
    line = Text(prefix, style=prefix_style)
    for index, item in enumerate(items):
        separator = 2 if index > 0 else 0
        if index > 0 and line.cell_len + separator + item.cell_len > width:
            lines.append(line)
            line = Text(" " * indent)
            separator = 0
        if separator:
            line.append(" " * separator)
        line.append_text(item)
    lines.append(line)
    return lines


def _grad_norm_summary(
    grad_metrics: dict[str, float | torch.Tensor],
    width: int,
) -> list[Text]:
    """生成裁剪前后梯度范数与是否触发裁剪的摘要行，按宽度换行。"""
    pre = grad_metrics.get("grad_norm_pre_clip")
    if pre is None:
        pre = grad_metrics.get("grad_norm_total")
    post = grad_metrics.get("grad_norm_post_clip")
    limit = _grad_limit(grad_metrics)
    clipped = grad_metrics.get("grad_clipped")
    items: list[Text] = []
    if pre is not None:
        items.append(
            Text.assemble(
                ("裁剪前 ", SUB_LABEL_STYLE),
                _format_metric(pre),
            )
        )
    if post is not None:
        items.append(
            Text.assemble(
                ("裁剪后 ", SUB_LABEL_STYLE),
                _format_metric(post),
            )
        )
    if limit is not None:
        items.append(Text(f"max_norm={limit:.2f}", style=NOTE_STYLE))
    if clipped is not None:
        did_clip = _metric_value(clipped) >= 0.5
        items.append(
            Text(
                "已裁剪" if did_clip else "未裁剪",
                style=CAUTION_STYLE if did_clip else NOTE_STYLE,
            )
        )
    scale = grad_metrics.get("grad_scale")
    if scale is not None:
        items.append(
            Text.assemble(
                ("FP16 缩放 ", SUB_LABEL_STYLE),
                _format_metric(scale, width=6),
            )
        )
    skipped = grad_metrics.get("grad_skipped")
    if skipped is not None and _metric_value(skipped) >= 0.5:
        items.append(Text("已跳过更新", style="bold red"))
    return pack_items("总梯度范数  ", items, width, 12)


def _grad_stop_summary(
    grad_metrics: dict[str, float | torch.Tensor],
    width: int,
) -> list[Text]:
    """生成停止头参数组的梯度摘要。

    该组只包含名称以 ``stop_`` 开头的参数，与“总梯度范数”的全模型口径
    不同，因此单独成块，避免把局部比值误读成全模型比例。
    """
    token_norm = grad_metrics.get("grad_stop_token_norm")
    length_norm = grad_metrics.get("grad_stop_length_norm")
    suff_norm = grad_metrics.get("grad_stop_sufficiency_norm")
    length_ratio = grad_metrics.get("grad_stop_length_ratio")
    suff_ratio = grad_metrics.get("grad_stop_sufficiency_ratio")
    combined_ratio = grad_metrics.get("grad_stop_len_suff_ratio")
    if all(
        value is None
        for value in (
            token_norm,
            length_norm,
            suff_norm,
            length_ratio,
            suff_ratio,
            combined_ratio,
        )
    ):
        return []
    items: list[Text] = []
    if token_norm is not None:
        items.append(
            Text.assemble(
                ("token ", SUB_LABEL_STYLE),
                _format_metric(token_norm),
            )
        )
    if length_norm is not None:
        items.append(
            Text.assemble(
                ("length ", SUB_LABEL_STYLE),
                _format_metric(length_norm),
            )
        )
    if suff_norm is not None:
        items.append(
            Text.assemble(
                ("suff ", SUB_LABEL_STYLE),
                _format_metric(suff_norm),
            )
        )
    if length_ratio is not None:
        items.append(
            Text.assemble(
                ("len/token ", SUB_LABEL_STYLE),
                _format_metric(length_ratio),
            )
        )
    if suff_ratio is not None:
        items.append(
            Text.assemble(
                ("suff/token ", SUB_LABEL_STYLE),
                _format_metric(suff_ratio),
            )
        )
    if combined_ratio is not None:
        items.append(
            Text.assemble(
                ("(len+suff)/token ", SUB_LABEL_STYLE),
                _format_metric(combined_ratio),
            )
        )
    return pack_items("停止头梯度  ", items, width, 12)


def _status_grad_group_tables(
    grad_metrics: dict[str, float | torch.Tensor],
    width: int,
) -> list[Table]:
    """构建分模块梯度范数表：模块为列标题，``norm`` 作为行标题。

    终端过窄时按列拆分为多张表，避免截断数值。
    """
    groups = _grad_group_names(grad_metrics)
    if not groups:
        return []
    entries = [
        (label, _format_metric(grad_metrics.get(f"grad_group_{label}_norm")))
        for label in groups
    ]

    def build_table(
        items: list[tuple[str, Text]],
        title: str | None,
        padding: tuple[int, int],
    ) -> Table:
        table = _new_status_table(
            Text(title, style=SUB_LABEL_STYLE) if title else None,
            padding=padding,
        )
        table.add_column("", no_wrap=True)
        for label, _ in items:
            table.add_column(label, justify="right", no_wrap=True)
        table.add_row(
            Text("norm", style="cyan"),
            *(value for _, value in items),
        )
        return table

    padding: tuple[int, int] = (0, 1)
    if _natural_width(build_table(entries, None, padding)) > width:
        padding = (0, 0)

    chunks: list[list[tuple[str, Text]]] = []
    current: list[tuple[str, Text]] = []
    for entry in entries:
        candidate = [*current, entry]
        if current and _natural_width(build_table(candidate, None, padding)) > width:
            chunks.append(current)
            current = [entry]
        else:
            current = candidate
    if current:
        chunks.append(current)
    return [
        build_table(chunk, "分模块范数" if index == 0 else None, padding)
        for index, chunk in enumerate(chunks)
    ]


def _status_grad_table(
    grad_metrics: dict[str, float | torch.Tensor],
    *,
    compact: bool = False,
) -> Table | None:
    """构建梯度诊断表：逐分项给出范数、余弦与投影占比。

    ``compact=True`` 时缩短表头与内边距，确保 40 列终端不截断指数。
    """
    stems = _grad_term_stems(grad_metrics)
    if not stems:
        return None
    table = _new_status_table(padding=(0, 0) if compact else (0, 1))
    table.add_column("term", style="cyan", no_wrap=True)
    if compact:
        table.add_column("norm", justify="right", no_wrap=True)
        table.add_column("cos", justify="right", no_wrap=True)
        table.add_column("share", justify="right", no_wrap=True)
    else:
        table.add_column("norm", justify="right", no_wrap=True)
        table.add_column("cos", justify="right", no_wrap=True)
        table.add_column("proj_share", justify="right", no_wrap=True)
    for stem in stems:
        table.add_row(
            Text(stem),
            _format_metric(grad_metrics.get(f"grad_{stem}_norm")),
            _format_signed(grad_metrics.get(f"grad_{stem}_cos")),
            _format_signed(grad_metrics.get(f"grad_{stem}_share")),
        )
    return table


def _status_grad_block(
    grad_metrics: dict[str, float | torch.Tensor],
    grad_step: int | None,
    width: int,
    *,
    current_step: int | None = None,
) -> list[Table | Text]:
    """构建完整梯度诊断区：标题、范数摘要、逐分项表与分模块表。"""
    if not grad_metrics:
        return []
    heading = Text.assemble(("梯度诊断", "bold"))
    if grad_step is not None:
        heading.append(f"  step {grad_step}", style=SUB_LABEL_STYLE)
        if current_step is not None and current_step != grad_step:
            heading.append(
                f"  最近一次采集（当前 step {current_step} 未到采集间隔）",
                style=NOTE_STYLE,
            )
    grad_table = _status_grad_table(grad_metrics)
    if grad_table is not None and _natural_width(grad_table) > width:
        grad_table = _status_grad_table(grad_metrics, compact=True)
    parts: list[Table | Text] = []
    parts.extend(wrap_text(heading, width))
    parts.extend(_grad_norm_summary(grad_metrics, width))
    parts.extend(_grad_stop_summary(grad_metrics, width))
    if grad_table is not None:
        grad_table.width = _natural_width(grad_table)
        parts.append(grad_table)
    for group_table in _status_grad_group_tables(grad_metrics, width):
        group_table.width = _natural_width(group_table)
        parts.append(group_table)
    return parts


def _status_loss_sections(
    available: set[str],
) -> list[list[tuple[str, str, bool]]]:
    """按固定分组顺序列出可用的损失指标，附带未见过的诊断指标。"""
    known = {head for head, _ in LOSS_SECTIONS}
    known.update(name for _, children in LOSS_SECTIONS for name in children)
    sections: list[list[tuple[str, str, bool]]] = []
    for head, children in LOSS_SECTIONS:
        entries: list[tuple[str, str, bool]] = []
        if head in available:
            entries.append((head, head, True))
        entries.extend(
            (f"  {name}", name, False)
            for name in children
            if name in available and name not in STEP_ONLY_METRICS
        )
        if entries:
            sections.append(entries)
    extras = sorted(
        name
        for name in available
        if name not in known
        and name not in STEP_ONLY_METRICS
        and not name.startswith("grad_")
    )
    if extras:
        sections.append([(name, name, False) for name in extras])
    return sections


def latest_model_path(model_dir: Path) -> Path:
    """返回 ``model_dir`` 中 iter 最大的 ``model_{iter}.pth``，用于断点续训。"""
    candidates: list[tuple[int, Path]] = []
    for path in model_dir.glob("model_*.pth"):
        match = MODEL_FILE_PATTERN.match(path.name)
        if match is not None:
            candidates.append((int(match.group(1)), path))

    if not candidates:
        raise FileNotFoundError(
            f"{model_dir} 中没有 model_{{iter}}.pth 形式的 checkpoint"
        )
    return max(candidates, key=lambda item: item[0])[1]


class WarmupCosineAnnealingWarmRestarts(CosineAnnealingWarmRestarts):
    """余弦退火重启调度器：每次 warm restart 后先线性预热再做余弦退火。

    首次周期由外层预热（如 ``SequentialLR`` 中的 ``LinearLR``）负责，不叠加
    重启预热；只有发生重启的周期才在开头加入 ``restart_warmup_iters`` 步线性
    预热，并把余弦退火压缩到该周期剩余的步数上，使每次重启都从 ``eta_min``
    平滑升起，避免学习率一步跳回峰值造成的震荡。
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        T_0: int,
        T_mult: int = 1,
        eta_min: float = 0.0,
        restart_warmup_iters: int = 0,
        last_epoch: int = -1,
    ) -> None:
        if restart_warmup_iters < 0:
            raise ValueError("restart_warmup_iters 不能为负")
        if restart_warmup_iters >= T_0:
            raise ValueError("restart_warmup_iters 必须小于 T_0")
        self.restart_warmup_iters = restart_warmup_iters
        super().__init__(
            optimizer,
            T_0=T_0,
            T_mult=T_mult,
            eta_min=eta_min,
            last_epoch=last_epoch,
        )

    def get_lr(self) -> list[float | torch.Tensor]:
        # last_epoch < T_0 时仍处于首个周期，由外层预热负责，保持原始余弦
        if self.restart_warmup_iters <= 0 or self.last_epoch < self.T_0:
            return super().get_lr()
        warmup_iters = self.restart_warmup_iters
        if self.T_cur < warmup_iters:
            # 从 eta_min 起步，经 warmup_iters 步线性升到峰值
            factor = self.T_cur / warmup_iters
        else:
            remaining = max(self.T_i - warmup_iters - 1, 1)
            cosine_pos = min(self.T_cur - warmup_iters, remaining) / remaining
            factor = 0.5 * (1.0 + math.cos(math.pi * cosine_pos))
        return [
            self.eta_min + (base_lr - self.eta_min) * factor
            for base_lr in self.base_lrs
        ]


class WarmupStableDecayLR(LRScheduler):
    """WSD 学习率调度器：线性预热 → 稳定段 → 末段衰减。

    第 0 步学习率从 ``base_lr * start_factor`` 起步，在 ``warmup_iters`` 步内
    线性升到峰值；随后在 ``stable_iters`` 之前保持峰值；最后在剩余步数内按
    ``decay_shape`` 衰减到 ``eta_min``。``stable_iters`` 缺省时等于总步数，
    即不做衰减。
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        total_iters: int,
        warmup_iters: int,
        stable_iters: int | None = None,
        eta_min: float = 1e-5,
        decay_shape: str = "linear",
        start_factor: float = 1e-3,
        last_epoch: int = -1,
    ) -> None:
        if total_iters < 2:
            raise ValueError("total_iters 必须大于 1")
        if warmup_iters < 0 or warmup_iters >= total_iters:
            raise ValueError("warmup_iters 必须位于 [0, total_iters) 之间")
        resolved_stable_iters = (
            total_iters if stable_iters is None else stable_iters
        )
        if not warmup_iters <= resolved_stable_iters <= total_iters:
            raise ValueError("stable_iters 必须位于 [warmup_iters, total_iters] 之间")
        if eta_min < 0.0:
            raise ValueError("eta_min 不能为负")
        if not 0.0 < start_factor <= 1.0:
            raise ValueError("start_factor 必须位于 (0, 1] 之间")
        if decay_shape not in ("linear", "cosine"):
            raise ValueError("decay_shape 仅支持 linear 或 cosine")

        self.total_iters = total_iters
        self.warmup_iters = warmup_iters
        self.stable_iters = resolved_stable_iters
        self.eta_min = eta_min
        self.decay_shape = decay_shape
        self.start_factor = start_factor
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float | torch.Tensor]:
        step = self.last_epoch
        if step < self.warmup_iters:
            factor = self.start_factor + (
                (1.0 - self.start_factor) * step / max(self.warmup_iters, 1)
            )
            return [base_lr * factor for base_lr in self.base_lrs]
        if step < self.stable_iters:
            return [base_lr for base_lr in self.base_lrs]
        decay_iters = max(self.total_iters - self.stable_iters - 1, 1)
        progress = min((step - self.stable_iters) / decay_iters, 1.0)
        if self.decay_shape == "linear":
            factor = 1.0 - progress
        else:
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [
            self.eta_min + (base_lr - self.eta_min) * factor
            for base_lr in self.base_lrs
        ]

    def fast_forward(self, step: int) -> None:
        """把调度器直接定位到指定全局步数，供断点续训时跳过已训练步数。"""
        if step < 0 or step > self.total_iters:
            raise ValueError("step 必须位于 [0, total_iters] 之间")
        self.last_epoch = step
        values = self.get_lr()
        for group, lr in zip(self.optimizer.param_groups, values, strict=True):
            group["lr"] = lr
        self._last_lr = [group["lr"] for group in self.optimizer.param_groups]


class TrainEnv:
    """训练流程封装：持有模型、优化器、学习率调度器、数据与 TensorBoard 记录器。"""

    def __init__(
        self,
    ):
        self.device: torch.device = DEVICE
        self.model: LLM_ModelBase | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.scheduler: LRScheduler | None = None
        self.precision: str = "fp32"
        self.grad_scaler: torch.amp.GradScaler | None = None
        self.writer: SummaryWriter | None = None
        self.train_data: list[torch.Tensor] | None = None
        self.val_data: list[torch.Tensor] | None = None
        self.best_val: float | None = None
        self.best_step: int | None = None

    def set_model(
        self,
        model: LLM_ModelBase,
    ) -> LLM_ModelBase:
        self.model = model
        assert self.model is not None, "Model is not set"
        self.model.to(self.device).train()
        return self.model

    def load_model(self, model_path: Path) -> LLM_ModelBase:
        """从文件加载模型，并提示实际加载的 checkpoint 路径与步数。"""
        self.model = cast(LLM_ModelBase, torch.load(model_path, weights_only=False))
        assert self.model is not None, "Model loading failed"
        self.model.to(self.device).train()
        self.best_val = getattr(self.model, "best_val", None)
        self.best_step = getattr(self.model, "best_step", None)
        CONSOLE.print(
            Text.assemble(
                ("已加载模型  ", LABEL_STYLE),
                (str(model_path), ""),
                (f"  (step {self.model.iter_n})", NOTE_STYLE),
            ),
            soft_wrap=True,
        )
        return self.model

    def load_latest_model(self, save_dir: Path) -> LLM_ModelBase:
        """加载 ``save_dir`` 中 iter 最大的 checkpoint，用于断点续训。"""
        return self.load_model(model_path=latest_model_path(save_dir))

    def setup_optimizers(
        self,
        learning_rate: float,
        warmup_iters: int,
        cos_T_0: int | None = None,
        cos_T_mult: int | None = None,
        cos_eta_min: float | None = None,
        cos_restart_warmup_iters: int = 0,
        precision: str = "fp32",
        fp16_init_scale: float = 1024.0,
        total_steps: int | None = None,
        stable_steps: int | None = None,
        decay_eta_min: float = 1e-5,
        decay_shape: str = "linear",
    ) -> tuple[torch.optim.Optimizer, LRScheduler]:
        """设置优化器、学习率调度器与混合精度状态。

        WSD 模式（传 ``total_steps`` 时启用）：``WarmupStableDecayLR`` 负责
        预热、稳定与衰减整段调度；``stable_steps`` 缺省为 ``total_steps``。
        不传 ``total_steps`` 时保持原有 warmup + 余弦重启调度。
        """
        assert self.model is not None, "Model is not set"
        if precision not in ("fp32", "bf16", "fp16"):
            raise ValueError(f"不支持的精度: {precision}")
        if precision == "fp16" and fp16_init_scale <= 0:
            raise ValueError("fp16_init_scale 必须大于 0")

        self.precision = precision
        if hasattr(self.model, "precision"):
            setattr(self.model, "precision", precision)
        if precision == "fp16":
            self.grad_scaler = torch.amp.GradScaler(
                self.device.type,
                init_scale=fp16_init_scale,
                enabled=True,
            )
        else:
            self.grad_scaler = None

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)

        if total_steps is not None:
            self.scheduler = WarmupStableDecayLR(
                self.optimizer,
                total_iters=total_steps,
                warmup_iters=warmup_iters,
                stable_iters=stable_steps,
                eta_min=decay_eta_min,
                decay_shape=decay_shape,
            )
            if self.model.iter_n > 0:
                self.scheduler.fast_forward(self.model.iter_n)
            return self.optimizer, self.scheduler

        # 预热学习率调度器
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer,
            start_factor=1e-3,
            end_factor=1.0,
            total_iters=warmup_iters,
        )

        # 余弦退火学习率调度器（每次重启后可选线性预热）
        cos_scheduler = WarmupCosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=1024 * 16 if cos_T_0 is None else cos_T_0,
            T_mult=2 if cos_T_mult is None else cos_T_mult,
            eta_min=1e-7 if cos_eta_min is None else cos_eta_min,
            restart_warmup_iters=cos_restart_warmup_iters,
        )

        # 顺序组合学习率调度器
        self.scheduler = torch.optim.lr_scheduler.SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, cos_scheduler],
            milestones=[warmup_iters],
        )

        return self.optimizer, self.scheduler

    def load_data(
        self, train_data_path: Path, val_data_path: Path
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """加载训练和验证数据（list[torch.Tensor]）"""
        self.train_data = load_data_tensors(train_data_path)
        self.val_data = load_data_tensors(val_data_path)
        return self.train_data, self.val_data

    def setup_tensorboard(self, log_dir: Path) -> SummaryWriter:
        """设置 TensorBoard 日志记录"""
        self.writer = SummaryWriter(log_dir)
        return self.writer

    def train_step(
        self,
        batch_size: int,
        max_data_len: int = 512,
        accum_steps: int = 1,
    ) -> None:
        """执行单步训练（``accum_steps`` > 1 时为梯度累积，有效 batch 为两者乘积）"""
        assert self.model is not None, "Model is not set"
        assert self.train_data is not None, "Train data is not set"
        assert self.optimizer is not None, "Optimizer is not set"
        assert self.scheduler is not None, "Scheduler is not set"

        if self.grad_scaler is not None:
            self.model.train_step(
                data=self.train_data,
                max_data_len=max_data_len,
                batch_size=batch_size,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                accum_steps=accum_steps,
                grad_scaler=self.grad_scaler,
            )
        else:
            # 保持对尚未接受 grad_scaler 的旧模型的兼容
            self.model.train_step(
                data=self.train_data,
                max_data_len=max_data_len,
                batch_size=batch_size,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                accum_steps=accum_steps,
            )

    def evaluate_model(
        self,
        batch_size: int,
        eval_iters: int,
        block_size_range: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        """评估模型在训练集和验证集上的损失"""
        assert (
            self.model is not None
            and self.train_data is not None
            and self.val_data is not None
        ), "请先初始化模型和数据"

        losses = self.model.estimate_loss(
            block_size_range=block_size_range,
            batch_size=batch_size,
            eval_iters=eval_iters,
            train_data=self.train_data,
            val_data=self.val_data,
        )
        return losses

    def save_model(self, save_dir: Path = Path("model")) -> None:
        """保存模型文件"""
        assert self.model is not None, "没有可保存的模型"

        save_dir.mkdir(parents=True, exist_ok=True)
        model_path = save_dir / f"model_{self.model.iter_n}.pth"
        torch.save(self.model, model_path)
        CONSOLE.print(
            Group(
                Text(""),
                Text.assemble(
                    ("模型已保存  ", LABEL_STYLE),
                    (str(model_path), ""),
                    (f"  (step {self.model.iter_n})", NOTE_STYLE),
                ),
            ),
            soft_wrap=True,
        )

    def save_best_model(self, save_dir: Path = Path("model")) -> None:
        """保存当前验证集最优的模型（文件名不参与 latest checkpoint 匹配）。"""
        assert self.model is not None, "没有可保存的模型"
        save_dir.mkdir(parents=True, exist_ok=True)
        model_path = save_dir / "model_best.pth"
        torch.save(self.model, model_path)
        CONSOLE.print(
            Group(
                Text(""),
                Text.assemble(
                    ("最优模型已保存  ", LABEL_STYLE),
                    (str(model_path), ""),
                    (f"  (step {self.model.iter_n})", NOTE_STYLE),
                ),
            ),
            soft_wrap=True,
        )

    def _update_best_model(
        self,
        losses: dict[str, torch.Tensor],
        save_dir: Path,
        save: bool,
    ) -> None:
        """根据验证集 loss 追踪最优 checkpoint；刷新最优时立即落盘。"""
        assert self.model is not None
        if "val" not in losses:
            return
        val_loss = float(losses["val"])
        if self.best_val is not None and val_loss >= self.best_val:
            return
        self.best_val = val_loss
        self.best_step = self.model.iter_n
        setattr(self.model, "best_val", val_loss)
        setattr(self.model, "best_step", self.best_step)
        if save:
            self.save_best_model(save_dir=save_dir)

    def log_metrics(
        self,
        losses: dict[str, torch.Tensor],
        train_metrics: dict[str, float | torch.Tensor] | None = None,
    ) -> None:
        """记录训练与评估指标到 TensorBoard"""
        assert self.writer is not None, "请先调用 setup_tensorboard"
        assert self.model is not None, "请先初始化模型"
        assert self.scheduler is not None, "请先初始化学习率调度器"

        step = self.model.iter_n
        self.writer.add_scalar("Learning Rate", self.scheduler.get_last_lr()[0], step)
        self.writer.add_scalar("Loss/train", losses["train"], step)
        self.writer.add_scalar("Loss/val", losses["val"], step)
        if self.best_val is not None:
            self.writer.add_scalar("Best/val", self.best_val, step)

        if train_metrics is None:
            train_metrics = getattr(self.model, "last_train_metrics", None)
        if train_metrics:
            for name, value in train_metrics.items():
                if isinstance(value, torch.Tensor):
                    value = value.item()
                self.writer.add_scalar(f"Train/{name}", value, step)

        grad_metrics = getattr(self.model, "last_grad_metrics", None)
        grad_step = getattr(self.model, "last_grad_step", None)
        if grad_metrics and grad_step == step:
            for name, value in grad_metrics.items():
                if isinstance(value, torch.Tensor):
                    value = value.item()
                self.writer.add_scalar(f"Grad/{name}", value, step)

        for name, value in losses.items():
            # Eval/*/total_loss 与 Loss/{split} 重复，跳过以免出现两条相同曲线
            if "/" not in name or name.endswith("/total_loss"):
                continue
            if isinstance(value, torch.Tensor):
                value = value.item()
            self.writer.add_scalar(f"Eval/{name}", value, step)

    def print_training_status(self, losses: dict[str, torch.Tensor]) -> None:
        """打印训练状态：项目与 TensorBoard 记录保持一致。

        标题行的 ``step``/``lr`` 对应 ``Learning Rate``；``Train-step`` 列为上一
        训练步的随机采样指标（可能处于预热），对应 ``Train/*``；``total_loss``
        行的评估值对应 ``Loss/train``、``Loss/val``；``Eval/train``/``Eval/val``
        列对应 ``Eval/*``，使用评估模式与目标超参数。
        """
        assert self.model is not None, "请先初始化模型"
        assert self.scheduler is not None, "请先初始化学习率调度器"

        width = CONSOLE.width
        compact = width < 48

        lr = self.scheduler.get_last_lr()[0]
        lr_text = (
            f"{float(lr):{METRIC_WIDTH}.{METRIC_DIGITS}e}"
            if lr is not None
            else f"{'N/A':>{METRIC_WIDTH}}"
        )
        current_step = self.model.iter_n
        title = Text.assemble(
            ("step ", LABEL_STYLE),
            (f"{current_step:>7}", "bold"),
            "  ",
            ("lr ", LABEL_STYLE),
            lr_text,
        )

        train_metrics = getattr(self.model, "last_train_metrics", None) or {}
        grad_metrics = getattr(self.model, "last_grad_metrics", None) or {}
        grad_step = getattr(self.model, "last_grad_step", None)
        if not grad_metrics and "grad_norm_total" in train_metrics:
            # 兼容仍把梯度指标混在 last_train_metrics 中的模型
            grad_metrics = train_metrics
            grad_step = current_step

        eval_keys = {
            name.split("/", 1)[1]
            for name in losses
            if name.startswith(("train/", "val/"))
        }
        # 与 TensorBoard 一致：total_loss 由 Loss/{split} 单独记录，不在分项列中重复
        eval_keys.discard("total_loss")
        eval_keys -= STEP_ONLY_METRICS
        has_train = bool(train_metrics)
        has_eval = bool(eval_keys)

        # 有 last_train_metrics 的模型（如 llm_translator）始终保留 Train-step 列，
        # step 0 显示 --，避免列位置跳动；其它模型仅在需要时加列
        has_train_attr = hasattr(self.model, "last_train_metrics")
        show_train = has_train_attr or has_train or bool(grad_metrics)
        show_eval = has_eval or not has_train_attr
        train_metrics = {
            name: value
            for name, value in train_metrics.items()
            if not name.startswith("grad_")
        }

        def build_table(
            *,
            with_train: bool,
            with_eval: bool,
            table_title: Text | None,
        ) -> Table:
            table = _new_status_table(
                table_title, padding=(0, 0) if compact else (0, 1)
            )
            table.add_column("metric", style="cyan", no_wrap=True)
            if with_train:
                table.add_column("Train-step", justify="right", no_wrap=True)
            if with_eval:
                table.add_column("Eval/train", justify="right", no_wrap=True)
                table.add_column("Eval/val", justify="right", no_wrap=True)

            def add_row(
                label: str,
                name: str,
                *,
                style: str = "",
                end_section: bool = False,
                eval_values: tuple[
                    float | torch.Tensor | None, float | torch.Tensor | None
                ]
                | None = None,
            ) -> None:
                cells: list[Text] = [Text(label, style=style)]
                if with_train:
                    cells.append(
                        _styled(_format_metric(train_metrics.get(name)), style)
                    )
                if with_eval:
                    train_value, val_value = (
                        eval_values
                        if eval_values is not None
                        else (losses.get(f"train/{name}"), losses.get(f"val/{name}"))
                    )
                    cells.append(_styled(_format_metric(train_value), style))
                    cells.append(_styled(_format_metric(val_value), style))
                table.add_row(*cells, end_section=end_section)

            add_row(
                "total_loss",
                "total_loss",
                style="bold",
                end_section=True,
                eval_values=(losses.get("train"), losses.get("val")),
            )
            available = set(train_metrics) | eval_keys
            sections = _status_loss_sections(available)
            for index, entries in enumerate(sections):
                last_section = index == len(sections) - 1
                for offset, (label, name, is_head) in enumerate(entries):
                    add_row(
                        label,
                        name,
                        style="bold" if is_head else "",
                        end_section=not last_section and offset == len(entries) - 1,
                    )
            return table

        parts: list[Table | Text] = [BLANK_LINE]
        if compact and show_train and not has_train and has_eval:
            # step 0 尚无训练指标：只输出评估表，避免整列 -- 占空间
            show_train = False
        if compact and show_train and show_eval:
            # 40 列无法并排放下指标名 + 3 列数值：拆成训练步表与评估表
            train_table = build_table(
                with_train=True, with_eval=False, table_title=title
            )
            eval_table = build_table(
                with_train=False,
                with_eval=True,
                table_title=Text("Eval 评估（train / val 多次采样均值）", style=SUB_LABEL_STYLE),
            )
            table_width = max(_natural_width(train_table), _natural_width(eval_table))
            train_table.width = table_width
            eval_table.width = table_width
            parts.extend([train_table, eval_table])
        else:
            table = build_table(
                with_train=show_train, with_eval=show_eval, table_title=title
            )
            natural = _natural_width(table)
            if natural > width:
                table.width = natural
            parts.append(table)

        if grad_metrics:
            parts.append(Text(""))
            parts.extend(
                _status_grad_block(
                    grad_metrics,
                    grad_step,
                    max(width, 40),
                    current_step=current_step,
                )
            )

        notes = self._status_notes(
            current_step=current_step,
            width=width,
            show_train=show_train,
        )
        if notes:
            parts.append(Text(""))
            parts.extend(notes)
        CONSOLE.print(Group(*parts), soft_wrap=True)

    def _status_notes(
        self,
        *,
        current_step: int,
        width: int,
        show_train: bool = True,
    ) -> list[Text]:
        """生成状态块脚注：解释列口径与当前预热超参数。"""
        lines: list[str] = []
        if show_train and current_step == 0:
            lines.append("step 0 尚无训练步指标，Train-step 列显示 --。")
        price = getattr(self.model, "length_price", None)
        price_warmup = getattr(self.model, "length_price_warmup_iters", 0)
        strength = getattr(self.model, "prob_mask_strength", None)
        strength_warmup = getattr(self.model, "prob_mask_strength_warmup_iters", 0)
        in_price_warmup = (
            price is not None
            and price_warmup > 0
            and current_step < price_warmup
        )
        in_mask_warmup = (
            strength is not None
            and strength_warmup > 0
            and current_step < strength_warmup
        )
        if in_price_warmup or in_mask_warmup:
            parts: list[str] = []
            if in_price_warmup and price is not None:
                effective = price * min(1.0, current_step / price_warmup)
                parts.append(
                    f"length_price={effective:.3g}/{price:.3g} ({current_step}/{price_warmup})"
                )
            if in_mask_warmup and strength is not None:
                effective = strength * min(1.0, current_step / strength_warmup)
                parts.append(
                    f"prob_mask_strength={effective:.3g}/{strength:.3g} ({current_step}/{strength_warmup})"
                )
            lines.append("预热中：" + "；".join(parts))
        out: list[Text] = []
        for line in lines:
            out.extend(wrap_text(Text(line, style=NOTE_STYLE), width))
        return out

    def model_summary(self, input_size: tuple[int, ...], depth: int = 3) -> None:
        """打印模型结构摘要：各顶层子模块参数量与总参数/显存估算。

        使用 torchinfo 统计前向涉及的模块，并补列前向未执行但注册在模型中的
        顶层模块（如 llm_translator 的 prior），各模块参数量按去重后统计。
        """
        assert self.model is not None, "请先初始化模型"

        stats = summary(
            self.model,
            input_size=input_size,
            dtypes=[torch.long],
            row_settings=["var_names"],
            depth=depth,
            verbose=0,
        )
        width = CONSOLE.width
        compact = width < 58
        table = _new_status_table(Text("模型结构", style="bold"), padding=(0, 0))
        table.add_column("module", style="cyan", no_wrap=True)
        if not compact:
            table.add_column("type", no_wrap=True)
            table.add_column("output", justify="right", no_wrap=True)
        table.add_column("params", justify="right", no_wrap=True)

        info_by_name: dict[str, tuple[str, str]] = {}
        executed: set[str] = set()
        for row in stats.summary_list:
            if row.depth > 1:
                continue
            name = str(row.var_name)
            if name in info_by_name:
                continue
            output = (
                "x".join(str(dim) for dim in row.output_size)
                if row.output_size
                else "-"
            )
            info_by_name[name] = (row.class_name or "-", output)
            if row.executed:
                executed.add(name)

        # 共享参数（如 tied embedding）只计入首次出现的模块
        counted: set[int] = set()
        module_rows: list[tuple[str, str, str, int, bool]] = []
        for name, child in self.model.named_children():
            unique = [
                param for param in child.parameters() if id(param) not in counted
            ]
            if not unique:
                continue
            counted.update(id(param) for param in unique)
            type_name, output = info_by_name.get(
                name, (type(child).__name__, "-")
            )
            module_rows.append(
                (
                    name,
                    type_name,
                    output,
                    sum(param.numel() for param in unique),
                    name in executed or name in info_by_name,
                )
            )
        table.add_row(
            Text(type(self.model).__name__, style="bold"),
            *(
                []
                if compact
                else [Text("-", style=NOTE_STYLE), Text("-")]
            ),
            Text(f"{sum(p.numel() for p in self.model.parameters()):,}"),
        )
        for name, type_name, output, num_params, in_forward in module_rows:
            label = name if in_forward else f"{name} (not in forward)"
            cells: list[Text] = [Text(label)]
            if not compact:
                cells.append(Text(type_name, style=NOTE_STYLE))
                cells.append(Text(output))
            cells.append(Text(f"{num_params:,}"))
            table.add_row(*cells)
        natural = _natural_width(table)
        if natural > width:
            table.width = natural

        trainable = sum(
            param.numel() for param in self.model.parameters() if param.requires_grad
        )
        counted_ids: set[int] = set()
        total_bytes = 0
        for param in self.model.parameters():
            if id(param) in counted_ids:
                continue
            counted_ids.add(id(param))
            total_bytes += param.numel() * param.element_size()
        total_params = sum(p.numel() for p in self.model.parameters())
        param_mb = total_bytes / (1024**2)
        output_mb = stats.total_output_bytes / (1024**2)
        total_mb = param_mb + output_mb
        parts: list[Table | Text] = [table]
        parts.extend(
            pack_items(
                "参数  ",
                [
                    Text.assemble(("总计 ", SUB_LABEL_STYLE), (f"{total_params:,}", "")),
                    Text.assemble(("可训练 ", SUB_LABEL_STYLE), (f"{trainable:,}", "")),
                    Text.assemble(("参数 ", SUB_LABEL_STYLE), (f"{param_mb:.2f} MB", "")),
                    Text.assemble(
                        ("前向输出 ", SUB_LABEL_STYLE), (f"{output_mb:.2f} MB", "")
                    ),
                    Text.assemble(("合计 ", SUB_LABEL_STYLE), (f"{total_mb:.2f} MB", "")),
                ],
                width,
                6,
            )
        )
        parts.extend(
            pack_items(
                "输入  ",
                [
                    Text(f"{tuple(input_size)}"),
                    Text.assemble(("dtype ", SUB_LABEL_STYLE), ("torch.long", "")),
                ],
                width,
                6,
            )
        )
        parts.append(Text(""))
        CONSOLE.print(Group(*parts), soft_wrap=True)

    def train_loop(
        self,
        save_iters: int,
        eval_interval: int,
        batch_size: int,
        eval_iters: int,
        max_data_len: int,
        save_dir: Path,
        accum_steps: int = 1,
        eval_batch_size: int | None = None,
        max_steps: int = 0,
    ) -> None:
        """训练循环。``accum_steps`` 为梯度累积步数；``eval_batch_size`` 为 None 时沿用 ``batch_size``。
        ``max_steps`` 大于 0 时训练到该步数后停止，0 表示无限训练。"""
        assert self.model is not None, "请先初始化模型"

        eval_batch: int = eval_batch_size if eval_batch_size is not None else batch_size
        start_time = time.monotonic()
        start_step = self.model.iter_n
        last_losses: dict[str, torch.Tensor] | None = None

        while True:
            if save_iters > 0 and self.model.iter_n % save_iters == 0:
                self.save_model(save_dir=save_dir)

            if eval_interval > 0 and self.model.iter_n % eval_interval == 0:
                losses = self.evaluate_model(
                    batch_size=eval_batch,
                    eval_iters=eval_iters,
                    block_size_range=(1, max_data_len),
                )
                last_losses = losses
                self._update_best_model(losses, save_dir, save_iters > 0)
                self.print_training_status(
                    losses=losses,
                )
                self.log_metrics(
                    losses=losses,
                    train_metrics=getattr(self.model, "last_train_metrics", None),
                )

            if max_steps > 0 and self.model.iter_n >= max_steps:
                break

            self.train_step(
                batch_size=batch_size,
                max_data_len=max_data_len,
                accum_steps=accum_steps,
            )

        elapsed = time.monotonic() - start_time
        steps = self.model.iter_n - start_step
        parts: list[Text] = [Text("")]
        parts.extend(
            pack_items(
                "训练结束  ",
                [
                    Text(f"step {start_step} -> {self.model.iter_n}"),
                    Text(f"新增 {steps} 步"),
                    *(
                        [
                            Text(
                                f"耗时 {elapsed:.1f}s ({steps / elapsed:.2f} step/s)"
                            )
                        ]
                        if elapsed > 0 and steps > 0
                        else ([Text(f"耗时 {elapsed:.1f}s")] if elapsed > 0 else [])
                    ),
                ],
                CONSOLE.width,
                10,
            )
        )
        if last_losses is not None and "val" in last_losses:
            parts.extend(
                pack_items(
                    "最终评估  ",
                    [
                        Text.assemble(
                            ("train ", SUB_LABEL_STYLE),
                            _format_metric(last_losses.get("train")),
                        ),
                        Text.assemble(
                            ("val ", SUB_LABEL_STYLE),
                            _format_metric(last_losses.get("val")),
                        ),
                    ],
                    CONSOLE.width,
                    10,
                )
            )
        CONSOLE.print(Group(*parts), soft_wrap=True)
        if self.writer is not None:
            self.writer.flush()
