import re
from pathlib import Path
from typing import cast

import torch
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.tensorboard import SummaryWriter
from torchinfo import summary

from .data import load_data_tensors
from .device import DEVICE
from .model_base import LLM_ModelBase

MODEL_FILE_PATTERN: re.Pattern[str] = re.compile(r"^model_(\d+)\.pth$")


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


class TrainEnv:
    """训练流程封装：持有模型、优化器、学习率调度器、数据与 TensorBoard 记录器。"""

    def __init__(
        self,
    ):
        self.device: torch.device = DEVICE
        self.model: LLM_ModelBase | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.scheduler: LRScheduler | None = None
        self.writer: SummaryWriter | None = None
        self.train_data: list[torch.Tensor] | None = None
        self.val_data: list[torch.Tensor] | None = None

    def set_model(
        self,
        model: LLM_ModelBase,
    ) -> LLM_ModelBase:
        self.model = model
        assert self.model is not None, "Model is not set"
        self.model.to(self.device).train()
        return self.model

    def load_model(self, model_path: Path) -> LLM_ModelBase:
        """从文件加载模型"""
        self.model = cast(LLM_ModelBase, torch.load(model_path, weights_only=False))
        assert self.model is not None, "Model loading failed"
        self.model.to(self.device).train()
        return self.model

    def load_latest_model(self, save_dir: Path) -> LLM_ModelBase:
        """加载 ``save_dir`` 中 iter 最大的 checkpoint，用于断点续训。"""
        return self.load_model(model_path=latest_model_path(save_dir))

    def setup_optimizers(
        self,
        learning_rate: float,
        warmup_iters: int,
        cos_T_0: int,
        cos_T_mult: int,
        cos_eta_min: float,
    ) -> tuple[torch.optim.Optimizer, LRScheduler]:
        """设置优化器和学习率调度器"""
        assert self.model is not None, "Model is not set"

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)

        # 预热学习率调度器
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer,
            start_factor=1e-3,
            end_factor=1.0,
            total_iters=warmup_iters,
        )

        # 余弦退火学习率调度器
        cos_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=cos_T_0,
            T_mult=cos_T_mult,
            eta_min=cos_eta_min,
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

        save_dir.mkdir(exist_ok=True)
        model_path = save_dir / f"model_{self.model.iter_n}.pth"
        torch.save(self.model, model_path)
        print(f"模型已保存到 {model_path}")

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

        if train_metrics is None:
            train_metrics = getattr(self.model, "last_train_metrics", None)
        if train_metrics:
            for name, value in train_metrics.items():
                if isinstance(value, torch.Tensor):
                    value = value.item()
                self.writer.add_scalar(f"Train/{name}", value, step)

        for name, value in losses.items():
            if "/" in name:
                if isinstance(value, torch.Tensor):
                    value = value.item()
                self.writer.add_scalar(f"Eval/{name}", value, step)

    def print_training_status(self, losses: dict[str, torch.Tensor]) -> None:
        """打印训练状态"""
        assert self.model is not None, "请先初始化模型"
        assert self.scheduler is not None, "请先初始化学习率调度器"

        lr = self.scheduler.get_last_lr()[0]
        lr_str = f"\t lr {lr:.2e}" if lr is not None else ""
        print(
            f"step {self.model.iter_n}\t{lr_str}\t train loss {losses['train']:.4e}\t val loss {losses['val']:.4e}"
        )
        train_metrics = getattr(self.model, "last_train_metrics", None)
        if train_metrics:
            token_loss = float(train_metrics.get("token_loss", 0.0))
            eos_ce = float(train_metrics.get("eos_ce", 0.0))
            length_loss = float(train_metrics.get("length_loss", 0.0))
            reg_loss = float(train_metrics.get("reg_loss", 0.0))
            prior_loss = float(train_metrics.get("prior_loss", 0.0))
            print(
                f"\t token {token_loss:.4f} eos_ce {eos_ce:.4f} length {length_loss:.4f} "
                f"reg {reg_loss:.4f} prior {prior_loss:.4f}"
            )
            grad_total = train_metrics.get("grad_norm_total")
            if grad_total is not None:
                shares = ", ".join(
                    f"{name[:-5]} {float(train_metrics.get(f'grad_{name[:-5]}_share', 0.0)):+.2f}"
                    for name in ("token_loss", "length_loss", "reg_loss", "prior_loss")
                )
                print(
                    f"\t grad_norm {float(grad_total):.3f} pre_clip {float(train_metrics.get('grad_norm_pre_clip', 0.0)):.3f} "
                    f"| share {shares}"
                )

    def model_summary(self, input_size: tuple[int, ...], depth: int = 3) -> None:
        """打印模型摘要信息"""
        assert self.model is not None, "请先初始化模型"

        summary(
            self.model,
            input_size=input_size,
            dtypes=[torch.long],
            row_settings=["var_names"],
            depth=depth,
        )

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

        while True:
            if save_iters > 0 and self.model.iter_n % save_iters == 0:
                self.save_model(save_dir=save_dir)

            if eval_interval > 0 and self.model.iter_n % eval_interval == 0:
                losses = self.evaluate_model(
                    batch_size=eval_batch,
                    eval_iters=eval_iters,
                    block_size_range=(1, max_data_len),
                )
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
