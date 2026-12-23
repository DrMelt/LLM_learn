import random

import torch

from shared.data import get_autoencode_batch
from shared.model_base import LLM_ModelBase


class TranslatorTrainingMixin(LLM_ModelBase):
    """负责自编码训练、评估与长度价格更新，宿主模型提供前向与基础状态。"""

    pad_id: int
    max_data_len: int
    last_loss_metrics: dict[str, float | torch.Tensor]
    last_train_metrics: dict[str, float | torch.Tensor]
    ce_ema: float | None
    ce_ema_beta: float
    ce_target: float
    price_lr: float
    length_price: float
    length_price_min: float
    length_price_max: float
    eos_id: int

    def _update_length_price(self, ce: float) -> None:
        """按 EMA 后的重建误差反馈长度价格：CE 高于目标时降价、允许更长。"""
        if self.ce_ema is None:
            self.ce_ema = ce
        else:
            self.ce_ema = self.ce_ema_beta * self.ce_ema + (1.0 - self.ce_ema_beta) * ce
        delta = self.price_lr * (self.ce_target - self.ce_ema)
        self.length_price = min(
            self.length_price_max,
            max(self.length_price_min, self.length_price + delta),
        )

    @torch.no_grad()
    def estimate_loss(
        self,
        block_size_range: tuple[int, int],
        batch_size: int,
        eval_iters: int,
        train_data: list[torch.Tensor],
        val_data: list[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        self.eval()
        max_content_len = self.max_data_len - 1
        block_start = min(block_size_range[0], max_content_len)
        block_end = min(block_size_range[1], max_content_len)
        block_size_samples: list[int] = [
            max(1, int(v))
            for v in torch.linspace(
                block_start,
                block_end,
                steps=eval_iters,
                dtype=torch.int32,
            ).tolist()
        ]
        data = {"train": train_data, "val": val_data}
        for split in ["train", "val"]:
            losses = torch.zeros(eval_iters)
            metric_totals: dict[str, torch.Tensor] = {}
            for k in range(eval_iters):
                X, Y, has_padding = get_autoencode_batch(
                    data=data[split],
                    block_size=block_size_samples[k],
                    batch_size=batch_size,
                    pad_value=self.pad_id,
                    return_padding=True,
                    eos_id=self.eos_id,
                )
                _, loss = self(X, Y, has_padding=has_padding)
                assert loss is not None
                losses[k] = loss.item()
                for name, value in self.last_loss_metrics.items():
                    if isinstance(value, torch.Tensor):
                        metric = value.detach().double()
                    else:
                        metric = torch.tensor(
                            value, dtype=torch.float64, device=loss.device
                        )
                    if name not in metric_totals:
                        metric_totals[name] = torch.zeros(
                            (), dtype=torch.float64, device=loss.device
                        )
                    metric_totals[name] = metric_totals[name] + metric
            out[split] = losses.mean()
            for name, total in metric_totals.items():
                out[f"{split}/{name}"] = (total / max(eval_iters, 1)).to(
                    torch.float32
                )
        self.train()
        return out

    def train_step(
        self,
        data: list[torch.Tensor],
        max_data_len: int,
        batch_size: int,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        accum_steps: int = 1,
    ) -> None:
        """随机采样自编码片段，累积 ``accum_steps`` 个 micro-batch 后更新参数。"""
        optimizer.zero_grad(set_to_none=True)
        metric_totals: dict[str, torch.Tensor] = {}
        for _ in range(accum_steps):
            data_sample_len = random.randint(
                1, min(max_data_len - 1, self.max_data_len - 1)
            )
            xb, yb, has_padding = get_autoencode_batch(
                data=data,
                block_size=data_sample_len,
                batch_size=batch_size,
                pad_value=self.pad_id,
                return_padding=True,
                eos_id=self.eos_id,
            )
            _, loss = self(xb, yb, has_padding=has_padding)
            assert loss is not None
            for name, value in self.last_loss_metrics.items():
                if isinstance(value, torch.Tensor):
                    metric = value.detach().double()
                else:
                    metric = torch.tensor(
                        value, dtype=torch.float64, device=loss.device
                    )
                if name not in metric_totals:
                    metric_totals[name] = torch.zeros(
                        (), dtype=torch.float64, device=loss.device
                    )
                metric_totals[name] = metric_totals[name] + metric
            (loss / accum_steps).backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()
        assert metric_totals
        self.last_train_metrics = {
            name: (total / accum_steps).to(torch.float32)
            for name, total in metric_totals.items()
        }
        ce = self.last_train_metrics["token_loss"]
        assert isinstance(ce, torch.Tensor)
        self._update_length_price(float(ce))
        self.iter_n += 1
