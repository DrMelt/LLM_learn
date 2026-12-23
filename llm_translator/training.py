import random

import torch

from shared.data import get_autoencode_batch
from shared.model_base import LLM_ModelBase


class TranslatorTrainingMixin(LLM_ModelBase):
    """负责自编码训练、评估与长度价格更新，宿主模型提供前向与基础状态。"""

    pad_id: int
    max_data_len: int
    last_reg_metrics: dict[str, float | torch.Tensor]
    ce_ema: float | None
    ce_ema_beta: float
    ce_target: float
    price_lr: float
    length_price: float
    length_price_min: float
    length_price_max: float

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
        block_size_samples: list[int] = [
            int(v)
            for v in torch.linspace(
                block_size_range[0],
                block_size_range[1],
                steps=eval_iters,
                dtype=torch.int32,
            ).tolist()
        ]
        data = {"train": train_data, "val": val_data}
        for split in ["train", "val"]:
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                X, Y, has_padding = get_autoencode_batch(
                    data=data[split],
                    block_size=block_size_samples[k],
                    batch_size=batch_size,
                    pad_value=self.pad_id,
                    return_padding=True,
                )
                _, loss = self(X, Y, has_padding=has_padding)
                assert loss is not None
                losses[k] = loss.item()
            out[split] = losses.mean()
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
        ce_accum: torch.Tensor | None = None
        for _ in range(accum_steps):
            data_sample_len = random.randint(1, min(max_data_len, self.max_data_len))
            xb, yb, has_padding = get_autoencode_batch(
                data=data,
                block_size=data_sample_len,
                batch_size=batch_size,
                pad_value=self.pad_id,
                return_padding=True,
            )
            _, loss = self(xb, yb, has_padding=has_padding)
            assert loss is not None
            ce = self.last_reg_metrics["ce"]
            assert isinstance(ce, torch.Tensor)
            ce_accum = ce.double() if ce_accum is None else ce_accum + ce.double()
            (loss / accum_steps).backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()
        assert ce_accum is not None
        self._update_length_price(float(ce_accum / accum_steps))
        self.iter_n += 1
