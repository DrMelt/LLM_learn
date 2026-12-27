import torch
from torch import nn

from .data import CharacterMapper, get_batch


class LLM_ModelBase(nn.Module):
    """字符级语言模型基类。

    子类必须实现 ``forward`` 与 ``_target_offset_func``：
    ``forward`` 输入 (B, T) 字符索引，返回 logits 与 loss，未传 targets 时 loss 为 None；
    ``_target_offset_func`` 给出目标片段相对输入起点的偏移；
    ``out_nums`` 是每个样本的 forecast step 数。
    """

    def __init__(self, vocab_map: CharacterMapper, out_nums: int):
        super().__init__()
        self.iter_n: int = 0

        self.vocab_map: CharacterMapper = vocab_map
        self.out_nums: int = out_nums

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        raise NotImplementedError("forward method must be implemented in subclass")

    def train_step(
        self,
        data: list[torch.Tensor],
        max_data_len: int,
        batch_size: int,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        accum_steps: int = 1,
        grad_scaler: torch.amp.GradScaler | None = None,
    ) -> None:
        raise NotImplementedError("train_step method must be implemented in subclass")

    def generate(
        self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0
    ) -> torch.Tensor:
        # idx 形状 (B, T)，当前上下文的字符索引
        raise NotImplementedError("generate method must be implemented in subclass")

    def _target_offset_func(self, block_size: int) -> int:
        raise NotImplementedError(
            "target_offset_func method must be implemented in subclass"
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
                X, Y = get_batch(
                    data=data[split],
                    block_size=block_size_samples[k],
                    batch_size=batch_size,
                    target_len=self.out_nums,
                    target_offset=self._target_offset_func(block_size_samples[k]),
                )
                _, loss = self(X, Y)
                assert loss is not None
                losses[k] = loss.item()
            out[split] = losses.mean()
        self.train()
        return out
