import torch

from shared.data import get_autoencode_batch, sample_batch_lengths
from shared.model_base import LLM_ModelBase


class TranslatorTrainingMixin(LLM_ModelBase):
    """负责自编码训练、评估与长度价格更新，宿主模型提供前向与基础状态。"""

    pad_id: int
    max_data_len: int
    last_loss_metrics: dict[str, float | torch.Tensor]
    last_loss_terms: dict[str, torch.Tensor]
    last_train_metrics: dict[str, float | torch.Tensor]
    length_price: float
    eos_id: int
    # 大于 0 时每隔该步数在 train_step 中额外统计梯度贡献；0 表示关闭
    grad_log_interval: int = 0
    # 大于 0 时训练阶段长度价格从 0 线性升到 length_price 的步数；0 表示直接使用目标价格
    length_price_warmup_iters: int = 0
    # 概率掩码强度，缩放 log(p) 加性偏置；评估时始终使用目标强度
    prob_mask_strength: float = 1.0
    # 大于 0 时训练阶段概率掩码强度从 0 线性升到 prob_mask_strength 的步数
    prob_mask_strength_warmup_iters: int = 0
    # 批内变长采样的长度桶宽；0 表示每个样本独立采样（批内最大长度对齐）
    length_bucket_size: int = 32

    def _effective_length_price(self) -> float:
        """当前训练步使用的长度价格：线性预热，评估时始终使用目标价格。"""
        if self.length_price_warmup_iters <= 0 or not self.training:
            return self.length_price
        progress = min(1.0, self.iter_n / self.length_price_warmup_iters)
        return self.length_price * progress

    def _effective_prob_mask_strength(self) -> float:
        """当前训练步使用的概率掩码强度：线性预热，评估时使用目标强度。"""
        if self.prob_mask_strength_warmup_iters <= 0 or not self.training:
            return self.prob_mask_strength
        progress = min(1.0, self.iter_n / self.prob_mask_strength_warmup_iters)
        return self.prob_mask_strength * progress

    @staticmethod
    def _flatten_term_grads(
        loss_terms: dict[str, torch.Tensor],
        named_params: list[tuple[str, torch.nn.Parameter]],
        scale: float,
        totals: dict[str, torch.Tensor],
    ) -> None:
        """对可微分损失分项分别求梯度，展开成扁平向量并累加到 ``totals``。

        ``scale`` 与 ``loss / accum_steps`` 的反向权重一致，因此各分项梯度
        之和等于累积后的总梯度。需要调用方保证反向图尚未释放。
        """
        params = [param for _, param in named_params]
        grad_params = [param for param in params if param.requires_grad]
        for name, term in loss_terms.items():
            grad_map: dict[int, torch.Tensor | None] = {}
            if term.requires_grad:
                grads = torch.autograd.grad(
                    term * scale,
                    grad_params,
                    retain_graph=True,
                    allow_unused=True,
                )
                grad_map = {id(param): grad for param, grad in zip(grad_params, grads)}
            flat = torch.cat(
                [
                    (
                        grad.reshape(-1)
                        if (grad := grad_map.get(id(param))) is not None
                        else torch.zeros_like(param).reshape(-1)
                    )
                    for param in params
                ]
            ).detach()
            if name in totals:
                totals[name] = totals[name] + flat
            else:
                totals[name] = flat

    @staticmethod
    def _grad_group_name(name: str) -> str:
        """把参数名映射到模块组，用于分模块统计梯度范数。"""
        if name.startswith("encoder_blocks."):
            return "encoder"
        if name.startswith("latent_decoder_blocks."):
            return "latent_decoder"
        if name.startswith("decoder_blocks."):
            return "decoder"
        if name.startswith("prior."):
            return "prior"
        if name.startswith(("latent_", "efficient_", "stop_head")):
            return "latent"
        return "human"

    def _collect_grad_metrics(
        self,
        named_params: list[tuple[str, torch.nn.Parameter]],
        term_totals: dict[str, torch.Tensor],
    ) -> dict[str, float]:
        """在裁剪前统计分项梯度范数、与总梯度的余弦/投影占比及分模块梯度范数。"""
        metrics: dict[str, float] = {}
        term_vectors = list(term_totals.values())
        if term_vectors:
            total = term_vectors[0]
            for vector in term_vectors[1:]:
                total = total + vector
        else:
            total = torch.zeros(0)
        total_sq = float(total.dot(total))
        total_norm = max(total_sq, 0.0) ** 0.5
        metrics["grad_norm_total"] = total_norm
        for term_name, vector in term_totals.items():
            stem = term_name.removesuffix("_loss")
            norm = float(vector.norm())
            dot = float(vector.dot(total))
            metrics[f"grad_{stem}_norm"] = norm
            metrics[f"grad_{stem}_cos"] = dot / max(norm * total_norm, 1e-12)
            metrics[f"grad_{stem}_share"] = dot / max(total_sq, 1e-12)

        group_sq: dict[str, float] = {}
        for name, param in named_params:
            if param.grad is None:
                continue
            group = self._grad_group_name(name)
            group_sq[group] = group_sq.get(group, 0.0) + float(
                param.grad.detach().pow(2).sum()
            )
        for group in (
            "human",
            "encoder",
            "latent_decoder",
            "decoder",
            "latent",
            "prior",
        ):
            metrics[f"grad_group_{group}_norm"] = group_sq.get(group, 0.0) ** 0.5
        return metrics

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
        block_start = max(1, min(block_size_range[0], max_content_len))
        block_end = max(block_start, min(block_size_range[1], max_content_len))
        bucket_ids: list[int | None] = [None] * eval_iters
        if self.length_bucket_size > 0:
            first_bucket = (block_start - 1) // self.length_bucket_size
            last_bucket = (block_end - 1) // self.length_bucket_size
            bucket_ids = (
                [first_bucket + (last_bucket - first_bucket) // 2]
                if eval_iters == 1
                else [
                    first_bucket
                    + (k * (last_bucket - first_bucket)) // (eval_iters - 1)
                    for k in range(eval_iters)
                ]
            )
        # 训练/验证共用同一组长度采样，避免两套 split 的 loss 口径受长度差异干扰
        batch_lengths: list[list[int]] = [
            sample_batch_lengths(
                batch_size=batch_size,
                max_length=block_end,
                bucket_size=self.length_bucket_size,
                bucket=bucket_ids[k],
                min_length=block_start,
            )
            for k in range(eval_iters)
        ]
        data = {"train": train_data, "val": val_data}
        for split in ["train", "val"]:
            losses = torch.zeros(eval_iters)
            metric_totals: dict[str, torch.Tensor] = {}
            for k in range(eval_iters):
                lengths = batch_lengths[k]
                X, Y, has_padding, _ = get_autoencode_batch(
                    data=data[split],
                    block_size=block_end,
                    batch_size=batch_size,
                    pad_value=self.pad_id,
                    return_padding=True,
                    eos_id=self.eos_id,
                    lengths=lengths,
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
                out[f"{split}/{name}"] = (total / max(eval_iters, 1)).to(torch.float32)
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
        """随机采样自编码片段，累积 ``accum_steps`` 个 micro-batch 后更新参数。

        ``grad_log_interval > 0`` 且本步（更新后的 ``iter_n``）是其倍数时，
        额外按损失分项与模块组统计梯度贡献，写入 ``last_train_metrics``。
        """
        optimizer.zero_grad(set_to_none=True)
        named_params = list(self.named_parameters())
        collect_grads = self.grad_log_interval > 0 and (
            (self.iter_n + 1) % self.grad_log_interval == 0
        )
        term_grad_totals: dict[str, torch.Tensor] = {}
        metric_totals: dict[str, torch.Tensor] = {}
        for _ in range(accum_steps):
            max_content_len = min(max_data_len - 1, self.max_data_len - 1)
            lengths = sample_batch_lengths(
                batch_size=batch_size,
                max_length=max_content_len,
                bucket_size=self.length_bucket_size,
                min_length=1,
            )
            xb, yb, has_padding, _ = get_autoencode_batch(
                data=data,
                block_size=max_content_len,
                batch_size=batch_size,
                pad_value=self.pad_id,
                return_padding=True,
                eos_id=self.eos_id,
                lengths=lengths,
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
            if collect_grads:
                # 必须在 backward 释放计算图前逐项求梯度
                self._flatten_term_grads(
                    self.last_loss_terms,
                    named_params,
                    scale=1.0 / accum_steps,
                    totals=term_grad_totals,
                )
            (loss / accum_steps).backward()
        grad_metrics: dict[str, float] = {}
        if collect_grads:
            grad_metrics = self._collect_grad_metrics(named_params, term_grad_totals)
        pre_clip_norm = torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=2.0)
        if collect_grads:
            grad_metrics["grad_norm_pre_clip"] = float(pre_clip_norm)
        self.last_loss_terms = {}
        optimizer.step()
        scheduler.step()
        assert metric_totals
        self.last_train_metrics = {
            name: (total / accum_steps).to(torch.float32)
            for name, total in metric_totals.items()
        }
        self.last_train_metrics.update(grad_metrics)
        self.iter_n += 1
