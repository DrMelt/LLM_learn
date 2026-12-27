import math

import torch

from shared.data import get_autoencode_batch, sample_batch_lengths
from shared.model_base import LLM_ModelBase

GRAD_CLIP_MAX_NORM: float = 30.0
# 评估采样固定种子：同一评估配置每次构造同一评估批次，消除评估点间采样抖动
EVAL_SAMPLE_SEED: int = 0


class TranslatorTrainingMixin(LLM_ModelBase):
    """负责自编码训练、评估与长度价格更新，宿主模型提供前向与基础状态。"""

    pad_id: int
    max_data_len: int
    last_loss_metrics: dict[str, float | torch.Tensor]
    last_loss_terms: dict[str, torch.Tensor]
    last_train_metrics: dict[str, float | torch.Tensor]
    last_grad_metrics: dict[str, float]
    last_grad_step: int | None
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
    # 训练前向的混合精度：fp32 / bf16 / fp16；参数、梯度与评估保持 FP32
    precision: str = "fp32"

    def _autocast_context(self, device: torch.device) -> torch.autocast:
        """训练前向的 autocast 上下文：按 ``precision`` 切换精度。"""
        if self.precision == "fp32":
            return torch.autocast(device_type=device.type, enabled=False)
        if self.precision == "bf16":
            dtype = torch.bfloat16
        elif self.precision == "fp16":
            dtype = torch.float16
        else:
            raise ValueError(f"不支持的精度: {self.precision}")
        return torch.autocast(
            device_type=device.type,
            dtype=dtype,
            enabled=True,
        )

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
        grad_scale: float = 1.0,
    ) -> None:
        """对可微分损失分项分别求梯度，展开成扁平向量并累加到 ``totals``。

        ``scale`` 与 ``loss / accum_steps`` 的反向权重一致，因此各分项梯度
        之和等于累积后的总梯度。``grad_scale`` 用于 FP16 梯度缩放：先放大
        损失求梯度避免下溢，累加前再除回 ``grad_scale`` 恢复未缩放梯度。
        需要调用方保证反向图尚未释放。
        """
        params = [param for _, param in named_params]
        grad_params = [param for param in params if param.requires_grad]
        for name, term in loss_terms.items():
            grad_map: dict[int, torch.Tensor | None] = {}
            if term.requires_grad:
                grads = torch.autograd.grad(
                    term.float() * (scale * grad_scale),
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
            if grad_scale != 1.0:
                flat = flat / grad_scale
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
        """统计裁剪前的分项梯度范数、余弦/投影占比与分模块梯度范数。"""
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
            bucket_count = last_bucket - first_bucket + 1
            if eval_iters == 1:
                bucket_ids = [first_bucket + (last_bucket - first_bucket) // 2]
            elif eval_iters <= bucket_count:
                # 迭代数不超过桶数时覆盖首尾桶并均匀抽样，保留长度极值
                bucket_ids = [
                    first_bucket
                    + (k * (bucket_count - 1)) // (eval_iters - 1)
                    for k in range(eval_iters)
                ]
            else:
                # 迭代数超过桶数时均匀覆盖全部桶并尽量均分重复次数
                bucket_ids = [
                    first_bucket + (k * bucket_count) // eval_iters
                    for k in range(eval_iters)
                ]
        # 每个长度桶按其覆盖长度数占总长度的比例分配权重，避免重复抽到的桶
        # 权重翻倍导致评估均值偏向某些长度
        bucket_counts: dict[int, int] = {}
        for bucket in bucket_ids:
            if bucket is not None:
                bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1
        weights: list[float] = []
        for bucket in bucket_ids:
            if bucket is None:
                weights.append(1.0)
                continue
            low = max(bucket * self.length_bucket_size + 1, block_start)
            high = min((bucket + 1) * self.length_bucket_size, block_end)
            width = max(high - low + 1, 1)
            weights.append(width / bucket_counts[bucket])
        weight_sum = max(sum(weights), 1e-12)
        # 每个评估批固定种子：长度、条目与片段起点均确定性复现，且训练与验证
        # 共用同一采样序列，避免评估点间因随机采样产生的抖动
        seeds = [EVAL_SAMPLE_SEED + k for k in range(eval_iters)]
        batch_lengths: list[list[int]] = []
        for k in range(eval_iters):
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(seeds[k])
                batch_lengths.append(
                    sample_batch_lengths(
                        batch_size=batch_size,
                        max_length=block_end,
                        bucket_size=self.length_bucket_size,
                        bucket=bucket_ids[k],
                        min_length=block_start,
                    )
                )
        data = {"train": train_data, "val": val_data}
        for split in ["train", "val"]:
            weighted_losses = torch.zeros(eval_iters, dtype=torch.float64)
            metric_totals: dict[str, torch.Tensor] = {}
            for k in range(eval_iters):
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(seeds[k])
                    X, Y, has_padding, _ = get_autoencode_batch(
                        data=data[split],
                        block_size=block_end,
                        batch_size=batch_size,
                        pad_value=self.pad_id,
                        return_padding=True,
                        eos_id=self.eos_id,
                        lengths=batch_lengths[k],
                    )
                _, loss = self(X, Y, has_padding=has_padding)
                assert loss is not None
                weight = weights[k]
                weighted_losses[k] = loss.item() * weight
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
                    metric_totals[name] = metric_totals[name] + metric * weight
            out[split] = (weighted_losses.sum() / weight_sum).to(torch.float32)
            for name, total in metric_totals.items():
                out[f"{split}/{name}"] = (total / weight_sum).to(torch.float32)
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
        grad_scaler: torch.amp.GradScaler | None = None,
    ) -> None:
        """随机采样自编码片段，累积 ``accum_steps`` 个 micro-batch 后更新参数。

        启用 FP16 时传入 ``grad_scaler``：反向前缩放损失，裁剪梯度前先
        ``unscale_``，由 scaler 在出现非有限梯度时跳过参数更新，并在未真正
        更新时保持学习率调度器不变。``grad_log_interval > 0`` 且本步（更新后
        的 ``iter_n``）是其倍数时，额外按损失分项与模块组统计梯度贡献，写入
        ``last_grad_metrics``。
        """
        scaler = (
            grad_scaler
            if grad_scaler is not None and grad_scaler.is_enabled()
            else None
        )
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
            with self._autocast_context(xb.device):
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
                # 必须在 backward 释放计算图前逐项求梯度；FP16 下与主损失
                # 使用相同缩放系数，避免小梯度在反传过程中下溢
                grad_scale = scaler.get_scale() if scaler is not None else 1.0
                self._flatten_term_grads(
                    self.last_loss_terms,
                    named_params,
                    scale=1.0 / accum_steps,
                    totals=term_grad_totals,
                    grad_scale=grad_scale,
                )
            scaled_loss = loss / accum_steps
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
        if scaler is not None:
            # 必须在梯度裁剪与梯度统计前恢复未缩放梯度
            scaler.unscale_(optimizer)
        grad_metrics = (
            self._collect_grad_metrics(named_params, term_grad_totals)
            if collect_grads
            else {}
        )
        pre_clip_norm = float(
            torch.nn.utils.clip_grad_norm_(
                self.parameters(), max_norm=GRAD_CLIP_MAX_NORM
            )
        )
        step_skipped = scaler is not None and not math.isfinite(pre_clip_norm)
        if collect_grads:
            grad_metrics["grad_norm_pre_clip"] = pre_clip_norm
            grad_metrics["grad_norm_post_clip"] = min(
                pre_clip_norm, GRAD_CLIP_MAX_NORM
            )
            grad_metrics["grad_clip_max_norm"] = GRAD_CLIP_MAX_NORM
            grad_metrics["grad_clipped"] = (
                1.0 if pre_clip_norm > GRAD_CLIP_MAX_NORM * (1 + 1e-6) else 0.0
            )
            self.last_grad_metrics = grad_metrics
            self.last_grad_step = self.iter_n + 1
        self.last_loss_terms = {}
        # 出现非有限梯度时 scaler.step 会跳过参数更新；对应地跳过 scheduler
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        if not step_skipped:
            scheduler.step()
        assert metric_totals
        self.last_train_metrics = {
            name: (total / accum_steps).to(torch.float32)
            for name, total in metric_totals.items()
        }
        self.iter_n += 1
