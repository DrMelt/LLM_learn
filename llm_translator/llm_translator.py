import random

import torch
from torch import nn
from torch.nn import functional as F

from shared import module
from shared.data import CharacterMapper, get_autoencode_batch
from shared.model_base import LLM_ModelBase

from .prior import EfficientPrior


class EfficientVectorRegularizer(nn.Module):
    """对有效高效向量做方差下限、协方差解耦与范数约束。"""

    def __init__(
        self,
        variance_weight: float,
        covariance_weight: float,
        norm_weight: float,
        variance_target: float,
    ):
        super().__init__()
        self.variance_weight = variance_weight
        self.covariance_weight = covariance_weight
        self.norm_weight = norm_weight
        self.variance_target = variance_target

    def forward(
        self, z: torch.Tensor, valid_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        valid_z = z[valid_mask]
        if valid_z.shape[0] < 2:
            zero = z.new_zeros(())
            return zero, zero, zero, zero

        std = torch.sqrt(valid_z.var(dim=0, unbiased=False) + 1e-4)
        variance = F.relu(self.variance_target - std).mean()

        centered = valid_z - valid_z.mean(dim=0, keepdim=True)
        covariance = centered.t() @ centered / (valid_z.shape[0] - 1)
        off_diagonal = covariance - torch.diag_embed(covariance.diagonal())
        covariance_loss = off_diagonal.pow(2).sum() / z.shape[-1]

        norm = valid_z.norm(dim=-1).mean()

        total = (
            self.variance_weight * variance
            + self.covariance_weight * covariance_loss
            + self.norm_weight * norm
        )
        return total, variance, covariance_loss, norm


class LLMTranslatorModel(LLM_ModelBase):
    """共享主干的连续向量自编码器，联合训练高效向量先验。

    方向由输入模态、查询模态、位置表和固定输出头表达；高效头服务第一阶段，
    自然语言头服务第二阶段；先验与解码器共享编码器学习到的高效向量。
    """

    def __init__(
        self,
        vocab_map: CharacterMapper,
        n_embd: int,
        head_nums: int,
        n_layer_encode: int,
        n_layer_decode: int,
        max_latent_len: int,
        max_data_len: int,
        stop_threshold: float = 0.5,
        length_price_init: float = 0.0,
        ce_target: float = 2.5,
        price_lr: float = 0.01,
        length_price_min: float = 0.0,
        length_price_max: float = 2.0,
        ce_ema_beta: float = 0.9,
        latent_variance_weight: float = 0.1,
        latent_covariance_weight: float = 0.01,
        latent_norm_weight: float = 0.0,
        variance_target: float = 0.2,
        human_stop_weight: float = 0.1,
        prior_n_layer: int = 4,
        prior_mse_weight: float = 0.1,
        prior_stop_weight: float = 0.1,
        sample_stop: bool = True,
    ):
        super().__init__(
            vocab_map=vocab_map,
            out_nums=max_data_len,  # 自编码目标长度上限，兼容基类接口
        )
        if n_embd % head_nums != 0:
            raise ValueError("n_embd 必须能被 head_nums 整除")
        if max_latent_len < 1 or max_data_len < 1:
            raise ValueError("max_latent_len 与 max_data_len 必须大于 0")
        if not 0.0 < stop_threshold < 1.0:
            raise ValueError("stop_threshold 必须在 0 与 1 之间")
        if length_price_min < 0.0 or length_price_max < length_price_min:
            raise ValueError("length_price 范围必须非负且 min <= max")
        if price_lr < 0.0 or ce_ema_beta < 0.0 or ce_ema_beta >= 1.0:
            raise ValueError("price_lr 不能为负，ce_ema_beta 必须在 [0, 1) 内")
        if prior_n_layer < 1:
            raise ValueError("prior_n_layer 必须大于 0")
        if prior_mse_weight < 0.0 or prior_stop_weight < 0.0:
            raise ValueError("prior 损失权重不能为负")

        self.n_embd: int = n_embd
        self.max_latent_len: int = max_latent_len
        self.max_data_len: int = max_data_len
        self.stop_threshold: float = stop_threshold
        self.length_price: float = length_price_init
        self.ce_target: float = ce_target
        self.price_lr: float = price_lr
        self.length_price_min: float = length_price_min
        self.length_price_max: float = length_price_max
        self.ce_ema_beta: float = ce_ema_beta
        self.human_stop_weight: float = human_stop_weight
        self.prior_mse_weight: float = prior_mse_weight
        self.prior_stop_weight: float = prior_stop_weight
        self.sample_stop: bool = sample_stop
        self.ce_ema: float | None = None
        self.pad_id: int = vocab_map.stoi[vocab_map.pad_token]
        self.last_reg_metrics: dict[str, float] = {}

        self.human_embedding: nn.Embedding = nn.Embedding(
            vocab_map.max_vocab_size, n_embd
        )
        self.human_source_position: nn.Embedding = nn.Embedding(max_data_len, n_embd)
        self.human_target_position: nn.Embedding = nn.Embedding(max_data_len, n_embd)
        self.efficient_position: nn.Embedding = nn.Embedding(max_latent_len, n_embd)
        self.efficient_norm: nn.LayerNorm = nn.LayerNorm(n_embd)
        self.latent_proj: nn.Linear = nn.Linear(n_embd, n_embd, bias=False)
        self.latent_norm: nn.LayerNorm = nn.LayerNorm(n_embd)
        self.stop_head: nn.Linear = nn.Linear(n_embd, 1)
        self.human_stop_head: nn.Linear = nn.Linear(n_embd, 1)
        self.human_unembed: nn.Linear = nn.Linear(
            n_embd, vocab_map.max_vocab_size, bias=False
        )
        self.start_embedding: nn.Parameter = nn.Parameter(torch.empty(n_embd))

        self.encoder_blocks: nn.ModuleList = nn.ModuleList(
            [
                module.Block_Self(
                    n_embd=n_embd,
                    n_head=head_nums,
                    head_size=n_embd // head_nums,
                )
                for _ in range(n_layer_encode)
            ]
        )
        self.decoder_blocks: nn.ModuleList = nn.ModuleList(
            [
                module.Block_Decoder(n_embd=n_embd, n_head=head_nums)
                for _ in range(n_layer_decode)
            ]
        )
        self.regularizer: EfficientVectorRegularizer = EfficientVectorRegularizer(
            variance_weight=latent_variance_weight,
            covariance_weight=latent_covariance_weight,
            norm_weight=latent_norm_weight,
            variance_target=variance_target,
        )

        self.apply(self._init_weights)
        nn.init.normal_(self.start_embedding, mean=0.0, std=0.02)
        self.human_unembed.weight = self.human_embedding.weight
        # 采样停止动作时让初始期望长度接近全长，再由重建奖励与长度价格决定收缩
        nn.init.constant_(self.stop_head.bias, -5.0)
        nn.init.constant_(self.human_stop_head.bias, -2.0)
        self.prior: EfficientPrior = EfficientPrior(
            n_embd=n_embd,
            head_nums=head_nums,
            n_layer=prior_n_layer,
            max_latent_len=max_latent_len,
        )

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            if module.weight is not None:
                torch.nn.init.ones_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

    @staticmethod
    def _mask_bias(valid: torch.Tensor, neg: float = -1e4) -> torch.Tensor:
        """把有效位置掩码转成 SDPA 的加性偏置。"""
        return (1.0 - valid.to(torch.float32)).unsqueeze(1).unsqueeze(1) * neg

    def _length_gates(
        self, stop_logits: torch.Tensor, sample: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回前缀保留门、期望保留个数与停止概率。第一个位置始终保留。

        训练且 ``sample=True`` 时把停止视为概率动作：逐位置按
        ``keep ~ Bernoulli(1 - stop_prob)`` 采样并取前缀乘积作为硬门；
        未采样（如 ``sample_stop=False`` 训练）时按阈值前缀门并用逐位置
        straight-through 保留 CE 梯度；评估时用确定性阈值截断。
        期望保留个数始终按前缀软概率求和，作为策略期望长度。
        """
        stop_prob = torch.sigmoid(stop_logits)
        first = torch.zeros_like(stop_prob[:, :1])
        stop_prob = torch.cat([first, stop_prob[:, 1:]], dim=1)

        keep_prob = 1.0 - stop_prob
        soft_len = torch.cumprod(keep_prob, dim=1).sum(dim=1)
        if sample and torch.is_grad_enabled():
            keep_actions = (torch.rand_like(keep_prob) < keep_prob).to(keep_prob.dtype)
            gate = torch.cumprod(keep_actions, dim=1)
        else:
            keep_hard = (stop_prob < self.stop_threshold).to(keep_prob.dtype)
            hard = torch.cumprod(keep_hard, dim=1)
            if torch.is_grad_enabled():
                # 不采样时保留逐位置 straight-through，让 CE 仍能调整停止概率
                gate = hard - keep_prob.detach() + keep_prob
            else:
                gate = hard
        return gate, soft_len, stop_prob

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

    def _run_encoder(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None
    ) -> torch.Tensor:
        for block in self.encoder_blocks:
            x = block(x, attn_mask=attn_mask)
        return x

    def _run_decoder(
        self,
        memory: torch.Tensor,
        queries: torch.Tensor,
        self_attn_mask: torch.Tensor | None,
        cross_attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        for block in self.decoder_blocks:
            queries = block(
                memory,
                queries,
                self_attn_mask=self_attn_mask,
                cross_attn_mask=cross_attn_mask,
            )
        return queries

    def _efficient_source(
        self, idx: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """第一段生成高效向量，第二段源编码后返回记忆与停止掩码。"""
        B, T = idx.shape
        if T > self.max_data_len:
            raise ValueError("输入长度超过 max_data_len")
        source_valid = idx != self.pad_id
        source_bias = self._mask_bias(source_valid)
        positions = torch.arange(T, device=idx.device)
        human_emb = self.human_embedding(idx) + self.human_source_position(
            positions
        ).unsqueeze(0)
        memory_x = self._run_encoder(human_emb, source_bias)

        latent_positions = torch.arange(self.max_latent_len, device=idx.device)
        latent_queries = (
            self.efficient_position(latent_positions).unsqueeze(0).expand(B, -1, -1)
        )
        latent_hidden = self._run_decoder(memory_x, latent_queries, None, source_bias)
        z = self.latent_norm(self.latent_proj(latent_hidden))
        # 停止头输出作为策略动作概率；采样门不可导，策略梯度经 log_prob 回传
        stop_logits = self.stop_head(z).squeeze(-1)
        gate, soft_len, stop_prob = self._length_gates(
            stop_logits, sample=self.training and self.sample_stop
        )
        valid_hard = gate > 0.5

        # 注意力掩码用硬前缀门屏蔽 encoder 内部对无效位置的访问；门控只乘在
        # encoder 输出上，前向把无效位置记忆清零，反向时 CE 对 gate 的梯度是
        # <dCE/dmemory_t, raw_memory_t>，即使位置当前被关闭也能重新打开。
        stop_bias = self._mask_bias(valid_hard.to(torch.float32))
        efficient_emb = self.efficient_norm(z) + self.efficient_position(
            latent_positions
        ).unsqueeze(0).expand(B, -1, -1)
        raw_memory = self._run_encoder(efficient_emb, stop_bias)
        memory_z = gate.unsqueeze(-1) * raw_memory
        return memory_z, None, valid_hard, soft_len, stop_prob, z

    def _human_queries(self, prefix_tokens: torch.Tensor) -> torch.Tensor:
        B = prefix_tokens.shape[0]
        T = prefix_tokens.shape[1] + 1
        positions = torch.arange(T, device=prefix_tokens.device)
        start_position = self.human_target_position(
            torch.zeros(B, dtype=torch.long, device=prefix_tokens.device)
        )
        start = (
            self.start_embedding.unsqueeze(0).expand(B, -1) + start_position
        ).unsqueeze(1)
        if prefix_tokens.shape[1] == 0:
            return start

        previous = self.human_embedding(prefix_tokens) + self.human_target_position(
            positions[1:]
        ).unsqueeze(0)
        return torch.cat([start, previous], dim=1)

    def _human_hidden(
        self,
        memory_z: torch.Tensor,
        stop_bias: torch.Tensor | None,
        prefix_tokens: torch.Tensor,
    ) -> torch.Tensor:
        B = prefix_tokens.shape[0]
        queries = self._human_queries(prefix_tokens)
        prefix_valid = prefix_tokens != self.pad_id
        first_valid = torch.ones((B, 1), dtype=torch.bool, device=prefix_tokens.device)
        query_valid = torch.cat([first_valid, prefix_valid], dim=1)
        self_bias = self._mask_bias(query_valid)
        return self._run_decoder(memory_z, queries, self_bias, stop_bias)

    def _human_outputs(
        self,
        memory_z: torch.Tensor,
        stop_bias: torch.Tensor | None,
        prefix_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self._human_hidden(memory_z, stop_bias, prefix_tokens)
        logits = self.human_unembed(hidden)
        stop_logits = self.human_stop_head(hidden).squeeze(-1)
        return logits, stop_logits

    def _human_logits(
        self,
        memory_z: torch.Tensor,
        stop_bias: torch.Tensor | None,
        prefix_tokens: torch.Tensor,
    ) -> torch.Tensor:
        logits, _ = self._human_outputs(memory_z, stop_bias, prefix_tokens)
        return logits

    def _target_offset_func(self, block_size: int) -> int:
        """自编码目标与输入同起点。"""
        return 0

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        memory_z, stop_bias, valid_hard, soft_len, stop_prob, z = (
            self._efficient_source(idx)
        )
        target_ids = idx if targets is None else targets
        logits, human_stop_logits = self._human_outputs(
            memory_z, stop_bias, target_ids[:, :-1]
        )

        if targets is None:
            return logits, None

        B = targets.shape[0]
        human_valid = targets != self.pad_id
        token_ce = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=self.pad_id,
            reduction="none",
        ).view(B, -1)
        token_ce = token_ce * human_valid.to(torch.float32)
        valid_tokens = human_valid.sum(dim=1).clamp_min(1)
        sample_ce = token_ce.sum(dim=1) / valid_tokens
        loss = token_ce.sum() / human_valid.sum().clamp_min(1)

        valid_counts = human_valid.sum(dim=1)
        last_idx = (valid_counts - 1).clamp_min(0)
        stop_target = torch.zeros_like(human_stop_logits)
        stop_target.scatter_(1, last_idx.unsqueeze(1), 1.0)
        human_stop_all = F.binary_cross_entropy_with_logits(
            human_stop_logits, stop_target, reduction="none"
        )
        human_stop_loss = (
            human_stop_all * human_valid.to(torch.float32)
        ).sum() / human_valid.sum().clamp_min(1)

        expected_len = soft_len.mean()
        valid_len = valid_hard.sum(dim=1).to(torch.float32)

        if self.training and self.sample_stop and torch.is_grad_enabled():
            # REINFORCE：采样到的停止前缀视为动作，奖励为负的重建误差与长度代价。
            # 基准取当前策略的期望长度和 batch 平均重建误差，降低梯度方差。
            keep_prob = (1.0 - stop_prob).clamp_min(1e-6)
            log_keep = torch.log(keep_prob)
            log_stop = torch.log(stop_prob.clamp_min(1e-6))
            log_prob = (log_keep * valid_hard.to(torch.float32)).sum(dim=1)
            lengths = valid_hard.sum(dim=1)
            stopped = lengths < self.max_latent_len
            # 停止动作发生在最后一个保留位置之后（长度 1 对应索引 1）
            stop_idx = lengths.clamp_max(self.max_latent_len - 1)
            log_stop_at = log_stop.gather(1, stop_idx.unsqueeze(1)).squeeze(1)
            log_prob = log_prob + torch.where(
                stopped, log_stop_at, torch.zeros_like(log_stop_at)
            )
            ce_baseline = sample_ce.detach().mean()
            advantage = -(
                sample_ce.detach()
                - ce_baseline
                + self.length_price
                * (valid_len - soft_len.detach())
                / self.max_latent_len
            )
            length_loss = -(advantage * log_prob).mean()
        else:
            length_loss = self.length_price * expected_len / self.max_latent_len

        reg_total, variance, covariance, norm = self.regularizer(z, valid_hard)

        pred_z, prior_stop_logits = self.prior(z, valid_hard)
        prior_mse = F.mse_loss(pred_z[valid_hard], z[valid_hard])
        prior_lengths = valid_hard.sum(dim=1)
        prior_last_idx = (prior_lengths - 1).clamp_min(0)
        prior_stop_target = torch.zeros_like(prior_stop_logits)
        prior_stop_target.scatter_(1, prior_last_idx.unsqueeze(1), 1.0)
        prior_stop_all = F.binary_cross_entropy_with_logits(
            prior_stop_logits, prior_stop_target, reduction="none"
        )
        prior_stop_loss = (
            prior_stop_all * valid_hard.to(torch.float32)
        ).sum() / valid_hard.sum().clamp_min(1)
        prior_loss = (
            self.prior_mse_weight * prior_mse + self.prior_stop_weight * prior_stop_loss
        )

        total = (
            loss
            + length_loss
            + reg_total
            + self.human_stop_weight * human_stop_loss
            + prior_loss
        )
        length_cost = self.length_price * expected_len.detach() / self.max_latent_len
        policy_value = (
            float(length_loss.detach())
            if self.training and self.sample_stop and torch.is_grad_enabled()
            else 0.0
        )
        reward_mean = -(
            float(sample_ce.detach().mean())
            + self.length_price * float(valid_len.mean()) / self.max_latent_len
        )
        self.last_reg_metrics = {
            "ce": float(loss.detach()),
            "length": float(length_cost),
            "policy": policy_value,
            "reward": reward_mean,
            "price": float(self.length_price),
            "human_stop": float(human_stop_loss.detach()),
            "prior_mse": float(prior_mse.detach()),
            "prior_stop": float(prior_stop_loss.detach()),
            "prior_total": float(prior_loss.detach()),
            "valid_len": float(valid_len.mean().detach()),
            "expected_len": float(expected_len.detach()),
            "stop": float(stop_prob.detach().mean()),
            "var": float(variance.detach()),
            "cov": float(covariance.detach()),
            "norm": float(norm.detach()),
            "total": float(total.detach()),
        }
        return logits, total

    @torch.no_grad()
    def encode_efficient(
        self, idx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回高效向量、停止概率与有效位置 mask，供评估使用。"""
        _, _, valid_hard, _, stop_prob, z = self._efficient_source(idx)
        return z, stop_prob, valid_hard

    @torch.no_grad()
    def decode_efficient(
        self,
        z: torch.Tensor,
        valid_mask: torch.Tensor,
        max_new_tokens: int | None = None,
        temperature: float = 0.0,
        stop_threshold: float = 0.5,
    ) -> torch.Tensor:
        """把任意高效向量序列解码为人类文本，遇到人类停止头即结束。"""
        B, L, _ = z.shape
        if L > self.max_latent_len:
            raise ValueError("高效序列长度超过 max_latent_len")
        stop_bias = self._mask_bias(valid_mask.to(torch.float32))
        positions = torch.arange(L, device=z.device)
        efficient_emb = self.efficient_norm(z) + self.efficient_position(
            positions
        ).unsqueeze(0).expand(B, -1, -1)
        raw_memory = self._run_encoder(efficient_emb, stop_bias)
        memory_z = valid_mask.to(z.dtype).unsqueeze(-1) * raw_memory
        steps = (
            self.max_data_len
            if max_new_tokens is None
            else min(max_new_tokens, self.max_data_len)
        )
        generated = torch.empty((B, 0), dtype=torch.long, device=z.device)
        finished = torch.zeros(B, dtype=torch.bool, device=z.device)
        for _ in range(steps):
            logits, stop_logits = self._human_outputs(memory_z, None, generated)
            next_logits = logits[:, -1, :]
            if temperature <= 0:
                next_token = next_logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            next_token = torch.where(
                finished.unsqueeze(1),
                torch.full_like(next_token, self.pad_id),
                next_token,
            )
            generated = torch.cat([generated, next_token], dim=1)
            finished = finished | (stop_logits[:, -1] >= stop_threshold)
            if bool(finished.all()):
                break
        return generated

    @torch.no_grad()
    def human_stop_metrics(
        self, idx: torch.Tensor, targets: torch.Tensor
    ) -> tuple[float, float]:
        """返回人类停止整体准确率与最后有效位置召回率。"""
        memory_z, stop_bias, _, _, _, _ = self._efficient_source(idx)
        _, stop_logits = self._human_outputs(memory_z, stop_bias, targets[:, :-1])
        valid = targets != self.pad_id
        lengths = valid.sum(dim=1)
        last_idx = (lengths - 1).clamp_min(0)
        target = torch.zeros_like(stop_logits)
        target.scatter_(1, last_idx.unsqueeze(1), 1.0)
        predicted = stop_logits >= 0
        correct = ((predicted == target.bool()) & valid).sum()
        overall = float(correct) / max(int(valid.sum()), 1)
        last_pred = predicted.gather(1, last_idx.unsqueeze(1)).squeeze(1)
        last_recall = float(last_pred.to(torch.float32).mean())
        return overall, last_recall

    @torch.no_grad()
    def reconstruct(
        self,
        idx: torch.Tensor,
        max_new_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> torch.Tensor:
        idx = idx[:, -self.max_data_len :]
        memory_z, stop_bias, _, _, _, _ = self._efficient_source(idx)
        B, T = idx.shape
        steps = T if max_new_tokens is None else min(max_new_tokens, T)
        steps = min(steps, self.max_data_len)
        generated = torch.empty((B, 0), dtype=torch.long, device=idx.device)
        for _ in range(steps):
            logits = self._human_logits(memory_z, stop_bias, generated)
            next_logits = logits[:, -1, :]
            if temperature <= 0:
                next_token = next_logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_token], dim=1)
        return generated

    def generate(
        self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0
    ) -> torch.Tensor:
        """兼容基类入口，返回自编码重建序列。"""
        return self.reconstruct(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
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
                X, Y = get_autoencode_batch(
                    data=data[split],
                    block_size=block_size_samples[k],
                    batch_size=batch_size,
                    pad_value=self.pad_id,
                )
                _, loss = self(X, Y)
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
        ce_accum = 0.0
        for _ in range(accum_steps):
            data_sample_len = random.randint(1, min(max_data_len, self.max_data_len))
            xb, yb = get_autoencode_batch(
                data=data,
                block_size=data_sample_len,
                batch_size=batch_size,
                pad_value=self.pad_id,
            )
            _, loss = self(xb, yb)
            assert loss is not None
            ce_accum += self.last_reg_metrics["ce"]
            (loss / accum_steps).backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()
        self._update_length_price(ce_accum / accum_steps)
        self.iter_n += 1
