from typing import cast

import torch
from torch import nn

from shared import module
from shared.data import CharacterMapper

from .decoder import decode_autoregressive
from .losses import compute_losses
from .prior import EfficientPrior
from .regularizer import EfficientVectorRegularizer
from .training import TranslatorTrainingMixin


class LLMTranslatorModel(TranslatorTrainingMixin):
    """共享主干的连续向量自编码器，联合训练高效向量先验。

    方向由输入模态、查询模态、位置表和固定输出头表达；高效头服务第一阶段，
    自然语言头服务第二阶段；先验与解码器共享编码器学习到的高效向量。
    人类语言嵌入与共享主干使用 ``n_embd`` 维度，高效向量使用 ``latent_dim`` 维度。
    """

    def __init__(
        self,
        vocab_map: CharacterMapper,
        n_embd: int,
        latent_dim: int,
        head_nums: int,
        n_layer_encode: int,
        n_layer_decode: int,
        max_latent_len: int,
        max_data_len: int,
        stop_threshold: float = 0.5,
        length_price: float = 0.5,
        latent_variance_weight: float = 0.1,
        latent_covariance_weight: float = 0.01,
        latent_norm_weight: float = 0.0,
        variance_target: float = 0.2,
        eos_weight: float = 1.0,
        prior_n_layer: int = 4,
        prior_mse_weight: float = 0.1,
        prior_stop_weight: float = 0.1,
        sample_stop: bool = True,
    ):
        super().__init__(
            vocab_map=vocab_map,
            out_nums=max_data_len,  # 自编码目标长度上限，兼容基类接口
        )
        self._validate_config(
            n_embd=n_embd,
            latent_dim=latent_dim,
            head_nums=head_nums,
            max_latent_len=max_latent_len,
            max_data_len=max_data_len,
            stop_threshold=stop_threshold,
            length_price=length_price,
            eos_weight=eos_weight,
            prior_n_layer=prior_n_layer,
            prior_mse_weight=prior_mse_weight,
            prior_stop_weight=prior_stop_weight,
        )

        self.n_embd: int = n_embd
        self.latent_dim: int = latent_dim
        self.max_latent_len: int = max_latent_len
        self.max_data_len: int = max_data_len
        self.stop_threshold: float = stop_threshold
        self.length_price: float = length_price
        self.eos_weight: float = eos_weight
        self.prior_mse_weight: float = prior_mse_weight
        self.prior_stop_weight: float = prior_stop_weight
        self.sample_stop: bool = sample_stop
        self.pad_id: int = vocab_map.stoi[vocab_map.pad_token]
        self.eos_id: int = vocab_map.stoi[vocab_map.eos_token]
        self.last_loss_metrics: dict[str, float | torch.Tensor] = {}
        self.last_loss_terms: dict[str, torch.Tensor] = {}
        self.last_train_metrics: dict[str, float | torch.Tensor] = {}

        self.human_embedding: nn.Embedding = nn.Embedding(
            vocab_map.max_vocab_size, n_embd
        )
        self.human_source_position: nn.Embedding = nn.Embedding(max_data_len, n_embd)
        self.human_target_position: nn.Embedding = nn.Embedding(max_data_len, n_embd)
        self.efficient_position: nn.Embedding = nn.Embedding(max_latent_len, latent_dim)
        self.efficient_norm: nn.LayerNorm = nn.LayerNorm(latent_dim)
        self.efficient_to_human: nn.Linear = nn.Linear(latent_dim, n_embd, bias=False)
        self.latent_proj: nn.Linear = nn.Linear(n_embd, latent_dim, bias=False)
        self.latent_norm: nn.LayerNorm = nn.LayerNorm(latent_dim)
        self.latent_query_proj: nn.Linear = nn.Linear(latent_dim, n_embd, bias=False)
        self.stop_head: nn.Linear = nn.Linear(latent_dim, 1)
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
        self.prior: EfficientPrior = EfficientPrior(
            n_embd=latent_dim,
            head_nums=head_nums,
            n_layer=prior_n_layer,
            max_latent_len=max_latent_len,
        )

    @staticmethod
    def _validate_config(
        *,
        n_embd: int,
        latent_dim: int,
        head_nums: int,
        max_latent_len: int,
        max_data_len: int,
        stop_threshold: float,
        length_price: float,
        eos_weight: float,
        prior_n_layer: int,
        prior_mse_weight: float,
        prior_stop_weight: float,
    ) -> None:
        if n_embd % head_nums != 0:
            raise ValueError("n_embd 必须能被 head_nums 整除")
        if latent_dim % head_nums != 0:
            raise ValueError("latent_dim 必须能被 head_nums 整除")
        if max_latent_len < 1 or max_data_len < 2:
            raise ValueError("max_latent_len 必须大于 0，max_data_len 必须大于 1")
        if not 0.0 < stop_threshold < 1.0:
            raise ValueError("stop_threshold 必须在 0 与 1 之间")
        if length_price < 0.0:
            raise ValueError("length_price 不能为负")
        if prior_n_layer < 1:
            raise ValueError("prior_n_layer 必须大于 0")
        if prior_mse_weight < 0.0 or prior_stop_weight < 0.0 or eos_weight < 0.0:
            raise ValueError("prior 与 EOS 损失权重不能为负")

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
        if valid.dtype != torch.bool:
            return (1.0 - valid.to(torch.float32)).unsqueeze(1).unsqueeze(1) * neg
        bias = torch.zeros(valid.shape, dtype=torch.float32, device=valid.device)
        bias.masked_fill_(~valid, neg)
        return bias.unsqueeze(1).unsqueeze(1)

    def _length_gates(
        self, stop_logits: torch.Tensor, sample: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回前缀保留门、期望保留个数与按位置对齐的 stop-after 概率。

        ``stop_logits[:, t]`` 表示保留 ``z_t`` 之后的停止概率
        ``h_t = P(K=t+1 | z_{<t+1})``；位置 0 始终保留，因此对齐后的
        ``stop_prob[:, t]``（``t >= 1``）对应 ``h_{t-1}``，即是否在保留
        ``z_{t-1}`` 后、生成 ``z_t`` 前停止。最大长度 ``L`` 作为 survival 事件。

        前缀存活软概率为 ``soft_prefix = cumprod(1 - stop_prob)``，
        期望保留个数 ``soft_len = soft_prefix.sum(dim=1)``。
        训练时采用硬前缀前向、软前缀反向的 straight-through 门控：
        ``gate = hard_prefix + soft_prefix - soft_prefix.detach()``，
        使重建 CE 与长度项都能沿前缀累计概率更新停止 logits。
        ``sample=True`` 时硬前缀由逐位置 Bernoulli 保留动作采样，否则按
        ``stop_threshold`` 确定性截断；评估阶段直接使用硬前缀。
        """
        hazard = torch.sigmoid(stop_logits)
        first = torch.zeros_like(hazard[:, :1])
        # stop-after: stop_logits[:, t] 是保留 z_t 后的 hazard，右移一位
        # 到是否保留 z_{t+1} 的决策位置；h_{L-1} 不使用（K=L 为 survival）。
        stop_prob = torch.cat([first, hazard[:, :-1]], dim=1)

        keep_prob = 1.0 - stop_prob
        soft_prefix = torch.cumprod(keep_prob, dim=1)
        soft_len = soft_prefix.sum(dim=1)
        if sample and torch.is_grad_enabled():
            keep_actions = (torch.rand_like(keep_prob) < keep_prob).to(keep_prob.dtype)
            hard_prefix = torch.cumprod(keep_actions, dim=1)
        else:
            keep_hard = (stop_prob < self.stop_threshold).to(keep_prob.dtype)
            hard_prefix = torch.cumprod(keep_hard, dim=1)
        if torch.is_grad_enabled():
            # 硬前向保持训练/推理一致，软反向传播前缀累计乘积的梯度
            gate = hard_prefix + (soft_prefix - soft_prefix.detach())
        else:
            gate = hard_prefix
        return gate, soft_len, stop_prob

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

    def _efficient_memory(
        self,
        z: torch.Tensor,
        valid_mask: torch.Tensor,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """把高效向量编码为供人类解码器交叉注意的记忆，无效位置清零。"""
        stop_bias = self._mask_bias(valid_mask)
        positions = torch.arange(z.shape[1], device=z.device)
        efficient_emb = self.efficient_to_human(
            self.efficient_norm(z)
            + self.efficient_position(positions).unsqueeze(0).expand(z.shape[0], -1, -1)
        )
        raw_memory = self._run_encoder(efficient_emb, stop_bias)
        weight = valid_mask.to(z.dtype) if gate is None else gate
        return weight.unsqueeze(-1) * raw_memory

    def _efficient_source(
        self, idx: torch.Tensor, has_padding: bool = True
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """第一段生成高效向量，第二段源编码后返回记忆与停止掩码。

        ``has_padding=False`` 时输入不含 PAD，跳过源掩码以走 SDPA 无掩码快速路径。
        """
        B, T = idx.shape
        if T > self.max_data_len:
            raise ValueError("输入长度超过 max_data_len")
        source_bias = self._mask_bias(idx != self.pad_id) if has_padding else None
        positions = torch.arange(T, device=idx.device)
        human_emb = self.human_embedding(idx) + self.human_source_position(
            positions
        ).unsqueeze(0)
        memory_x = self._run_encoder(human_emb, source_bias)

        latent_positions = torch.arange(self.max_latent_len, device=idx.device)
        latent_queries = (
            self.latent_query_proj(self.efficient_position(latent_positions))
            .unsqueeze(0)
            .expand(B, -1, -1)
        )
        latent_hidden = self._run_decoder(memory_x, latent_queries, None, source_bias)
        z = self.latent_norm(self.latent_proj(latent_hidden))
        # 停止头输出 stop-after hazard：读取 z_t 后决定是否继续保留 z_{t+1}；
        # 门控采用硬前向/软反向的 straight-through，重建 CE 与长度项均可微
        stop_logits = self.stop_head(z).squeeze(-1)
        gate, soft_len, stop_prob = self._length_gates(
            stop_logits, sample=self.training and self.sample_stop
        )
        valid_hard = gate > 0.5

        # 注意力掩码用硬前缀门屏蔽 encoder 内部对无效位置的访问；门控只乘在
        # encoder 输出上，前向把无效位置记忆清零，反向经 straight-through
        # 将 CE 梯度传回 soft_prefix / stop_prob。
        memory_z = self._efficient_memory(z, valid_hard, gate)
        return memory_z, valid_hard, soft_len, stop_prob, z

    def _human_queries(self, prefix_tokens: torch.Tensor) -> torch.Tensor:
        B = prefix_tokens.shape[0]
        prefix_len = prefix_tokens.shape[1]
        start = (
            (self.start_embedding + self.human_target_position.weight[0])
            .view(1, 1, -1)
            .expand(B, 1, -1)
        )
        if prefix_len == 0:
            return start

        positions = torch.arange(prefix_len + 1, device=prefix_tokens.device)
        previous = self.human_embedding(prefix_tokens) + self.human_target_position(
            positions[1:]
        ).unsqueeze(0)
        return torch.cat([start, previous], dim=1)

    def _human_hidden(
        self,
        memory_z: torch.Tensor,
        prefix_tokens: torch.Tensor,
        has_padding: bool = True,
    ) -> torch.Tensor:
        B = prefix_tokens.shape[0]
        queries = self._human_queries(prefix_tokens)
        if has_padding:
            prefix_valid = prefix_tokens != self.pad_id
            first_valid = torch.ones(
                (B, 1), dtype=torch.bool, device=prefix_tokens.device
            )
            query_valid = torch.cat([first_valid, prefix_valid], dim=1)
            self_bias = self._mask_bias(query_valid)
        else:
            self_bias = None
        return self._run_decoder(memory_z, queries, self_bias, None)

    def _human_outputs(
        self,
        memory_z: torch.Tensor,
        prefix_tokens: torch.Tensor,
        has_padding: bool = True,
    ) -> torch.Tensor:
        hidden = self._human_hidden(memory_z, prefix_tokens, has_padding)
        return self.human_unembed(hidden)

    def _target_offset_func(self, block_size: int) -> int:
        """自编码目标与输入同起点。"""
        return 0

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        has_padding: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        memory_z, valid_hard, soft_len, stop_prob, z = self._efficient_source(
            idx, has_padding
        )
        if targets is not None and targets.shape[1] > self.max_data_len:
            raise ValueError("目标长度超过 max_data_len")
        target_ids = idx if targets is None else targets
        logits = self._human_outputs(memory_z, target_ids[:, :-1], has_padding)
        if targets is None:
            return logits, None

        total, self.last_loss_metrics, self.last_loss_terms = compute_losses(
            logits=logits,
            targets=targets,
            stop_prob=stop_prob,
            valid_hard=valid_hard,
            soft_len=soft_len,
            z=z,
            regularizer=self.regularizer,
            prior=self.prior,
            pad_id=self.pad_id,
            eos_id=self.eos_id,
            eos_weight=self.eos_weight,
            max_latent_len=self.max_latent_len,
            length_price=self._effective_length_price(),
            prior_mse_weight=self.prior_mse_weight,
            prior_stop_weight=self.prior_stop_weight,
        )
        return logits, total

    @torch.no_grad()
    def encode_efficient(
        self, idx: torch.Tensor, has_padding: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回高效向量、停止概率与有效位置 mask，供评估使用。"""
        _, valid_hard, _, stop_prob, z = self._efficient_source(idx, has_padding)
        return z, stop_prob, valid_hard

    def _decode_generated(
        self,
        memory_z: torch.Tensor,
        steps: int,
        temperature: float,
        stop_on_eos: bool = True,
    ) -> torch.Tensor:
        """带 KV cache 的逐位置解码，逐步只计算当前新位置。"""
        batch_size = memory_z.shape[0]
        device = memory_z.device
        steps = min(steps, self.max_data_len)
        decoder_blocks = cast(list[module.Block_Decoder], list(self.decoder_blocks))
        cross_kvs = [block.cross_sa.project_kv(memory_z) for block in decoder_blocks]
        self_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(
            decoder_blocks
        )
        valid_buf = torch.ones((batch_size, steps), dtype=torch.bool, device=device)

        def step_outputs(t: int, prev_token: torch.Tensor | None) -> torch.Tensor:
            if prev_token is None:
                query = (
                    (self.start_embedding + self.human_target_position.weight[0])
                    .view(1, 1, -1)
                    .expand(batch_size, 1, -1)
                )
            else:
                is_eos = prev_token == self.eos_id
                is_pad = prev_token == self.pad_id
                valid_buf[:, t : t + 1] = ~(is_eos | is_pad)
                query = (
                    self.human_embedding(prev_token[:, 0])
                    + self.human_target_position.weight[t]
                ).unsqueeze(1)
            self_bias = self._mask_bias(valid_buf[:, : t + 1])
            hidden = query
            for index, block in enumerate(decoder_blocks):
                hidden, self_kvs[index] = block.forward_step(
                    hidden,
                    self_kvs[index],
                    cross_kvs[index],
                    self_attn_mask=self_bias,
                )
            return self.human_unembed(hidden).squeeze(1)

        return decode_autoregressive(
            steps=steps,
            batch_size=batch_size,
            device=device,
            temperature=temperature,
            step_outputs=step_outputs,
            eos_id=self.eos_id if stop_on_eos else None,
            pad_id=self.pad_id if stop_on_eos else None,
        )

    @torch.no_grad()
    def decode_efficient(
        self,
        z: torch.Tensor,
        valid_mask: torch.Tensor,
        max_new_tokens: int | None = None,
        temperature: float = 0.0,
        stop_on_eos: bool = True,
    ) -> torch.Tensor:
        """把任意高效向量序列解码为人类文本，遇到 EOS 即结束。"""
        if z.shape[1] > self.max_latent_len:
            raise ValueError("高效序列长度超过 max_latent_len")
        memory_z = self._efficient_memory(z, valid_mask)
        steps = (
            self.max_data_len
            if max_new_tokens is None
            else min(max_new_tokens, self.max_data_len)
        )
        return self._decode_generated(
            memory_z,
            steps=steps,
            temperature=temperature,
            stop_on_eos=stop_on_eos,
        )

    @torch.no_grad()
    def eval_reconstruction(
        self, idx: torch.Tensor, targets: torch.Tensor, has_padding: bool = True
    ) -> tuple[torch.Tensor, float, float]:
        """评估用一次前向返回 logits 与 EOS 指标，避免重复编码。"""
        memory_z, _, _, _, _ = self._efficient_source(idx, has_padding)
        logits = self._human_outputs(memory_z, targets[:, :-1], has_padding)
        valid = targets != self.pad_id
        target_eos = targets == self.eos_id
        predicted_eos = logits.argmax(dim=-1) == self.eos_id
        correct = ((predicted_eos == target_eos) & valid).sum()
        overall = float(correct) / max(int(valid.sum()), 1)
        last_pred = predicted_eos[:, -1].to(torch.float32).mean()
        last_recall = float(last_pred)
        return logits, overall, last_recall

    @torch.no_grad()
    def reconstruct(
        self,
        idx: torch.Tensor,
        max_new_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> torch.Tensor:
        max_content_len = self.max_data_len - 1
        idx = idx[:, -max_content_len:]
        memory_z, _, _, _, _ = self._efficient_source(idx)
        T = idx.shape[1]
        steps = T + 1 if max_new_tokens is None else max_new_tokens
        steps = min(steps, self.max_data_len)
        return self._decode_generated(
            memory_z,
            steps=steps,
            temperature=temperature,
        )

    def generate(
        self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0
    ) -> torch.Tensor:
        """兼容基类入口，返回自编码重建序列。"""
        return self.reconstruct(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
