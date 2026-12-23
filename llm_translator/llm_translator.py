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
        self._validate_config(
            n_embd=n_embd,
            head_nums=head_nums,
            max_latent_len=max_latent_len,
            max_data_len=max_data_len,
            stop_threshold=stop_threshold,
            length_price_min=length_price_min,
            length_price_max=length_price_max,
            price_lr=price_lr,
            ce_ema_beta=ce_ema_beta,
            prior_n_layer=prior_n_layer,
            prior_mse_weight=prior_mse_weight,
            prior_stop_weight=prior_stop_weight,
        )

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

    @staticmethod
    def _validate_config(
        *,
        n_embd: int,
        head_nums: int,
        max_latent_len: int,
        max_data_len: int,
        stop_threshold: float,
        length_price_min: float,
        length_price_max: float,
        price_lr: float,
        ce_ema_beta: float,
        prior_n_layer: int,
        prior_mse_weight: float,
        prior_stop_weight: float,
    ) -> None:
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
        stop_bias = self._mask_bias(valid_mask.to(torch.float32))
        positions = torch.arange(z.shape[1], device=z.device)
        efficient_emb = self.efficient_norm(z) + self.efficient_position(
            positions
        ).unsqueeze(0).expand(z.shape[0], -1, -1)
        raw_memory = self._run_encoder(efficient_emb, stop_bias)
        weight = valid_mask.to(z.dtype) if gate is None else gate
        return weight.unsqueeze(-1) * raw_memory

    def _efficient_source(
        self, idx: torch.Tensor
    ) -> tuple[
        torch.Tensor,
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
        memory_z = self._efficient_memory(z, valid_hard, gate)
        return memory_z, valid_hard, soft_len, stop_prob, z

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
        prefix_tokens: torch.Tensor,
    ) -> torch.Tensor:
        B = prefix_tokens.shape[0]
        queries = self._human_queries(prefix_tokens)
        prefix_valid = prefix_tokens != self.pad_id
        first_valid = torch.ones((B, 1), dtype=torch.bool, device=prefix_tokens.device)
        query_valid = torch.cat([first_valid, prefix_valid], dim=1)
        self_bias = self._mask_bias(query_valid)
        return self._run_decoder(memory_z, queries, self_bias, None)

    def _human_outputs(
        self,
        memory_z: torch.Tensor,
        prefix_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self._human_hidden(memory_z, prefix_tokens)
        logits = self.human_unembed(hidden)
        stop_logits = self.human_stop_head(hidden).squeeze(-1)
        return logits, stop_logits

    def _target_offset_func(self, block_size: int) -> int:
        """自编码目标与输入同起点。"""
        return 0

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        memory_z, valid_hard, soft_len, stop_prob, z = self._efficient_source(idx)
        target_ids = idx if targets is None else targets
        logits, human_stop_logits = self._human_outputs(memory_z, target_ids[:, :-1])
        if targets is None:
            return logits, None

        policy_active = self.training and self.sample_stop and torch.is_grad_enabled()
        total, self.last_reg_metrics = compute_losses(
            logits=logits,
            human_stop_logits=human_stop_logits,
            targets=targets,
            stop_prob=stop_prob,
            valid_hard=valid_hard,
            soft_len=soft_len,
            z=z,
            regularizer=self.regularizer,
            prior=self.prior,
            pad_id=self.pad_id,
            max_latent_len=self.max_latent_len,
            length_price=self.length_price,
            human_stop_weight=self.human_stop_weight,
            prior_mse_weight=self.prior_mse_weight,
            prior_stop_weight=self.prior_stop_weight,
            policy_active=policy_active,
        )
        return logits, total

    @torch.no_grad()
    def encode_efficient(
        self, idx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回高效向量、停止概率与有效位置 mask，供评估使用。"""
        _, valid_hard, _, stop_prob, z = self._efficient_source(idx)
        return z, stop_prob, valid_hard

    def _decode_generated(
        self,
        memory_z: torch.Tensor,
        steps: int,
        temperature: float,
        stop_threshold: float | None = None,
    ) -> torch.Tensor:
        return decode_autoregressive(
            steps=steps,
            batch_size=memory_z.shape[0],
            device=memory_z.device,
            temperature=temperature,
            next_outputs=lambda generated: self._human_outputs(memory_z, generated),
            stop_threshold=stop_threshold,
            pad_id=self.pad_id if stop_threshold is not None else None,
        )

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
            stop_threshold=stop_threshold,
        )

    @torch.no_grad()
    def human_stop_metrics(
        self, idx: torch.Tensor, targets: torch.Tensor
    ) -> tuple[float, float]:
        """返回人类停止整体准确率与最后有效位置召回率。"""
        memory_z, _, _, _, _ = self._efficient_source(idx)
        _, stop_logits = self._human_outputs(memory_z, targets[:, :-1])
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
        memory_z, _, _, _, _ = self._efficient_source(idx)
        T = idx.shape[1]
        steps = T if max_new_tokens is None else min(max_new_tokens, T)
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
