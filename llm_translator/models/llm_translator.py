import math
from typing import cast

import torch
from torch import nn
from torch.nn import functional as F

from shared import module
from shared.data import CharacterMapper

from ..decoder import decode_autoregressive
from ..training import TranslatorTrainingMixin, compute_losses
from .prior import LOGVAR_MAX, LOGVAR_MIN, EfficientPrior
from .regularizer import EfficientVectorRegularizer


class LLMTranslatorModel(TranslatorTrainingMixin):
    """变分自编码器（VAE），联合训练高效向量序列的高斯先验。

    人类语言侧（嵌入、源编码器、人类解码器）使用 ``n_embd`` 维度；
    高效向量与潜向量提取解码器使用 ``latent_dim`` 维度，两侧之间不做维度投影。
    潜向量提取解码器输出经 ``latent_output_projection`` 与无仿射参数的 ``latent_norm``
    得到后验均值 ``posterior_mean``，再由 ``latent_logvar_projection`` 得到
    后验对数方差 ``posterior_logvar``；训练时以重参数化
    ``z = posterior_mean + exp(0.5 * posterior_logvar) * eps`` 采样，
    评估时使用确定性均值 ``posterior_mean``。
    两侧解码器末尾各接一个同维线性映射（``latent_output_projection`` 与
    ``human_output_projection``），再分别经 ``latent_norm`` 与 ``human_norm``
    归一化得到最终向量。
    潜查询直接取 ``efficient_position``，人类解码器交叉注意力直接读取 ``z``。
    ``head_dim`` 与 ``latent_head_dim`` 显式指定两侧每头维度，不从隐层宽度派生；
    ``latent_head_dim`` 缺省时与 ``head_dim`` 相同。``num_q_heads`` 为 query 头数，
    ``num_kv_heads`` 为 key/value 头数，二者缺省时相等以退化为标准 MHA。
    潜侧 ``latent_norm`` 不启用仿射参数，避免重建 CE 持续放大其缩放系数。
    """

    def __init__(
        self,
        vocab_map: CharacterMapper,
        n_embd: int,
        latent_dim: int,
        num_q_heads: int,
        num_kv_heads: int | None,
        head_dim: int,
        n_layer_encode: int,
        n_layer_decode: int,
        max_latent_len: int,
        max_data_len: int,
        stop_threshold: float = 0.5,
        length_price: float = 0.5,
        latent_variance_weight: float = 0.5,
        latent_covariance_weight: float = 0.5,
        latent_mean_weight: float = 0.2,
        latent_norm_weight: float = 0.0,
        variance_target: float = 0.5,
        eos_weight: float = 1.0,
        prior_n_layer: int = 4,
        prior_kl_weight: float = 0.1,
        prob_mask_strength: float = 1.0,
        latent_head_dim: int | None = None,
        latent_position_variance_weight: float = 0.0,
    ):
        super().__init__(
            vocab_map=vocab_map,
            out_nums=max_data_len,  # 自编码目标长度上限，兼容基类接口
        )
        resolved_num_kv_heads = (
            num_q_heads if num_kv_heads is None else num_kv_heads
        )
        resolved_latent_head_dim = (
            head_dim if latent_head_dim is None else latent_head_dim
        )
        self._validate_config(
            n_embd=n_embd,
            latent_dim=latent_dim,
            num_q_heads=num_q_heads,
            num_kv_heads=resolved_num_kv_heads,
            head_dim=head_dim,
            latent_head_dim=resolved_latent_head_dim,
            max_latent_len=max_latent_len,
            max_data_len=max_data_len,
            stop_threshold=stop_threshold,
            length_price=length_price,
            eos_weight=eos_weight,
            prior_n_layer=prior_n_layer,
            prior_kl_weight=prior_kl_weight,
        )
        if prob_mask_strength < 0.0:
            raise ValueError("prob_mask_strength 不能为负")
        if latent_position_variance_weight < 0.0:
            raise ValueError("latent_position_variance_weight 不能为负")

        self.n_embd: int = n_embd
        self.latent_dim: int = latent_dim
        self.num_q_heads: int = num_q_heads
        self.num_kv_heads: int = resolved_num_kv_heads
        self.head_dim: int = head_dim
        self.latent_head_dim: int = resolved_latent_head_dim
        self.max_latent_len: int = max_latent_len
        self.max_data_len: int = max_data_len
        self.stop_threshold: float = stop_threshold
        self.length_price: float = length_price
        self.prob_mask_strength: float = prob_mask_strength
        self.eos_weight: float = eos_weight
        self.prior_kl_weight: float = prior_kl_weight
        # 停止头内容特征与显式位置偏置；停止监督权重/搜索参数由训练脚本设置
        self.stop_content_features: int = 2
        self.stop_loss_weight: float = 0.0
        self.stop_sufficiency_lambda: float = 0.1
        self.stop_sufficiency_lambda_warmup_iters: int = 0
        self.stop_sufficiency_temperature: float = 0.05
        self.stop_sufficiency_interval: int = 4
        self.stop_sufficiency_samples: int = 8
        self._stop_probe_pending: bool = False
        self._stop_probe_scale: float = 1.0
        self._last_stop_probe_metrics: dict[str, float | torch.Tensor] = {}
        self._last_stop_ce_curve: dict[int, float] = {}
        self._last_stop_ce_tail_gain: float = 0.0
        self._last_stop_local_k: torch.Tensor | None = None
        self._last_stop_local_ce: torch.Tensor | None = None
        self._last_stop_local_delta_minus: torch.Tensor | None = None
        self._last_stop_local_delta_plus: torch.Tensor | None = None
        # 训练期随机前缀截断概率（0 表示关闭）
        self.prefix_truncation_prob: float = 0.0
        self.pad_id: int = vocab_map.stoi[vocab_map.pad_token]
        self.eos_id: int = vocab_map.stoi[vocab_map.eos_token]
        self.last_loss_metrics: dict[str, float | torch.Tensor] = {}
        self.last_loss_terms: dict[str, torch.Tensor] = {}
        self.last_train_metrics: dict[str, float | torch.Tensor] = {}
        self.last_grad_metrics: dict[str, float] = {}
        self.last_grad_step: int | None = None

        self.human_embedding: nn.Embedding = nn.Embedding(
            vocab_map.max_vocab_size, n_embd
        )
        self.human_source_position: nn.Embedding = nn.Embedding(max_data_len, n_embd)
        self.human_target_position: nn.Embedding = nn.Embedding(max_data_len, n_embd)
        self.efficient_position: nn.Embedding = nn.Embedding(max_latent_len, latent_dim)
        self.latent_output_projection: nn.Linear = nn.Linear(
            latent_dim, latent_dim, bias=False
        )
        # 不使用仿射参数的 LayerNorm：仿射缩放 γ 会被重建 CE 持续放大，
        # 导致潜向量尺度与解码器残差流失控；无仿射归一化把后验均值尺度
        # 固定在单位方差量级，从结构上杜绝潜尺度漂移
        self.latent_norm: nn.LayerNorm = nn.LayerNorm(
            latent_dim, elementwise_affine=False
        )
        self.latent_logvar_projection: nn.Linear = nn.Linear(
            latent_dim, latent_dim, bias=True
        )
        self.stop_norm: nn.LayerNorm = nn.LayerNorm(latent_dim)
        self.stop_head: nn.Linear = nn.Linear(latent_dim, 1)
        # 内容充分性特征（后验 logvar 均值、隐状态对数范数）的线性读数，
        # 零初始化使旧 checkpoint 兼容且训练初期不扰动既有停止头
        self.stop_content_head: nn.Linear = nn.Linear(
            self.stop_content_features, 1, bias=False
        )
        # 显式位置偏置：把固定位置模板从内容通路中剥离，便于监控内容方差
        self.stop_position_bias: nn.Parameter = nn.Parameter(
            torch.zeros(max_latent_len)
        )
        self.human_output_projection: nn.Linear = nn.Linear(
            n_embd, n_embd, bias=False
        )
        self.human_norm: nn.LayerNorm = nn.LayerNorm(n_embd)
        self.human_unembed: nn.Linear = nn.Linear(
            n_embd, vocab_map.max_vocab_size, bias=False
        )
        self.start_embedding: nn.Parameter = nn.Parameter(torch.empty(n_embd))

        # 人类语言侧每头维度为 head_dim，潜向量侧为 latent_head_dim
        self.encoder_blocks: nn.ModuleList = nn.ModuleList(
            [
                module.BidirectionalAttentionBlock(
                    n_embd=n_embd,
                    num_q_heads=num_q_heads,
                    num_kv_heads=resolved_num_kv_heads,
                    head_dim=head_dim,
                )
                for _ in range(n_layer_encode)
            ]
        )
        # 潜向量提取解码器工作在 latent_dim，交叉注意力读取 n_embd 的 memory_x
        self.latent_decoder_blocks: nn.ModuleList = nn.ModuleList(
            [
                module.DecoderBlock(
                    n_embd=latent_dim,
                    num_q_heads=num_q_heads,
                    num_kv_heads=resolved_num_kv_heads,
                    head_dim=resolved_latent_head_dim,
                    memory_dim=n_embd,
                )
                for _ in range(n_layer_decode)
            ]
        )
        # 人类解码器工作在 n_embd，交叉注意力直接读取 latent_dim 的 z
        self.decoder_blocks: nn.ModuleList = nn.ModuleList(
            [
                module.DecoderBlock(
                    n_embd=n_embd,
                    num_q_heads=num_q_heads,
                    num_kv_heads=resolved_num_kv_heads,
                    head_dim=head_dim,
                    memory_dim=latent_dim,
                )
                for _ in range(n_layer_decode)
            ]
        )
        self.regularizer: EfficientVectorRegularizer = EfficientVectorRegularizer(
            variance_weight=latent_variance_weight,
            covariance_weight=latent_covariance_weight,
            norm_weight=latent_norm_weight,
            variance_target=variance_target,
            mean_weight=latent_mean_weight,
            position_variance_weight=latent_position_variance_weight,
        )

        self.apply(self._init_weights)
        nn.init.normal_(self.start_embedding, mean=0.0, std=0.02)
        self.human_unembed.weight = self.human_embedding.weight
        # 初始停止概率很低，使 soft_prefix 接近 1、高效前缀接近全长，
        # 再由重建 CE 与长度价格决定收缩
        nn.init.constant_(self.stop_head.bias, -5.0)
        nn.init.zeros_(self.stop_content_head.weight)
        # 初始后验方差较小，避免重参数化噪声淹没初始潜向量信号
        nn.init.normal_(self.latent_logvar_projection.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.latent_logvar_projection.bias, -3.0)
        self.prior: EfficientPrior = EfficientPrior(
            n_embd=latent_dim,
            num_q_heads=num_q_heads,
            num_kv_heads=resolved_num_kv_heads,
            head_dim=resolved_latent_head_dim,
            n_layer=prior_n_layer,
            max_latent_len=max_latent_len,
        )

    @staticmethod
    def _validate_config(
        *,
        n_embd: int,
        latent_dim: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        latent_head_dim: int,
        max_latent_len: int,
        max_data_len: int,
        stop_threshold: float,
        length_price: float,
        eos_weight: float,
        prior_n_layer: int,
        prior_kl_weight: float,
    ) -> None:
        if num_q_heads < 1 or num_kv_heads < 1 or head_dim < 1 or latent_head_dim < 1:
            raise ValueError(
                "num_q_heads、num_kv_heads、head_dim 与 latent_head_dim 必须大于 0"
            )
        if num_q_heads % num_kv_heads != 0:
            raise ValueError("num_q_heads 必须能被 num_kv_heads 整除")
        if max_latent_len < 1 or max_data_len < 2:
            raise ValueError("max_latent_len 必须大于 0，max_data_len 必须大于 1")
        if not 0.0 < stop_threshold < 1.0:
            raise ValueError("stop_threshold 必须在 0 与 1 之间")
        if length_price < 0.0:
            raise ValueError("length_price 不能为负")
        if prior_n_layer < 1:
            raise ValueError("prior_n_layer 必须大于 0")
        if prior_kl_weight < 0.0 or eos_weight < 0.0:
            raise ValueError("prior KL 与 EOS 损失权重不能为负")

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

    def _run_encoder(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for block in self.encoder_blocks:
            x = block(x, attn_mask=attn_mask)
        return x

    def _run_decoder(
        self,
        blocks: nn.ModuleList,
        memory: torch.Tensor,
        queries: torch.Tensor,
        self_key_mask: torch.Tensor | None = None,
        cross_key_mask: torch.Tensor | None = None,
        self_key_mask_strength: float = 1.0,
        cross_key_mask_strength: float = 1.0,
        cross_attn_mask: torch.Tensor | None = None,
        cross_value_gate: torch.Tensor | None = None,
        cross_soft_key_log_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for block in blocks:
            queries = block(
                memory,
                queries,
                cross_attn_mask=cross_attn_mask,
                self_key_mask=self_key_mask,
                cross_key_mask=cross_key_mask,
                self_key_mask_strength=self_key_mask_strength,
                cross_key_mask_strength=cross_key_mask_strength,
                cross_value_gate=cross_value_gate,
                cross_soft_key_log_mask=cross_soft_key_log_mask,
            )
        return queries

    @staticmethod
    def _resolve_cross_mask(
        cross_mask: torch.Tensor | None,
        strength: float = 1.0,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """把布尔交叉掩码转换为 SDPA 原生掩码；浮点概率掩码转为值门控。

        该接口保留给评估/缓存路径及兼容调用方。训练前向使用硬前缀掩码真正
        截断交叉注意力，反向经软路径向停止头回传 CE 梯度。
        """
        if cross_mask is None:
            return None, None
        if cross_mask.dtype == torch.bool:
            return module.key_mask_to_attn_mask(cross_mask), None
        return None, module.probability_gate(cross_mask, strength)

    def _effective_stop_lambda(self) -> float:
        """当前训练步的长度惩罚系数；warmup_iters>0 时从 0 线性升到目标值。"""
        warmup = int(self.stop_sufficiency_lambda_warmup_iters)
        if warmup <= 0 or not self.training:
            return self.stop_sufficiency_lambda
        progress = min(1.0, self.iter_n / warmup)
        return self.stop_sufficiency_lambda * progress

    @staticmethod
    def _hard_prefix_mask(
        log_prefix: torch.Tensor,
        threshold: float,
    ) -> torch.Tensor:
        """由对数存活概率得到单调硬前缀布尔掩码。"""
        hard = log_prefix > math.log(threshold)
        # 位置 0 必须保留，即使阈值异常也保持前缀非空
        hard[:, 0] = True
        return hard

    def _compute_stop_local_marginals(
        self,
        posterior_mean: torch.Tensor,
        targets: torch.Tensor,
        valid_hard: torch.Tensor,
        *,
        has_padding: bool,
        right_padding: bool,
        max_samples: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """在当前硬前缀长度附近做局部三点探针。

        对每条探针样本取当前硬前缀长度 ``k``，只解码教师强制下的三个相邻
        前缀 ``k-1``、``k``、``k+1``，返回
        ``(k, ce_current, delta_minus, delta_plus)``：

        - ``ce_current = C(k)``；
        - ``delta_minus = C(k-1) - C(k)``：砍掉最后一位的 CE 增量；
        - ``delta_plus = C(k) - C(k+1)``：多留一位的 CE 收益。

        整个过程 ``no_grad``，仅生成局部边界的目标系数，不做全位置枚举。
        """
        with torch.no_grad():
            batch = posterior_mean.shape[0]
            n = batch if max_samples is None else min(max_samples, batch)
            pm = posterior_mean[:n].detach()
            y = targets[:n]
            valid = y != self.pad_id
            counts = valid.sum(dim=1).clamp_min(1)
            max_len = self.max_latent_len
            k = valid_hard[:n].sum(dim=1).to(torch.long).clamp(1, max_len)
            k_prev = (k - 1).clamp(min=1)
            k_next = (k + 1).clamp(max=max_len)
            positions = torch.arange(max_len, device=pm.device).unsqueeze(0)

            def ce_at(lengths: torch.Tensor) -> torch.Tensor:
                mask = positions < lengths.unsqueeze(1)
                logits = self._human_outputs(
                    pm,
                    y[:, :-1],
                    has_padding,
                    cross_attn_mask=module.key_mask_to_attn_mask(mask),
                    right_padding=right_padding,
                )
                token_ce = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    y.reshape(-1),
                    ignore_index=self.pad_id,
                    reduction="none",
                ).view_as(y)
                return (token_ce * valid).sum(dim=1) / counts

            ce_current = ce_at(k)
            ce_prev = ce_at(k_prev)
            ce_next = ce_at(k_next)
            delta_minus = ce_prev - ce_current
            delta_plus = ce_current - ce_next
            return k, ce_current, delta_minus, delta_plus

    def _compute_stop_sufficiency_curve(
        self,
        posterior_mean: torch.Tensor,
        targets: torch.Tensor,
        *,
        has_padding: bool,
        right_padding: bool,
        max_samples: int | None = None,
    ) -> torch.Tensor:
        """用教师强制前缀掩码计算全位置 k=1..L 的逐样本 token CE 曲线。

        对每个 k 仅保留前 ``k`` 个有效潜位置，返回 shape ``(n, L)`` 的逐样本
        平均 token CE（第 k-1 列对应 k）。整个过程 ``no_grad``；训练探针使用
        局部三点估计（``_compute_stop_local_marginals``），本方法保留给离线
        评估与验收指标（完整 CE(k) 曲线与 tail gain），不参与训练循环。
        """
        with torch.no_grad():
            batch = posterior_mean.shape[0]
            n = batch if max_samples is None else min(max_samples, batch)
            pm = posterior_mean[:n].detach()
            y = targets[:n]
            valid = y != self.pad_id
            counts = valid.sum(dim=1).clamp_min(1)
            max_len = self.max_latent_len
            ce_list: list[torch.Tensor] = []
            for k in range(1, max_len + 1):
                mask = torch.zeros(
                    (n, max_len), dtype=torch.bool, device=pm.device
                )
                mask[:, :k] = True
                logits = self._human_outputs(
                    pm,
                    y[:, :-1],
                    has_padding,
                    cross_attn_mask=module.key_mask_to_attn_mask(mask),
                    right_padding=right_padding,
                )
                token_ce = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    y.reshape(-1),
                    ignore_index=self.pad_id,
                    reduction="none",
                ).view_as(y)
                ce_list.append((token_ce * valid).sum(dim=1) / counts)
            ce_stack = torch.stack(ce_list, dim=1)
            self._last_stop_ce_curve = {
                k: float(ce_stack[:, k - 1].mean())
                for k in range(1, max_len + 1)
            }
            if max_len > 16:
                tail_min = ce_stack[:, 16:].min(dim=1).values
                self._last_stop_ce_tail_gain = float(
                    (ce_stack[:, 15] - tail_min).mean()
                )
            else:
                self._last_stop_ce_tail_gain = 0.0
            return ce_stack

    def _efficient_source(
        self, idx: torch.Tensor, has_padding: bool = True
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """源编码 → 潜查询提取后验参数，并返回停止相关量。

        ``has_padding=False`` 时输入不含 PAD，跳过源掩码以走 SDPA 无掩码快速路径；
        ``has_padding=True`` 时源布尔掩码一次构造并在编码器与潜解码器交叉注意力中复用。
        潜查询直接取 ``efficient_position``（``latent_dim``），由工作在
        ``latent_dim`` 的潜向量提取解码器对 ``memory_x`` 做交叉注意力，再经同维
        线性映射 ``latent_output_projection`` 与 ``latent_norm`` 得到后验均值
        ``posterior_mean``，并由 ``latent_logvar_projection`` 在归一化后的
        ``posterior_mean`` 上得到裁剪后的后验对数方差 ``posterior_logvar``。
        返回 ``(posterior_mean, posterior_logvar,
        soft_prefix, valid_hard, soft_len, stop_prob, stop_logits)``；训练前向会
        对 ``(posterior_mean, posterior_logvar)`` 重参数化采样 ``z`` 作为人类解码器
        交叉注意力的记忆，评估时直接使用 ``posterior_mean``。
        ``stop_head`` 读取经 ``stop_norm`` 归一化的解码器隐状态，而不是已被
        ``latent_norm`` 归一化、可能失去输入差异的 ``posterior_mean``；停止
        logits 还叠加显式位置偏置 ``stop_position_bias`` 与内容充分性特征
        （后验 logvar 均值、隐状态对数范数）的零初始化读数。
        返回的 ``valid_hard`` 由 ``log_prefix > log(stop_threshold)`` 构造，
        训练前向用它真正截断人类解码器交叉注意力；``log_prefix`` 与
        ``soft_prefix`` 分别供双路径软回传与正则化/长度项使用。
        """
        B, T = idx.shape
        if T > self.max_data_len:
            raise ValueError("输入长度超过 max_data_len")
        source_mask = (idx != self.pad_id) if has_padding else None
        source_attn_mask = (
            module.key_mask_to_attn_mask(source_mask)
            if source_mask is not None
            else None
        )
        positions = torch.arange(T, device=idx.device)
        human_emb = self.human_embedding(idx) + self.human_source_position(
            positions
        ).unsqueeze(0)
        memory_x = self._run_encoder(human_emb, attn_mask=source_attn_mask)

        latent_positions = torch.arange(self.max_latent_len, device=idx.device)
        latent_queries = (
            self.efficient_position(latent_positions).unsqueeze(0).expand(B, -1, -1)
        )
        latent_hidden = self._run_decoder(
            self.latent_decoder_blocks,
            memory_x,
            latent_queries,
            self_key_mask=None,
            cross_attn_mask=source_attn_mask,
        )
        # 潜层最终投影与归一化放在 FP32：残差流范数增长时 FP16 投影可能溢出
        with torch.autocast(device_type=idx.device.type, enabled=False):
            posterior_mean = self.latent_norm(
                self.latent_output_projection(latent_hidden.float())
            )
            # 方差头读取归一化后的后验均值：latent_hidden 的残差流范数随训练持续
            # 增长，直接投影会令 logvar 迅速触顶裁剪并失去梯度
            posterior_logvar = self.latent_logvar_projection(
                posterior_mean
            ).clamp(LOGVAR_MIN, LOGVAR_MAX)
            # 停止头输出 stop-after hazard：读取归一化后的解码器隐状态，避免只经过
            # latent_norm 的 posterior_mean 在残差坍缩时变成输入无关常量；
            # 梯度从 CE、长度项与充分性监督回传
            latent_hidden_f = latent_hidden.float()
            with torch.no_grad():
                hidden_rms = latent_hidden_f.pow(2).mean(dim=-1).sqrt()
                content_features = torch.stack(
                    [
                        posterior_logvar.mean(dim=-1) * 0.25,
                        torch.log(hidden_rms + 1e-6),
                    ],
                    dim=-1,
                )
            stop_logits = (
                self.stop_head(self.stop_norm(latent_hidden_f)).squeeze(-1)
                + self.stop_content_head(content_features).squeeze(-1)
                + self.stop_position_bias[: latent_hidden.shape[1]]
            )
        soft_prefix, log_prefix, soft_len, stop_prob = module.hazard_prefix(
            stop_logits
        )
        # 累积存活概率超过阈值的单调硬前缀；训练前向用它真正截断交叉注意力
        valid_hard = self._hard_prefix_mask(log_prefix, self.stop_threshold)
        return (
            posterior_mean,
            posterior_logvar,
            soft_prefix,
            log_prefix,
            valid_hard,
            soft_len,
            stop_prob,
            stop_logits,
        )

    @staticmethod
    def _reparameterize(
        posterior_mean: torch.Tensor,
        posterior_logvar: torch.Tensor,
    ) -> torch.Tensor:
        """重参数化采样 ``z = posterior_mean + exp(0.5 * posterior_logvar) * eps``。"""
        return (
            posterior_mean
            + torch.exp(0.5 * posterior_logvar)
            * torch.randn_like(posterior_mean)
        )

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
        z: torch.Tensor,
        prefix_tokens: torch.Tensor,
        has_padding: bool = True,
        cross_attn_mask: torch.Tensor | None = None,
        cross_soft_key_log_mask: torch.Tensor | None = None,
        cross_key_mask_strength: float = 1.0,
        right_padding: bool = False,
    ) -> torch.Tensor:
        """运行人类解码器；``right_padding=True`` 时利用右侧 padding 跳过自掩码。

        ``cross_attn_mask`` 为硬前缀 SDPA 掩码，``cross_soft_key_log_mask`` 为
        训练时双路径软反向使用的对数存活概率；评估/生成传 ``None``。

        仅在调用方保证 padding 只出现在序列右侧时才能跳过人类解码器自注意力
        的键掩码：因果掩码会阻止有效 query 看到右侧 pad，且 pad 位置输出由 CE
        忽略。默认 ``right_padding=False`` 保持对所有非右侧 padding 的兼容。
        """
        B = prefix_tokens.shape[0]
        queries = self._human_queries(prefix_tokens)
        if has_padding and not right_padding:
            prefix_valid = prefix_tokens != self.pad_id
            first_valid = torch.ones(
                (B, 1), dtype=torch.bool, device=prefix_tokens.device
            )
            self_mask: torch.Tensor | None = torch.cat(
                [first_valid, prefix_valid], dim=1
            )
        else:
            self_mask = None
        hidden = self._run_decoder(
            self.decoder_blocks,
            z,
            queries,
            self_key_mask=self_mask,
            cross_attn_mask=cross_attn_mask,
            cross_key_mask_strength=cross_key_mask_strength,
            cross_soft_key_log_mask=cross_soft_key_log_mask,
        )
        return self._human_finalize(hidden)

    def _human_finalize(self, hidden: torch.Tensor) -> torch.Tensor:
        """人类解码器块输出经同维线性映射与 LayerNorm 得到最终向量。

        线性映射在 FP32 中执行：残差流尺度过大或使用 FP16 autocast 时，
        投影输出可能超过 FP16 上限并产生非有限值，导致 GradScaler 持续回退。
        """
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            return self.human_norm(
                self.human_output_projection(hidden.float())
            )

    def _human_outputs(
        self,
        z: torch.Tensor,
        prefix_tokens: torch.Tensor,
        has_padding: bool = True,
        cross_attn_mask: torch.Tensor | None = None,
        cross_soft_key_log_mask: torch.Tensor | None = None,
        cross_key_mask_strength: float = 1.0,
        right_padding: bool = False,
    ) -> torch.Tensor:
        hidden = self._human_hidden(
            z,
            prefix_tokens,
            has_padding,
            cross_attn_mask=cross_attn_mask,
            cross_soft_key_log_mask=cross_soft_key_log_mask,
            cross_key_mask_strength=cross_key_mask_strength,
            right_padding=right_padding,
        )
        return self.human_unembed(hidden)

    def _target_offset_func(self, block_size: int) -> int:
        """自编码目标与输入同起点。"""
        return 0

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        has_padding: bool = True,
        right_padding: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        (
            posterior_mean,
            posterior_logvar,
            soft_prefix,
            log_prefix,
            valid_hard,
            soft_len,
            stop_prob,
            stop_logits,
        ) = self._efficient_source(idx, has_padding)
        if targets is not None and targets.shape[1] > self.max_data_len:
            raise ValueError("目标长度超过 max_data_len")
        # 训练时从后验重参数化采样 z 喂给解码器与先验；评估/无目标时用确定性均值
        z = (
            self._reparameterize(posterior_mean, posterior_logvar)
            if targets is not None and self.training
            else posterior_mean
        )
        target_ids = idx if targets is None else targets
        strength = self._effective_prob_mask_strength()
        decoder_valid = valid_hard
        soft_log_mask = log_prefix if self.training else None
        truncation_prob = float(self.prefix_truncation_prob)
        if (
            self.training
            and truncation_prob > 0.0
            and torch.rand(()) < truncation_prob
        ):
            batch_size, latent_len = valid_hard.shape
            low = min(8, latent_len)
            trunc_lens = torch.randint(
                low,
                latent_len + 1,
                (batch_size, 1),
                device=valid_hard.device,
            )
            positions = torch.arange(latent_len, device=valid_hard.device)
            keep = positions.unsqueeze(0) < trunc_lens
            decoder_valid = valid_hard & keep
            if soft_log_mask is not None:
                soft_log_mask = soft_log_mask.masked_fill(~keep, -30.0)
        logits = self._human_outputs(
            z,
            target_ids[:, :-1],
            has_padding,
            cross_attn_mask=module.key_mask_to_attn_mask(decoder_valid),
            cross_soft_key_log_mask=soft_log_mask if self.training else None,
            cross_key_mask_strength=strength,
            right_padding=right_padding,
        )
        if targets is None:
            return logits, None

        stop_local_k: torch.Tensor | None = None
        stop_local_ce: torch.Tensor | None = None
        stop_local_delta_minus: torch.Tensor | None = None
        stop_local_delta_plus: torch.Tensor | None = None
        stop_local_mask: torch.Tensor | None = None
        stop_loss_weight = 0.0
        if (
            self.training
            and self.stop_loss_weight > 0.0
            and self._stop_probe_pending
        ):
            batch_size = posterior_mean.shape[0]
            probe_samples = int(self.stop_sufficiency_samples)
            probe_samples = (
                batch_size
                if probe_samples <= 0
                else max(1, min(probe_samples, batch_size))
            )
            (
                stop_local_k,
                stop_local_ce,
                stop_local_delta_minus,
                stop_local_delta_plus,
            ) = self._compute_stop_local_marginals(
                posterior_mean,
                targets,
                valid_hard,
                has_padding=has_padding,
                right_padding=right_padding,
                max_samples=probe_samples,
            )
            stop_local_mask = torch.zeros(
                batch_size,
                dtype=torch.bool,
                device=posterior_mean.device,
            )
            stop_local_mask[:probe_samples] = True
            stop_loss_weight = float(self.stop_loss_weight) * float(
                self._stop_probe_scale
            )

        input_len = (idx != self.pad_id).to(torch.float32).sum(dim=1)
        total, self.last_loss_metrics, self.last_loss_terms = compute_losses(
            logits=logits,
            targets=targets,
            stop_prob=stop_prob,
            stop_logits=stop_logits,
            soft_prefix=soft_prefix,
            valid_hard=valid_hard,
            soft_len=soft_len,
            z=z,
            posterior_mean=posterior_mean,
            posterior_logvar=posterior_logvar,
            regularizer=self.regularizer,
            prior=self.prior,
            pad_id=self.pad_id,
            eos_id=self.eos_id,
            eos_weight=self.eos_weight,
            max_latent_len=self.max_latent_len,
            length_price=self._effective_length_price(),
            prior_kl_weight=self.prior_kl_weight,
            mask_strength=strength,
            input_len=input_len,
            stop_local_k=stop_local_k,
            stop_local_ce=stop_local_ce,
            stop_local_delta_minus=stop_local_delta_minus,
            stop_local_delta_plus=stop_local_delta_plus,
            stop_local_mask=stop_local_mask,
            stop_sufficiency_lambda=float(self._effective_stop_lambda()),
            stop_sufficiency_temperature=float(
                self.stop_sufficiency_temperature
            ),
            stop_loss_weight=stop_loss_weight,
            stop_position_bias=self.stop_position_bias,
        )
        if self.training and self._stop_probe_pending:
            # 探针指标不参与 accum 平均：从 loss 指标移出，由训练步单独合并展示
            self._last_stop_probe_metrics = {
                name: self.last_loss_metrics.pop(name)
                for name in (
                    "stop_loss",
                    "stop_bce",
                    "stop_ce",
                    "stop_len_cost",
                    "stop_margin_minus",
                    "stop_margin_plus",
                    "stop_want_long_frac",
                    "stop_want_short_frac",
                )
                if name in self.last_loss_metrics
            }
            self._last_stop_local_k = stop_local_k
            self._last_stop_local_ce = stop_local_ce
            self._last_stop_local_delta_minus = stop_local_delta_minus
            self._last_stop_local_delta_plus = stop_local_delta_plus
            scale = float(self._stop_probe_scale)
            if scale != 1.0 and "stop_loss" in self._last_stop_probe_metrics:
                self._last_stop_probe_metrics["stop_loss"] = (
                    self._last_stop_probe_metrics["stop_loss"] / scale
                )
            self._stop_probe_pending = False
        return logits, total

    @torch.no_grad()
    def encode_efficient(
        self, idx: torch.Tensor, has_padding: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回后验均值、对数方差、停止概率与有效位置 mask，供评估与缓存使用。"""
        posterior_mean, posterior_logvar, _, _, valid_hard, _, stop_prob, _ = (
            self._efficient_source(idx, has_padding)
        )
        return posterior_mean, posterior_logvar, stop_prob, valid_hard

    def _decode_generated(
        self,
        z: torch.Tensor,
        steps: int,
        temperature: float,
        stop_on_eos: bool = True,
        cross_key_mask: torch.Tensor | None = None,
        cross_key_mask_strength: float = 1.0,
    ) -> torch.Tensor:
        """带 KV cache 的逐位置解码，逐步只计算当前新位置。"""
        batch_size = z.shape[0]
        device = z.device
        steps = min(steps, self.max_data_len)
        decoder_blocks = cast(list[module.DecoderBlock], list(self.decoder_blocks))
        cross_kvs = [
            block.cross_attention.project_key_value(z)
            for block in decoder_blocks
        ]
        self_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(
            decoder_blocks
        )
        cross_attn_mask, cross_value_gate = self._resolve_cross_mask(
            cross_key_mask, cross_key_mask_strength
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
            self_mask = valid_buf[:, : t + 1]
            hidden = query
            for index, block in enumerate(decoder_blocks):
                hidden, self_kvs[index] = block.forward_step(
                    hidden,
                    self_kvs[index],
                    cross_kvs[index],
                    self_key_mask=self_mask,
                    cross_attn_mask=cross_attn_mask,
                    cross_value_gate=cross_value_gate,
                )
            return self.human_unembed(self._human_finalize(hidden)).squeeze(1)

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
        valid_mask: torch.Tensor | None = None,
        max_new_tokens: int | None = None,
        temperature: float = 0.0,
        stop_on_eos: bool = True,
    ) -> torch.Tensor:
        """把任意高效向量序列解码为人类文本，遇到 EOS 即结束。

        ``valid_mask`` 为 ``None`` 或全为真时跳过交叉注意力掩码。
        """
        if z.shape[1] > self.max_latent_len:
            raise ValueError("高效序列长度超过 max_latent_len")
        if valid_mask is not None and bool((valid_mask == 1).all()):
            valid_mask = None
        strength = self._effective_prob_mask_strength()
        steps = (
            self.max_data_len
            if max_new_tokens is None
            else min(max_new_tokens, self.max_data_len)
        )
        return self._decode_generated(
            z,
            steps=steps,
            temperature=temperature,
            stop_on_eos=stop_on_eos,
            cross_key_mask=valid_mask,
            cross_key_mask_strength=strength,
        )

    @torch.no_grad()
    def eval_reconstruction(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor,
        has_padding: bool = True,
        right_padding: bool = False,
    ) -> tuple[torch.Tensor, float, float]:
        """评估用一次前向返回 logits 与 EOS 指标，避免重复编码。"""
        posterior_mean, _posterior_logvar, _, _, valid_hard, _, _, _ = (
            self._efficient_source(idx, has_padding)
        )
        logits = self._human_outputs(
            posterior_mean,
            targets[:, :-1],
            has_padding,
            cross_attn_mask=module.key_mask_to_attn_mask(valid_hard),
            right_padding=right_padding,
        )
        valid = targets != self.pad_id
        target_eos = targets == self.eos_id
        predicted_eos = logits.argmax(dim=-1) == self.eos_id
        correct = ((predicted_eos == target_eos) & valid).sum()
        overall = float(correct) / max(int(valid.sum()), 1)
        # 右侧填充时 EOS 位于每条样本最后一个有效位置，而非批次最后一列
        last_index = (valid.sum(dim=1).clamp_min(1) - 1).unsqueeze(1)
        last_pred = torch.gather(predicted_eos, 1, last_index).squeeze(1)
        last_recall = float(last_pred.to(torch.float32).mean())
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
        posterior_mean, _posterior_logvar, _, _, valid_hard, _, _, _ = (
            self._efficient_source(idx)
        )
        T = idx.shape[1]
        steps = T + 1 if max_new_tokens is None else max_new_tokens
        steps = min(steps, self.max_data_len)
        return self._decode_generated(
            posterior_mean,
            steps=steps,
            temperature=temperature,
            cross_key_mask=valid_hard,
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
