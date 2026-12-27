import random

import torch
from torch import nn
from torch.nn import functional as F

from shared import module
from shared.data import CharacterMapper, get_batch
from shared.model_base import LLM_ModelBase
from shared.module import ForgetGateProjection


class LLMFixedBlock(nn.Module):
    """inference_vec 块：遗忘门控、跨序列注意力、无因果掩码自注意力依次处理 inference_vec。"""

    def __init__(
        self,
        a_embd: int,
        b_embd: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
    ):
        super().__init__()
        self.adaptive_norm = ForgetGateProjection(vec_dim=b_embd)
        self.cross_attention_block = module.CrossAttentionBlock(
            a_embd=a_embd,
            b_embd=b_embd,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )
        self.bidirectional_attention_block = module.BidirectionalAttentionBlock(
            n_embd=b_embd,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        b = self.adaptive_norm(b)
        b = self.cross_attention_block(a, b)
        b = self.bidirectional_attention_block(b)
        return b


class LLMFixedBlocks(nn.Module):
    def __init__(
        self,
        n_layer: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        a_embd: int,
        b_embd: int,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                LLMFixedBlock(
                    a_embd=a_embd,
                    b_embd=b_embd,
                    num_q_heads=num_q_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                )
                for _ in range(n_layer)
            ]
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            b = layer(a, b)
        return b


class LLMFixedModel(LLM_ModelBase):
    """字符序列预测模型：输入 (B, T) 字符索引，输出 out_nums 个 forecast step 的 logits。"""

    def __init__(
        self,
        vocab_map: CharacterMapper,
        token_embd: int,
        num_q_heads: int,
        num_kv_heads: int | None,
        head_dim: int,
        n_layer: int,
        infer_vec_nums: int,
        infer_dim: int,
        forecast_steps: int,
    ):
        num_kv_heads = num_q_heads if num_kv_heads is None else num_kv_heads
        super().__init__(
            vocab_map=vocab_map,
            out_nums=forecast_steps,
        )
        self.out_nums = forecast_steps
        self.token_embd: int = token_embd
        self.info_n_embd: int = infer_dim
        self.infer_vec_nums: int = infer_vec_nums
        self.register_buffer("infer_arange", torch.arange(infer_vec_nums))
        self.infer_vec_embedder: nn.Embedding = nn.Embedding(infer_vec_nums, infer_dim)
        # 字符嵌入：字符索引查表得到向量
        self.embedder: module.CharacterEmbedder = module.CharacterEmbedder(
            vocab_size=vocab_map.max_vocab_size, n_embd=token_embd
        )

        self.blocks: LLMFixedBlocks = LLMFixedBlocks(
            n_layer=n_layer,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            a_embd=token_embd,
            b_embd=infer_dim,
        )

        self.forecast_logits_head: module.ForecastLogitsHead = (
            module.ForecastLogitsHead(
                infer_embd_dim=infer_dim,
                token_dim=token_embd,
                vocab_size=vocab_map.max_vocab_size,
                forecast_steps=forecast_steps,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
            )
        )

        self.apply(self._init_weights)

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

    def _target_offset_func(self, block_size: int) -> int:
        """目标片段从上下文之后开始。"""
        return block_size

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, _ = idx.shape

        inference_vec = self.infer_vec_embedder(
            self.get_buffer("infer_arange")
        )  # (infer_vec_nums, infer_dim)
        inference_vec = inference_vec.unsqueeze(0).expand(
            B, -1, -1
        )  # (B, infer_vec_nums, infer_dim)
        token_vec = self.embedder.embed(idx)  # (B, T, C)

        inference_vec = self.blocks(
            token_vec, inference_vec
        )  # (B, infer_vec_nums, infer_dim)
        logits = self.forecast_logits_head(inference_vec)  # (B, out_nums, vocab_size)

        loss: torch.Tensor | None
        if targets is None:
            loss = None
        else:
            logits = logits.view(B * self.out_nums, -1)  #  (B * out_nums, vocab_size)
            targets = targets.view(-1)  # (B * out_nums,)
            # 各 forecast step 等权的因子化 NLL：对全部 (B * out_nums) 个位置取平均
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(
        self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, 0, :]  # 第 0 个 forecast step (B, vocab_size)
            probs = F.softmax(logits / temperature, dim=-1)  # (B, vocab_size)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        return idx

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
        """随机采样上下文长度，累积 ``accum_steps`` 个 micro-batch 后执行一次参数更新。"""
        # 尚未接入混合精度训练，保留参数以兼容 TrainEnv 的统一调用
        _ = grad_scaler
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accum_steps):
            data_sample_len = random.randint(1, max_data_len)
            xb, yb = get_batch(
                data=data,
                block_size=data_sample_len,
                batch_size=batch_size,
                target_len=self.out_nums,
                target_offset=data_sample_len,
            )
            _, loss = self(xb, yb)
            assert loss is not None
            loss = loss * (data_sample_len / (data_sample_len + 8.0))
            (loss / accum_steps).backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()
        self.iter_n += 1
