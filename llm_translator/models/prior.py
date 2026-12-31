from typing import cast

import torch
from torch import nn
from torch.nn import functional as F

from shared import module

LOGVAR_MIN: float = -8.0
LOGVAR_MAX: float = 2.0


class EfficientPrior(nn.Module):
    """高效向量序列的连续高斯先验：输入 z，预测下一位置的均值与对数方差。"""

    def __init__(
        self,
        n_embd: int,
        num_q_heads: int,
        num_kv_heads: int | None,
        head_dim: int,
        n_layer: int,
        max_latent_len: int,
    ):
        super().__init__()
        resolved_num_kv_heads = (
            num_q_heads if num_kv_heads is None else num_kv_heads
        )
        if num_q_heads < 1 or resolved_num_kv_heads < 1 or head_dim < 1:
            raise ValueError("num_q_heads、num_kv_heads 与 head_dim 必须大于 0")
        if num_q_heads % resolved_num_kv_heads != 0:
            raise ValueError("num_q_heads 必须能被 num_kv_heads 整除")
        if max_latent_len < 1:
            raise ValueError("max_latent_len 必须大于 0")

        self.n_embd: int = n_embd
        self.num_q_heads: int = num_q_heads
        self.num_kv_heads: int = resolved_num_kv_heads
        self.head_dim: int = head_dim
        self.max_latent_len: int = max_latent_len

        self.start_embedding: nn.Parameter = nn.Parameter(torch.empty(n_embd))
        self.position_embedding: nn.Embedding = nn.Embedding(max_latent_len, n_embd)
        self.input_norm: nn.LayerNorm = nn.LayerNorm(n_embd)
        self.blocks: nn.ModuleList = nn.ModuleList(
            [
                module.CausalTransformerBlock(
                    n_embd=n_embd,
                    num_q_heads=num_q_heads,
                    num_kv_heads=resolved_num_kv_heads,
                    head_dim=head_dim,
                )
                for _ in range(n_layer)
            ]
        )
        self.mean_output: nn.Linear = nn.Linear(n_embd, n_embd, bias=False)
        self.logvar_output: nn.Linear = nn.Linear(n_embd, n_embd, bias=True)

        self.apply(self._init_weights)
        nn.init.normal_(self.start_embedding, mean=0.0, std=0.02)
        # 残差块堆叠会放大隐藏状态尺度，缩小输出初始权重避免初始 MSE 过大
        nn.init.normal_(self.mean_output.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.logvar_output.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.logvar_output.bias, -3.0)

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

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        # 兼容旧 checkpoint：先验已不再包含 stop_head，加载时清除非持久化残留
        self._modules.pop("stop_head", None)
        self._parameters.pop("stop_head", None)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """输入前缀 z 预测下一位置的先验均值与先验对数方差。

        在条件存活语义下，位置 ``t`` 的查询看到的前缀位置均已存活，权重均为 1，
        因此先验注意力只使用因果掩码。返回 ``(prior_mean, prior_logvar)``，其中
        ``prior_logvar`` 已裁剪到 ``[LOGVAR_MIN, LOGVAR_MAX]``。
        """
        B, L, _ = z.shape
        if L > self.max_latent_len:
            raise ValueError("高效序列长度超过 max_latent_len")

        start = self.start_embedding.unsqueeze(0).expand(B, 1, -1)
        inputs = torch.cat([start, z[:, :-1]], dim=1)
        positions = torch.arange(L, device=z.device)
        x = self.input_norm(inputs) + self.position_embedding(positions).unsqueeze(0)
        for block in self.blocks:
            x = block(x)
        # 输出头在 FP32 下计算，避免残差隐状态的尺度在 logvar 投影中主导；
        # 先验均值继续读取原始隐状态，保持与已训练 checkpoint 的尺度一致，
        # 仅 logvar 读数归一化隐状态，防止其随残差范数增长而触顶裁剪、失去梯度
        with torch.autocast(device_type=z.device.type, enabled=False):
            x_f = x.float()
            prior_mean = self.mean_output(x_f)
            x_norm = F.layer_norm(x_f, (x_f.shape[-1],))
            prior_logvar = self.logvar_output(x_norm).clamp(
                LOGVAR_MIN, LOGVAR_MAX
            )
        return prior_mean, prior_logvar

    @torch.no_grad()
    def generate(
        self,
        batch_size: int = 1,
        max_latent_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """从先验自回归采样固定长度的高效向量序列与全有效 mask。

        使用 KV cache 增量解码，每步只计算新位置并采样
        ``z_t = prior_mean_t + exp(0.5 * prior_logvar_t) * eps``；
        先验不预测停止位置，有效长度由 ``max_latent_len`` 决定。
        """
        limit = self.max_latent_len if max_latent_len is None else max_latent_len
        limit = min(limit, self.max_latent_len)
        if limit < 1:
            raise ValueError("max_latent_len 必须大于 0")
        device = self.start_embedding.device

        token = self.start_embedding.view(1, 1, -1).expand(batch_size, 1, -1)
        pos_embs = self.position_embedding(torch.arange(limit, device=device))
        blocks = cast(list[module.CausalTransformerBlock], list(self.blocks))
        layer_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(blocks)
        generated: list[torch.Tensor] = []

        for t in range(limit):
            x = self.input_norm(token) + pos_embs[t].view(1, 1, -1)
            for index, block in enumerate(blocks):
                x, layer_kvs[index] = block.forward_step(x, layer_kvs[index])
            hidden = x[:, 0]
            with torch.autocast(device_type=hidden.device.type, enabled=False):
                hidden_f = hidden.float()
                prior_mean = self.mean_output(hidden_f)
                hidden_norm = F.layer_norm(hidden_f, (hidden_f.shape[-1],))
                prior_logvar = self.logvar_output(hidden_norm).clamp(
                    LOGVAR_MIN, LOGVAR_MAX
                )
            z = prior_mean + torch.exp(0.5 * prior_logvar) * torch.randn_like(
                prior_mean
            )
            generated.append(z)
            token = z.view(batch_size, 1, -1)

        z = torch.stack(generated, dim=1)
        valid_mask = torch.ones((batch_size, limit), dtype=torch.bool, device=device)
        return z, valid_mask
