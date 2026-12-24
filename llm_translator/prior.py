from typing import cast

import torch
from torch import nn

from shared import module


class EfficientPrior(nn.Module):
    """高效向量序列的连续先验：输入 z，预测下一个 z 与停止概率。"""

    def __init__(
        self,
        n_embd: int,
        head_nums: int,
        n_layer: int,
        max_latent_len: int,
    ):
        super().__init__()
        if n_embd % head_nums != 0:
            raise ValueError("n_embd 必须能被 head_nums 整除")
        if max_latent_len < 1:
            raise ValueError("max_latent_len 必须大于 0")

        self.n_embd: int = n_embd
        self.max_latent_len: int = max_latent_len

        self.start_embedding: nn.Parameter = nn.Parameter(torch.empty(n_embd))
        self.position_embedding: nn.Embedding = nn.Embedding(max_latent_len, n_embd)
        self.input_norm: nn.LayerNorm = nn.LayerNorm(n_embd)
        self.blocks: nn.ModuleList = nn.ModuleList(
            [
                module.Block(
                    n_embd=n_embd,
                    n_head=head_nums,
                )
                for _ in range(n_layer)
            ]
        )
        self.output: nn.Linear = nn.Linear(n_embd, n_embd, bias=False)
        self.stop_head: nn.Linear = nn.Linear(n_embd, 1)

        self.apply(self._init_weights)
        nn.init.normal_(self.start_embedding, mean=0.0, std=0.02)
        # 残差块堆叠会放大隐藏状态尺度，缩小输出初始权重避免初始 MSE 过大
        nn.init.normal_(self.output.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.stop_head.bias, -2.0)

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
        if valid.dtype != torch.bool:
            return (1.0 - valid.to(torch.float32)).unsqueeze(1).unsqueeze(1) * neg
        bias = torch.zeros(valid.shape, dtype=torch.float32, device=valid.device)
        bias.masked_fill_(~valid, neg)
        return bias.unsqueeze(1).unsqueeze(1)

    def forward(
        self, z: torch.Tensor, valid_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = z.shape
        if L > self.max_latent_len:
            raise ValueError("高效序列长度超过 max_latent_len")

        start = self.start_embedding.unsqueeze(0).expand(B, 1, -1)
        inputs = torch.cat([start, z[:, :-1]], dim=1)
        first_valid = torch.ones((B, 1), dtype=torch.bool, device=z.device)
        input_valid = torch.cat([first_valid, valid_mask[:, :-1]], dim=1)
        bias = self._mask_bias(input_valid)

        positions = torch.arange(L, device=z.device)
        x = self.input_norm(inputs) + self.position_embedding(positions).unsqueeze(0)
        for block in self.blocks:
            x = block(x, attn_mask=bias)

        pred_z = self.output(x)
        # position 0 只看 start，不参与 hazard；position j >= 1 看到 z_{0:j-1}，
        # 对应 stop-after hazard h_{j-1}（j = L-1 为 K = L-1 的停止事件）。
        stop_logits = self.stop_head(x).squeeze(-1)
        return pred_z, stop_logits

    @torch.no_grad()
    def generate(
        self,
        batch_size: int = 1,
        max_latent_len: int | None = None,
        stop_threshold: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """从先验按 stop-after hazard 语义生成高效向量序列与有效 mask。

        使用 KV cache 增量解码，每步只计算新位置。``z_0`` 无条件生成并保留；
        在位置 ``t >= 1``，模型输入 ``z_{t-1}`` 并读出 hazard ``h_{t-1}``，
        决定是否在保留 ``z_{t-1}`` 后停止（长度 ``t``）；未停止则继续生成
        ``z_t``。达到 ``limit`` 仍未停止视为 survival，长度取 ``limit``。
        """
        limit = self.max_latent_len if max_latent_len is None else max_latent_len
        limit = min(limit, self.max_latent_len)
        if limit < 1:
            raise ValueError("max_latent_len 必须大于 0")
        device = self.start_embedding.device

        token = self.start_embedding.view(1, 1, -1).expand(batch_size, 1, -1)
        pos_embs = self.position_embedding(torch.arange(limit, device=device))
        blocks = cast(list[module.Block], list(self.blocks))
        layer_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = [
            None
        ] * len(blocks)
        generated: list[torch.Tensor] = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        lengths = torch.zeros(batch_size, dtype=torch.long, device=device)

        for t in range(limit):
            x = self.input_norm(token) + pos_embs[t].view(1, 1, -1)
            for index, block in enumerate(blocks):
                x, layer_kvs[index] = block.forward_step(x, layer_kvs[index])
            pred = self.output(x[:, 0])

            if t > 0:
                stop_prob = torch.sigmoid(self.stop_head(x[:, 0]).squeeze(-1))
                newly_stopped = (~finished) & (stop_prob >= stop_threshold)
                # 保留 z_0..z_{t-1} 共 t 个向量后停止
                lengths[newly_stopped] = t
                finished = finished | newly_stopped
                if bool(finished.all()):
                    break

            generated.append(pred)
            token = pred.view(batch_size, 1, -1)

        z = torch.stack(generated, dim=1)
        lengths[lengths == 0] = z.shape[1]
        positions = torch.arange(z.shape[1], device=device)
        valid_mask = positions.unsqueeze(0) < lengths.unsqueeze(1)
        return z, valid_mask
