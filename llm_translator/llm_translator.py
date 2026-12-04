import random

import torch
from torch import nn
from torch.nn import functional as F

from shared import module
from shared.data import CharacterMapper, get_batch
from shared.device import DEVICE
from shared.model_base import LLM_ModelBase


class CharLanguageEncoder(nn.Module):
    """把字符索引序列编码为人类语言的源表示。"""

    def __init__(
        self,
        vocab_size: int,
        token_embd: int,
        max_data_len: int,
        n_layer: int,
        head_nums: int,
    ):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, token_embd)
        self.position_embedding = nn.Embedding(max_data_len, token_embd)
        self.layers = nn.Sequential(
            *[
                module.Block_Self(
                    n_embd=token_embd,
                    n_head=head_nums,
                    head_size=token_embd // head_nums,
                )
                for _ in range(n_layer)
            ]
        )

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _B, T = idx.shape
        positions = torch.arange(T, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)
        return self.layers(x)


class LanguageTranslator(nn.Module):
    """以目标语言位置为查询，通过交叉注意力从源表示翻译出高效语言序列。"""

    def __init__(
        self,
        src_dim: int,
        latent_nums: int,
        latent_dim: int,
        n_layer: int,
        head_nums: int,
    ):
        super().__init__()
        self.latent_nums = latent_nums
        self.register_buffer("latent_arange", torch.arange(latent_nums))
        self.latent_position_embedding = nn.Embedding(latent_nums, latent_dim)
        self.layers = nn.ModuleList(
            [
                module.Block_A2B(
                    a_embd=src_dim,
                    b_embd=latent_dim,
                    n_head=head_nums,
                    head_size=latent_dim // head_nums,
                )
                for _ in range(n_layer)
            ]
        )

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        B = src.shape[0]
        latent = (
            self.latent_position_embedding(self.get_buffer("latent_arange"))
            .unsqueeze(0)
            .expand(B, -1, -1)
        )
        for layer in self.layers:
            latent = layer(src, latent)
        return latent


class EfficientLanguageBlocks(nn.Module):
    """在高效语言序列上堆叠标准 transformer 块。"""

    def __init__(
        self,
        latent_dim: int,
        latent_nums: int,
        n_layer: int,
        head_nums: int,
    ):
        super().__init__()
        self.layers = nn.Sequential(
            *[
                module.Block(
                    n_embd=latent_dim,
                    n_head=head_nums,
                    block_size=latent_nums,
                )
                for _ in range(n_layer)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class LatentNextStepPredictor(nn.Module):
    """把主干输出投影到翻译器向量空间，用于预测下一个高效语言向量。"""

    def __init__(self, latent_dim: int):
        super().__init__()
        self.proj = nn.Linear(latent_dim, latent_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class LatentRegularizer(nn.Module):
    """约束高效语言预测的不变性、各维方差、维度去相关与位置区分。"""

    def __init__(
        self,
        inv_weight: float,
        var_weight: float,
        cov_weight: float,
        contrast_weight: float,
        var_target: float,
        temperature: float,
    ):
        super().__init__()
        self.inv_weight = inv_weight
        self.var_weight = var_weight
        self.cov_weight = cov_weight
        self.contrast_weight = contrast_weight
        self.var_target = var_target
        self.temperature = temperature

    def _variance_loss(self, x: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(x.var(dim=(0, 1)) + 1e-4)
        return F.relu(self.var_target - std).mean()

    @staticmethod
    def _covariance_loss(x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1])
        flat = flat - flat.mean(dim=0)
        cov = flat.t() @ flat / max(flat.shape[0] - 1, 1)
        off_diag = cov - torch.diag_embed(cov.diagonal())
        return (off_diag**2).sum() / x.shape[-1]

    def _contrastive_loss(
        self, pred: torch.Tensor, latent: torch.Tensor
    ) -> torch.Tensor:
        pred_norm = F.normalize(pred, dim=-1)
        latent_norm = F.normalize(latent, dim=-1)
        logits = pred_norm @ latent_norm.transpose(-1, -2) / self.temperature
        B, steps, _ = logits.shape
        targets = torch.arange(1, steps + 1, device=pred.device)
        return F.cross_entropy(logits.reshape(B * steps, -1), targets.repeat(B))

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, latent: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        inv = (1 - F.cosine_similarity(pred, target.detach(), dim=-1)).mean()
        var = 0.5 * (self._variance_loss(pred) + self._variance_loss(latent))
        cov = 0.5 * (self._covariance_loss(pred) + self._covariance_loss(latent))
        contrast = self._contrastive_loss(pred, latent)
        total = (
            self.inv_weight * inv
            + self.var_weight * var
            + self.cov_weight * cov
            + self.contrast_weight * contrast
        )
        return total, inv, var, cov, contrast


class LLMTranslatorModel(LLM_ModelBase):
    """翻译架构语言模型：源编码、翻译成高效语言、高效语言推理、解码预测后续字符。"""

    def __init__(
        self,
        vocab_map: CharacterMapper,
        token_embd: int,
        latent_dim: int,
        head_nums: int,
        n_layer_encode: int,
        n_layer_translate: int,
        n_layer_language: int,
        latent_nums: int,
        forecast_steps: int,
        max_data_len: int,
        latent_loss_weight: float = 0.1,
        latent_variance_weight: float = 0.1,
        latent_covariance_weight: float = 0.01,
        latent_contrast_weight: float = 0.1,
        variance_target: float = 0.2,
        contrast_temperature: float = 0.1,
    ):
        super().__init__(
            vocab_map=vocab_map,
            out_nums=forecast_steps,
        )
        self.token_embd: int = token_embd
        self.latent_dim: int = latent_dim
        self.latent_nums: int = latent_nums
        self.max_data_len: int = max_data_len
        self.latent_loss_weight: float = latent_loss_weight
        self.latent_variance_weight: float = latent_variance_weight
        self.latent_covariance_weight: float = latent_covariance_weight
        self.latent_contrast_weight: float = latent_contrast_weight
        self.variance_target: float = variance_target
        self.contrast_temperature: float = contrast_temperature
        self.last_reg_metrics: dict[str, float] = {}

        self.encoder: CharLanguageEncoder = CharLanguageEncoder(
            vocab_size=vocab_map.max_vocab_size,
            token_embd=token_embd,
            max_data_len=max_data_len,
            n_layer=n_layer_encode,
            head_nums=head_nums,
        )
        self.translator: LanguageTranslator = LanguageTranslator(
            src_dim=token_embd,
            latent_nums=latent_nums,
            latent_dim=latent_dim,
            n_layer=n_layer_translate,
            head_nums=head_nums,
        )
        self.language_blocks: EfficientLanguageBlocks = EfficientLanguageBlocks(
            latent_dim=latent_dim,
            latent_nums=latent_nums,
            n_layer=n_layer_language,
            head_nums=head_nums,
        )
        self.latent_predictor: LatentNextStepPredictor = LatentNextStepPredictor(
            latent_dim=latent_dim
        )
        self.latent_regularizer: LatentRegularizer = LatentRegularizer(
            inv_weight=latent_loss_weight,
            var_weight=latent_variance_weight,
            cov_weight=latent_covariance_weight,
            contrast_weight=latent_contrast_weight,
            var_target=variance_target,
            temperature=contrast_temperature,
        )
        self.vec_to_word: module.Vec2Word = module.Vec2Word(
            infer_embd_dim=latent_dim,
            token_dim=token_embd,
            vocab_size=vocab_map.max_vocab_size,
            forecast_steps=forecast_steps,
        )

        self.register_buffer(
            "infer_vec_weight",
            torch.arange(1, self.out_nums + 1, device=DEVICE).flip(0).view(1, -1)
            / self.out_nums,
        )  # (1, out_nums)，首个 forecast step 权重为 1，越靠后越小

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

        src = self.encoder(idx)  # (B, T, token_embd)
        latent = self.translator(src)  # (B, latent_nums, latent_dim)
        latent_out = self.language_blocks(latent)  # (B, latent_nums, latent_dim)
        logits = self.vec_to_word(latent_out)  # (B, out_nums, vocab_size)

        loss: torch.Tensor | None
        if targets is None:
            loss = None
        else:
            logits = logits.view(B * self.out_nums, -1)  #  (B * out_nums, vocab_size)
            targets = targets.view(-1)  # (B * out_nums,)
            loss = F.cross_entropy(logits, targets, reduction="none").view(
                B, -1
            )  # (B, out_nums)
            loss_weight = self.get_buffer("infer_vec_weight")  # (1, out_nums)
            loss = (loss * loss_weight).mean()

            pred = self.latent_predictor(latent_out[:, :-1])
            reg_loss, inv, var, cov, contrast = self.latent_regularizer(
                pred, latent[:, 1:], latent
            )
            self.last_reg_metrics = {
                "inv": float(inv.detach()),
                "var": float(var.detach()),
                "cov": float(cov.detach()),
                "contrast": float(contrast.detach()),
                "total": float(reg_loss.detach()),
            }
            loss = loss + reg_loss

        return logits, loss

    def generate(
        self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_data_len :]
            logits, _ = self(idx_cond)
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
    ) -> None:
        """随机采样上下文长度，累积 ``accum_steps`` 个 micro-batch 后执行一次参数更新。"""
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
