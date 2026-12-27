import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from preprocess.reader import iter_file_texts
from shared.data import CharacterMapper, get_batch
from shared.model_base import LLM_ModelBase
from shared.module import *
from shared.paths import PROJECT_ROOT

device = "cuda" if torch.cuda.is_available() else "cpu"


class GPTLanguageModel(LLM_ModelBase):
    def __init__(
        self,
        vocab_map: CharacterMapper,
        n_embd: int,
        num_q_heads: int,
        num_kv_heads: int | None,
        head_dim: int,
        n_layer: int,
        block_size: int,
    ):
        super().__init__(vocab_map=vocab_map, out_nums=block_size)
        self.block_size: int = block_size
        self.mapper: CharacterMapper = vocab_map
        num_kv_heads = num_q_heads if num_kv_heads is None else num_kv_heads
        # each token directly reads off the logits for the next token from a lookup table
        self.embedder: CharacterEmbedder = CharacterEmbedder(
            vocab_size=vocab_map.max_vocab_size, n_embd=n_embd
        )
        self.blocks: nn.Sequential = nn.Sequential(
            *[
                CausalTransformerBlock(
                    n_embd=n_embd,
                    num_q_heads=num_q_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                )
                for _ in range(n_layer)
            ]
        )
        # self.layer_norm = nn.LayerNorm(n_embd)  # final layer norm
        self.vec_to_word: nn.Linear = nn.Linear(n_embd, vocab_map.max_vocab_size)

        self.register_buffer("loss_weight", torch.arange(block_size) / block_size)

        # better init, not covered in the original GPT video, but important, will cover in followup video
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape

        x = self.embedder(idx)  # (B,T,C)
        x = self.blocks(x)  # (B,T,C)
        # x = self.layer_norm(x)  # (B,T,C)
        logits = self.vec_to_word(x)  # (B,T,vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets, reduction="none").view(B, T)
            loss = loss * self.get_buffer("loss_weight")[:T]
            loss = loss.mean()

        return logits, loss

    def _target_offset_func(self, block_size: int) -> int:
        return 1

    def generate(
        self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0
    ) -> torch.Tensor:
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # crop idx to the last block_size tokens
            idx_cond = idx[:, -self.block_size :]
            # get the predictions
            logits, _ = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :]  # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits / temperature, dim=-1)  # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        return idx


if __name__ == "__main__":
    # hyperparameters
    block_size = 256  # what is the maximum context length for predictions?
    batch_size = 128  # how many independent sequences will we process in parallel?
    learning_rate = 1e-4
    save_iters = 10000
    eval_interval = 500
    eval_iters = 10
    # ------------
    current_dir = Path(__file__).resolve().parent
    os.chdir(current_dir)
    writer = SummaryWriter("/root/tf-logs/nanoGPT")

    entries = [text for _, text in iter_file_texts(PROJECT_ROOT / "inputs")]
    split_idx = int(len(entries) * 0.9)
    text_train = "\n".join(entries[:split_idx])
    text_val = "\n".join(entries[split_idx:])
    # here are all the unique characters that occur in this text

    chars: list[str] = sorted(set(text_train + text_val))
    character_mapper = CharacterMapper(chars_in=chars)

    print("vocab size:", character_mapper.max_vocab_size)
    # model = GPTLanguageModel(
    #     character_mapper,
    #     n_embd=64,
    #     num_q_heads=4,
    #     num_kv_heads=4,
    #     head_dim=16,
    #     n_layer=4,
    #     block_size=block_size,
    # ).to(device)
    model: GPTLanguageModel = torch.load("model.pth", weights_only=False).to(device)

    # Train and test splits（按条目封装为 list[torch.Tensor]）
    train_data: list[torch.Tensor] = [
        torch.tensor(
            character_mapper.encode(text_train), dtype=torch.long, device=device
        )
    ]
    val_data: list[torch.Tensor] = [
        torch.tensor(character_mapper.encode(text_val), dtype=torch.long, device=device)
    ]

    # print the number of parameters in the model
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters")

    # create a PyTorch optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    iter_n = 0
    while True:
        for _ in range(save_iters):
            iter_n += 1
            # every once in a while evaluate the loss on train and val sets
            if iter_n % eval_interval == 0 or iter_n == save_iters - 1:
                losses = model.estimate_loss(
                    block_size_range=(block_size, block_size),
                    batch_size=batch_size,
                    eval_iters=eval_iters,
                    train_data=train_data,
                    val_data=val_data,
                )

                print(
                    f"step {iter_n}:\t train loss {losses['train']:.2f},\t val loss {losses['val']:.2f}"
                )
                writer.add_scalar("Loss/train", losses["train"], iter_n)
                writer.add_scalar("Loss/val", losses["val"], iter_n)

            # sample a batch of data
            xb, yb = get_batch(
                data=train_data,
                block_size=block_size,
                batch_size=batch_size,
                target_len=block_size,
                target_offset=1,
            )

            # evaluate the loss
            logits, loss = model(xb, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        torch.save(model, "model.pth")
