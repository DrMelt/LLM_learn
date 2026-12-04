import pickle
from pathlib import Path

import torch

from shared import model_env
from shared.data import CharacterMapper
from shared.paths import DATA_BUFFER, PROJECT_ROOT

from .llm_recurrent import LLMRecurrentModel


def train() -> None:
    model_dir = PROJECT_ROOT / "llm_recurrent" / "model"
    torch.set_float32_matmul_precision("high")
    # hyperparameters
    load_model = False
    model_path = model_dir / "model.pth"
    # ------------
    train_env = model_env.TrainEnv()
    train_env.setup_tensorboard(Path("/root/tf-logs/llm_recurrent"))

    if load_model == False:
        with (DATA_BUFFER / "character_mapper.pkl").open("rb") as f:
            character_mapper: CharacterMapper = pickle.load(f)
        model = LLMRecurrentModel(
            character_mapper,
            token_embd=128,
            head_nums=4,
            head_size=64,
            n_layer=4,
            infer_vec_nums=32,
            infer_dim=256,
            out_nums=4,
        )
        train_env.set_model(model)
    else:
        train_env.load_model(model_path=model_path)
    train_env.model_summary(input_size=(1, 512))

    train_env.setup_optimizers(
        learning_rate=1e-4,
        warmup_iters=4096,
        cos_T_0=1024 * 16,
        cos_T_mult=2,
        cos_eta_min=1e-6,
    )

    train_env.load_data(
        DATA_BUFFER / "train_data.pt",
        DATA_BUFFER / "val_data.pt",
    )

    train_env.train_loop(
        save_iters=10000,
        eval_interval=1000,
        batch_size=256,
        eval_iters=10,
        max_data_len=512,
        save_dir=model_dir,
    )


if __name__ == "__main__":
    train()
