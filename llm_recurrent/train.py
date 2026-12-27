import pickle

import torch

from shared import model_env
from shared.data import CharacterMapper
from shared.paths import DATA_BUFFER, PROJECT_ROOT

from .llm_recurrent import LLMRecurrentModel


def train() -> None:
    model_dir = PROJECT_ROOT / "llm_recurrent" / "model"
    data_dir = DATA_BUFFER / "wikitext-103-raw"
    torch.set_float32_matmul_precision("high")
    # hyperparameters
    load_model = False  # True 时从 model_dir 中 iter 最大的 checkpoint 断点续训
    # ------------
    train_env = model_env.TrainEnv()
    train_env.setup_tensorboard(PROJECT_ROOT / "tf-logs" / "llm_recurrent")

    if load_model == False:
        with (data_dir / "character_mapper.pkl").open("rb") as f:
            character_mapper: CharacterMapper = pickle.load(f)
        model = LLMRecurrentModel(
            character_mapper,
            token_embd=128,
            num_q_heads=4,
            num_kv_heads=4,
            head_dim=64,
            n_layer=4,
            infer_vec_nums=32,
            infer_dim=256,
            out_nums=4,
        )
        train_env.set_model(model)
    else:
        train_env.load_latest_model(save_dir=model_dir)
    train_env.model_summary(input_size=(1, 512))

    train_env.setup_optimizers(
        learning_rate=1e-4,
        warmup_iters=4096,
        cos_T_0=1024 * 16,
        cos_T_mult=2,
        cos_eta_min=1e-6,
    )

    train_env.load_data(
        data_dir / "train_data.pt",
        data_dir / "val_data.pt",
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
