import pickle

from shared import model_env
from shared.data import CharacterMapper
from shared.paths import DATA_BUFFER, PROJECT_ROOT

from .llm_translator import LLMTranslatorModel


def train() -> None:
    model_dir = PROJECT_ROOT / "llm_translator" / "model"
    data_dir = DATA_BUFFER / "pretrain_t2t_mini"
    # hyperparameters
    load_model = False  # True 时从 model_dir 中 iter 最大的 checkpoint 断点续训
    # ------------
    train_env = model_env.TrainEnv()
    train_env.setup_tensorboard(PROJECT_ROOT / "tf-logs" / "llm_translator")

    if load_model == False:
        with (data_dir / "character_mapper.pkl").open("rb") as f:
            character_mapper: CharacterMapper = pickle.load(f)
        model = LLMTranslatorModel(
            character_mapper,
            token_embd=192,
            latent_dim=384,
            head_nums=4,
            n_layer_encode=2,
            n_layer_translate=2,
            n_layer_language=4,
            latent_nums=32,
            forecast_steps=4,
            max_data_len=512,
            latent_loss_weight=0.1,
            latent_variance_weight=0.1,
            latent_covariance_weight=0.01,
            latent_contrast_weight=0.1,
            variance_target=0.2,
            contrast_temperature=0.1,
        )
        train_env.set_model(model)
    else:
        train_env.load_latest_model(save_dir=model_dir)
    train_env.model_summary(input_size=(1, 512))

    train_env.setup_optimizers(
        learning_rate=2e-4,
        warmup_iters=4096,
        cos_T_0=1024 * 16,
        cos_T_mult=2,
        cos_eta_min=1e-7,
    )

    train_env.load_data(
        data_dir / "train_data.pt",
        data_dir / "val_data.pt",
    )

    train_env.train_loop(
        save_iters=10000,
        eval_interval=1000,
        batch_size=128,  # 单 micro-batch 的批大小，显存峰值约 3.5 GiB
        eval_iters=10,
        max_data_len=512,
        save_dir=model_dir,
        accum_steps=4,  # 梯度累积步数，有效 batch = 128 * 4 = 512
        eval_batch_size=32,  # 评估用更小的批，避免评估阶段显存峰值
    )


if __name__ == "__main__":
    train()
