import pickle

from shared import model_env
from shared.data import CharacterMapper
from shared.paths import DATA_BUFFER, PROJECT_ROOT

from .llm_translator import LLMTranslatorModel


def train() -> None:
    model_dir = PROJECT_ROOT / "llm_translator" / "model"
    data_dir = DATA_BUFFER / "pretrain_t2t_mini"
    # hyperparameters
    load_model = False  # True 时从 model_dir 中 iter 最大的 checkpoint 断点续训；旧结构不兼容
    # ------------
    train_env = model_env.TrainEnv()
    train_env.setup_tensorboard(PROJECT_ROOT / "tf-logs" / "llm_translator")

    if load_model == False:
        with (data_dir / "character_mapper.pkl").open("rb") as f:
            character_mapper: CharacterMapper = pickle.load(f)
        model = LLMTranslatorModel(
            character_mapper,
            n_embd=192,
            head_nums=4,
            n_layer_encode=2,
            n_layer_decode=4,
            max_latent_len=64,
            max_data_len=128,
            stop_threshold=0.5,
            stop_warmup_iters=2000,
            stop_cost=0.5,
            stop_mask_temperature=4.0,
            latent_variance_weight=0.1,
            latent_covariance_weight=0.01,
            latent_norm_weight=0.0,
            variance_target=0.2,
            human_stop_weight=0.1,
        )
        train_env.set_model(model)
    else:
        train_env.load_latest_model(save_dir=model_dir)
    train_env.model_summary(input_size=(1, 128))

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
        batch_size=16,  # 第二段在完整上下文上输出词表分布，单批显存需求高于旧结构
        eval_iters=10,
        max_data_len=128,
        save_dir=model_dir,
        accum_steps=32,  # 有效 batch = 16 * 32 = 512
        eval_batch_size=8,
    )


if __name__ == "__main__":
    train()
