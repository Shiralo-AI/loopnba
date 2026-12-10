from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 32768  # 64 × 512 (2^15)
    dim: int = 896
    # Mamba-2 (入口・出口)
    mamba_layers_in: int = 2
    mamba_layers_out: int = 2
    mamba_expand: int = 2
    mamba_head_dim: int = 64
    mamba_d_state: int = 64
    mamba_n_groups: int = 4
    mamba_d_conv: int = 4
    mamba_chunk_size: int = 64
    # Looping Core (中央)
    core_layers: int = 4
    max_loops: int = 8
    default_loops: int = 4
    n_heads: int = 14
    n_kv_heads: int = 2
    # MoE
    moe_hidden_dim: int = 1280
    num_shared_experts: int = 2
    num_routed_experts: int = 14
    top_k: int = 2
    norm_eps: float = 1e-5


@dataclass
class TrainConfig:
    # トークナイザ・データ
    tokenizer_name: str = "TinyLlama/TinyLlama_v1.1"
    edu_ratio: float = 0.75
    cosmo_ratio: float = 0.25
    seq_len: int = 512
    seed: int = 42

    # バッチ・メモリ安全設定（実効バッチサイズ = 2 * 16 = 32 / 16,384 tok/step）
    batch_size: int = 8
    grad_accum_steps: int = 14

    # ループ回数サンプリング
    min_train_loops: int = 2
    max_train_loops: int = 6

    # Optimizer (Muon)
    muon_lr: float = 3e-3
    min_muon_lr: float = 3e-4
    adamw_lr: float = 3e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    aux_loss_coef: float = 0.01

    # Chinchilla最適（約6Bトークン = 366,000 steps）＆ Epoch・Resume設定
    num_epochs: int = 10            # データセット周回上限（いずれか到達で終了）
    max_steps: int = 52000       # 57,344 tok/step × 52,000 = 約2.98Bトークン
    warmup_steps: int = 600      # 長期学習向けにウォームアップ延長
    log_every: int = 10
    save_every: int = 200
    save_dir: str = "checkpoints"
    resume: bool = True             # Trueならcheckpoints/latestから自動再開