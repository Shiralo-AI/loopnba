from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 32768  # 64 × 512 (2^15)
    dim: int = 512
    # Pure Mamba-2 + MoE Looped Core（Attentionゼロ・KVキャッシュ0バイト）
    mamba_expand: int = 2
    mamba_head_dim: int = 64
    mamba_d_state: int = 64
    mamba_n_groups: int = 4
    mamba_d_conv: int = 4
    mamba_chunk_size: int = 64
    # Looping Core（4層の Mamba-2 + MoE を反復）
    core_layers: int = 4
    max_loops: int = 8
    default_loops: int = 3
    # Multi-Token Diffusion Draft（同時に未来4トークンを下書き＆ループ推敲）
    draft_horizon: int = 4
    draft_top_k: int = 32
    # MoE (Loss-Free Balancing / 総パラメータ 約106M)
    moe_hidden_dim: int = 768
    num_shared_experts: int = 1
    num_routed_experts: int = 12
    top_k: int = 2
    norm_eps: float = 1e-5
    # 動的打ち切り（Halt / PonderNet正則化）
    halt_prior_p: float = 0.35
    halt_kl_weight: float = 0.02


@dataclass
class TrainConfig:
    # トークナイザ・データ
    tokenizer_name: str = "TinyLlama/TinyLlama_v1.1"
    edu_ratio: float = 0.75
    cosmo_ratio: float = 0.25
    seq_len: int = 512
    seed: int = 42

    # バッチ設定（実効バッチ = 4 * 28 = 112 / 57,344 tok/step・メモリ省エネ設計）
    batch_size: int = 4
    grad_accum_steps: int = 28

    # ループ回数サンプリング（学習時は1〜3回で高速化し、推論時に深く回す）
    min_train_loops: int = 1
    max_train_loops: int = 3

    # Optimizer (Muon) & Loss-Free MoE バイアス更新率
    muon_lr: float = 2e-3
    min_muon_lr: float = 2e-4
    adamw_lr: float = 4e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    bias_update_rate: float = 2e-3

    # 100Mモデル Chinchilla最適（57,344 tok/step × 35,000 = 約2.01Bトークン）
    num_epochs: int = 10
    max_steps: int = 35000
    warmup_steps: int = 500
    log_every: int = 10
    save_every: int = 200
    save_dir: str = "checkpoints_100m"
    resume: bool = True