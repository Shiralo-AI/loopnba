import json
import math
import random
import time
from pathlib import Path
from typing import Iterator, List

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer

from config import ModelConfig, TrainConfig
from loopnba_model import HybridLoopedDiffusionLM


class SimpleMuon(optim.Optimizer):
    """mlx.optimizers.Muon が未搭載の環境向け Newton-Schulz 直交化 Muon"""
    def __init__(self, learning_rate: float = 2e-3, momentum: float = 0.95, ns_steps: int = 5):
        super().__init__()
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.ns_steps = ns_steps

    def init_single(self, parameter: mx.array, state: dict):
        state["v"] = mx.zeros_like(parameter)

    def _zeropower_via_newtonschulz5(self, G: mx.array) -> mx.array:
        a, b, c = 3.4445, -4.7750, 2.0315
        X = G.astype(mx.bfloat16)
        transposed = False
        if X.shape[0] > X.shape[1]:
            X = X.T
            transposed = True
        X = X / (mx.linalg.norm(X) + 1e-7)
        for _ in range(self.ns_steps):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        if transposed:
            X = X.T
        return X.astype(G.dtype)

    def apply_single(self, gradient: mx.array, parameter: mx.array, state: dict):
        v = self.momentum * state["v"] + gradient
        state["v"] = v
        g = gradient + self.momentum * v
        if g.ndim == 2 and min(g.shape) >= 8:
            orth = self._zeropower_via_newtonschulz5(g)
            scale = max(1.0, g.shape[0] / g.shape[1]) ** 0.5
            return parameter - self.learning_rate * scale * orth
        return parameter - self.learning_rate * g


def build_optimizer(model: HybridLoopedDiffusionLM, cfg: TrainConfig):
    """2D隠れ層重みはMuon、埋め込み・1DパラメータはAdamWで最適化"""
    MuonCls = getattr(optim, "Muon", SimpleMuon)
    muon_opt = MuonCls(learning_rate=cfg.muon_lr)
    adamw_opt = optim.AdamW(learning_rate=cfg.adamw_lr, weight_decay=cfg.weight_decay)

    def is_muon_param(path: str, param: mx.array) -> bool:
        if param.ndim != 2 or min(param.shape) < 8:
            return False
        if "embed" in path or "lm_head" in path or "step_emb" in path:
            return False
        return True

    return optim.MultiOptimizer(
        optimizers=[muon_opt, adamw_opt],
        filters=[is_muon_param],
    )


def get_lr_scale(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return max(0.05, (step + 1) / max(1, cfg.warmup_steps))
    progress = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps))
    min_ratio = cfg.min_muon_lr / cfg.muon_lr
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def create_token_stream(tokenizer, chunk_len: int, cfg: TrainConfig, epoch_seed: int) -> Iterator[List[int]]:
    """FineWeb-Edu (75%) + Cosmopedia (25%) のストリーミング・トークンチャンク生成器"""
    rng = random.Random(epoch_seed)
    edu_ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    edu_ds = edu_ds.shuffle(seed=epoch_seed, buffer_size=4096)

    try:
        cosmo_ds = load_dataset("HuggingFaceTB/cosmopedia", name="stories", split="train", streaming=True)
    except Exception:
        cosmo_ds = load_dataset("HuggingFaceTB/cosmopedia-100k", split="train", streaming=True)
    cosmo_ds = cosmo_ds.shuffle(seed=epoch_seed + 1, buffer_size=4096)

    edu_iter = iter(edu_ds)
    cosmo_iter = iter(cosmo_ds)
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 2
    buf: List[int] = []

    while True:
        use_edu = rng.random() < cfg.edu_ratio
        try:
            row = next(edu_iter if use_edu else cosmo_iter)
        except StopIteration:
            if use_edu:
                edu_iter = iter(edu_ds)
                row = next(edu_iter)
            else:
                cosmo_iter = iter(cosmo_ds)
                row = next(cosmo_iter)

        text = row.get("text", "")
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        ids.append(eos_id)
        buf.extend(ids)

        while len(buf) >= chunk_len:
            yield buf[:chunk_len]
            buf = buf[chunk_len:]


def evaluate_and_sample(
    model: HybridLoopedDiffusionLM,
    tokenizer,
    val_batches: List[mx.array],
    model_cfg: ModelConfig,
    step: int,
    seen_tokens: int,
    last_imb: float,
):
    model.eval()
    val_losses = []
    H = model_cfg.draft_horizon
    for chunk_ids in val_batches:
        L = chunk_ids.shape[1] - H
        logits_list, _ = model(chunk_ids[:, :L], num_loops=model_cfg.default_loops)
        # 標準の次トークン予測 Val Loss (PPL = exp(Val Loss))
        ce = nn.losses.cross_entropy(logits_list[0], chunk_ids[:, 1 : L + 1], reduction="mean")
        mx.eval(ce)
        val_losses.append(float(ce.item()))

    avg_val_loss = sum(val_losses) / max(1, len(val_losses))
    ppl = math.exp(min(avg_val_loss, 20.0))
    print(f"\n[Step {step}] Val Loss: {avg_val_loss:.3f} (PPL: {ppl:.1f}) | Imbalance: {last_imb:.2f}x | Seen: {seen_tokens / 1e9:.3f}B")

    prompt_text = "In science and mathematics, the fundamental principle behind"
    p_ids = tokenizer.encode(prompt_text, add_special_tokens=True)

    out_ids = model.generate_diffusion(
        mx.array([p_ids], dtype=mx.int32),
        max_new_tokens=48,
        loops_per_step=4,
        temperature=0.7,
        halt_threshold=0.6,
        accept_threshold=0.55,
    )
    mx.eval(out_ids)
    sample_text = tokenizer.decode(out_ids[0].tolist(), skip_special_tokens=True)
    print(f"[SSM Draft Sample] {repr(sample_text)}\n")
    model.train()


def save_checkpoint(
    model: HybridLoopedDiffusionLM,
    save_dir: Path,
    step: int,
    epoch: int,
    seen_tokens: int,
):
    save_dir.mkdir(parents=True, exist_ok=True)
    weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(save_dir / "latest.safetensors"), weights)
    if step % 2000 == 0:
        mx.save_safetensors(str(save_dir / f"step_{step}.safetensors"), weights)

    meta = {"step": step, "epoch": epoch, "seen_tokens": seen_tokens}
    (save_dir / "latest_state.json").write_text(json.dumps(meta, indent=2))


def main():
    model_cfg = ModelConfig()
    train_cfg = TrainConfig()
    mx.random.seed(train_cfg.seed)
    random.seed(train_cfg.seed)

    tokenizer = AutoTokenizer.from_pretrained(train_cfg.tokenizer_name)
    model = HybridLoopedDiffusionLM(model_cfg)
    model.set_dtype(mx.bfloat16)
    for layer in model.core_layers:
        layer.moe.expert_bias = layer.moe.expert_bias.astype(mx.float32)
    mx.eval(model.parameters())

    total_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"[Pure Looped Mamba-2 MoE + Multi-Token Draft] Target: {train_cfg.max_steps} steps (~2.01B tokens) | Params: {total_params / 1e6:.2f}M")

    optimizer = build_optimizer(model, train_cfg)
    save_dir = Path(train_cfg.save_dir)

    start_step = 0
    start_epoch = 0
    seen_tokens = 0
    if train_cfg.resume and (save_dir / "latest.safetensors").exists():
        model.load_weights(str(save_dir / "latest.safetensors"), strict=False)
        for layer in model.core_layers:
            layer.moe.expert_bias = layer.moe.expert_bias.astype(mx.float32)
        mx.eval(model.parameters())
        state_file = save_dir / "latest_state.json"
        if state_file.exists():
            meta = json.loads(state_file.read_text())
            start_step = meta.get("step", 0)
            start_epoch = meta.get("epoch", 0)
            seen_tokens = meta.get("seen_tokens", 0)
        print(f"Resumed from step {start_step} (seen={seen_tokens / 1e9:.3f}B)")

    chunk_len = train_cfg.seq_len + model_cfg.draft_horizon
    val_stream = create_token_stream(tokenizer, chunk_len, train_cfg, epoch_seed=9999)
    val_batches = []
    for _ in range(8):
        seqs = [next(val_stream) for _ in range(train_cfg.batch_size)]
        val_batches.append(mx.array(seqs, dtype=mx.int32))

    def loss_fn(model, chunk_ids, loops):
        return model.compute_loss_with_halt(chunk_ids, num_loops=loops)

    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)

    step = start_step
    last_imb = 1.0
    tokens_per_step = train_cfg.batch_size * train_cfg.grad_accum_steps * train_cfg.seq_len

    for epoch in range(start_epoch, train_cfg.num_epochs):
        if step >= train_cfg.max_steps:
            break

        train_stream = create_token_stream(tokenizer, chunk_len, train_cfg, epoch_seed=train_cfg.seed + epoch)
        pbar = tqdm(
            range(step, train_cfg.max_steps),
            initial=step,
            total=train_cfg.max_steps,
            desc=f"Ep {epoch + 1}/{train_cfg.num_epochs}",
        )

        for _ in pbar:
            if step >= train_cfg.max_steps:
                break

            t0 = time.perf_counter()
            lr_scale = get_lr_scale(step, train_cfg)
            optimizer.optimizers[0].learning_rate = train_cfg.muon_lr * lr_scale
            optimizer.optimizers[1].learning_rate = train_cfg.adamw_lr * lr_scale

            loops = random.randint(train_cfg.min_train_loops, train_cfg.max_train_loops)
            accum_grads = None
            accum_counts = [
                mx.zeros((model_cfg.max_loops, model_cfg.num_routed_experts), dtype=mx.float32)
                for _ in model.core_layers
            ]
            step_loss = 0.0

            for _ in range(train_cfg.grad_accum_steps):
                seqs = [next(train_stream) for _ in range(train_cfg.batch_size)]
                chunk_ids = mx.array(seqs, dtype=mx.int32)

                (loss, layer_counts), grads = loss_and_grad_fn(model, chunk_ids, loops)

                if accum_grads is None:
                    accum_grads = grads
                else:
                    accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)

                for idx in range(len(accum_counts)):
                    accum_counts[idx] = accum_counts[idx] + layer_counts[idx]

                mx.eval(loss, accum_grads, accum_counts)
                step_loss += float(loss.item()) / train_cfg.grad_accum_steps

            accum_grads = tree_map(lambda g: g / train_cfg.grad_accum_steps, accum_grads)
            accum_grads, _ = optim.clip_grad_norm(accum_grads, train_cfg.max_grad_norm)
            optimizer.update(model, accum_grads)
            model.update_moe_biases(accum_counts, train_cfg.bias_update_rate)
            mx.eval(model.parameters(), optimizer.state)

            imbs = []
            for counts in accum_counts:
                active_counts = mx.sum(counts[: train_cfg.max_train_loops], axis=0)
                imb_val = float((mx.max(active_counts) / mx.maximum(mx.mean(active_counts), 1e-5)).item())
                imbs.append(imb_val)
            last_imb = sum(imbs) / len(imbs)

            step += 1
            seen_tokens += tokens_per_step
            dt = max(time.perf_counter() - t0, 1e-6)
            tok_per_sec = int(tokens_per_step / dt)
            mem_gb = mx.get_active_memory() / 1e9

            if step % train_cfg.log_every == 0 or step == 1:
                pbar.set_postfix(
                    loss=f"{step_loss:.3f}",
                    imb=f"{last_imb:.2f}x",
                    loop=loops,
                    seen=f"{seen_tokens / 1e9:.3f}B",
                    **{"tok/s": tok_per_sec, "mem": f"{mem_gb:.1f}G"},
                )

            if step % train_cfg.save_every == 0:
                save_checkpoint(model, save_dir, step, epoch, seen_tokens)
                evaluate_and_sample(
                    model, tokenizer, val_batches, model_cfg, step, seen_tokens, last_imb
                )
                mx.clear_cache()


if __name__ == "__main__":
    main()