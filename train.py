import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import time
import math
import random
import inspect
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map, tree_flatten, tree_unflatten
from tqdm import tqdm

from config import ModelConfig, TrainConfig
from loopnba_model import HybridLoopedDiffusionLM
from dataset import get_tokenizer, HybridStreamLoader


def make_diffusion_batch(x: mx.array, block_size: int = 16, mask_id: int = 0):
    """ブロックごとにランダムなマスク率 t ~ U(0.15, 1.0) で [MASK] 化する"""
    B, L = x.shape
    n_blocks = L // block_size
    t = mx.random.uniform(0.15, 1.0, shape=(B, n_blocks, 1))
    rand = mx.random.uniform(shape=(B, n_blocks, block_size))
    mask = (rand < t).reshape(B, L)
    noisy_x = mx.where(mask, mask_id, x)
    loss_weight = (1.0 / mx.broadcast_to(t, (B, n_blocks, block_size))).reshape(B, L)
    return noisy_x, mask, loss_weight


def compute_loss(model: HybridLoopedDiffusionLM, x: mx.array, num_loops: int):
    """巨大logitsのfloat32変換を避け、bfloat16のままCEを計算してメモリスパイクを抑制"""
    noisy_x, mask, loss_weight = make_diffusion_batch(x, model.block_size, model.mask_token_id)
    logits, layer_counts = model(x, noisy_x, num_loops=num_loops)

    per_tok_ce = nn.losses.cross_entropy(logits, x, reduction="none").astype(mx.float32)
    mask_f = mask.astype(mx.float32)
    ce_loss = mx.sum(per_tok_ce * loss_weight * mask_f) / mx.maximum(mx.sum(mask_f), 1.0)
    return ce_loss, layer_counts


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def build_optimizer(t_cfg: TrainConfig) -> optim.Muon:
    sig = inspect.signature(optim.Muon.__init__)
    kwargs = {
        "learning_rate": t_cfg.muon_lr,
        "weight_decay": t_cfg.weight_decay,
    }
    if "adamw_lr" in sig.parameters:
        kwargs["adamw_lr"] = t_cfg.adamw_lr
    return optim.Muon(**kwargs)


def save_checkpoint(save_dir: str, tag: str, model: HybridLoopedDiffusionLM, optimizer: optim.Muon, step: int, epoch: int):
    ckpt_dir = os.path.join(save_dir, tag)
    os.makedirs(ckpt_dir, exist_ok=True)
    model.save_weights(os.path.join(ckpt_dir, "model.safetensors"))

    flat_opt = dict(tree_flatten(optimizer.state))
    if flat_opt:
        mx.save_safetensors(os.path.join(ckpt_dir, "optimizer.safetensors"), flat_opt)

    with open(os.path.join(ckpt_dir, "state.json"), "w") as f:
        json.dump({"step": step, "epoch": epoch}, f)


def load_checkpoint(save_dir: str, tag: str, model: HybridLoopedDiffusionLM, optimizer: optim.Muon) -> tuple[int, int]:
    ckpt_dir = os.path.join(save_dir, tag)
    state_path = os.path.join(ckpt_dir, "state.json")
    if not os.path.exists(state_path):
        return 0, 1

    with open(state_path, "r") as f:
        state = json.load(f)

    model.load_weights(os.path.join(ckpt_dir, "model.safetensors"))

    opt_path = os.path.join(ckpt_dir, "optimizer.safetensors")
    if os.path.exists(opt_path):
        loaded_opt = mx.load(opt_path)
        optimizer.state = tree_unflatten(list(loaded_opt.items()))

    return state["step"] + 1, state.get("epoch", 1)


def make_loader(tokenizer, t_cfg: TrainConfig, seed: int):
    loader = HybridStreamLoader(
        tokenizer,
        batch_size=t_cfg.batch_size,
        seq_len=t_cfg.seq_len,
        edu_ratio=t_cfg.edu_ratio,
        cosmo_ratio=t_cfg.cosmo_ratio,
        seed=seed,
    )
    return iter(loader)


def evaluate_val(model: HybridLoopedDiffusionLM, val_batches: list, num_loops: int = 4) -> float:
    total_val = 0.0
    blk = model.block_size
    for vx in val_batches:
        B, L = vx.shape
        pattern = mx.concatenate([
            mx.zeros((1, 1, blk // 2), dtype=mx.bool_),
            mx.ones((1, 1, blk - blk // 2), dtype=mx.bool_),
        ], axis=-1)
        mask = mx.broadcast_to(pattern, (B, L // blk, blk)).reshape(B, L)
        noisy_vx = mx.where(mask, model.mask_token_id, vx)

        logits, _ = model(vx, noisy_vx, num_loops=num_loops)
        per_tok_ce = nn.losses.cross_entropy(logits, vx, reduction="none").astype(mx.float32)
        mask_f = mask.astype(mx.float32)
        loss = mx.sum(per_tok_ce * mask_f) / mx.maximum(mx.sum(mask_f), 1.0)
        mx.eval(loss)
        total_val += loss.item()
    return total_val / len(val_batches)


def generate_sample(
    model: HybridLoopedDiffusionLM,
    tokenizer,
    prompt: str = "In science and mathematics, the fundamental principle behind",
    num_blocks: int = 3,
    denoise_steps: int = 4,
    loops_per_step: int = 2,
) -> str:
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    blk = model.block_size
    rem = len(ids) % blk
    if rem != 0:
        ids = [model.mask_token_id] * (blk - rem) + ids

    prompt_tensor = mx.array([ids], dtype=mx.int32)
    out_ids = model.generate_diffusion(
        prompt_tensor,
        num_blocks_to_gen=num_blocks,
        denoise_steps=denoise_steps,
        loops_per_step=loops_per_step,
        temperature=0.8,
    )
    mx.eval(out_ids)
    clean_out = [t for t in out_ids[0].tolist() if t != model.mask_token_id]
    return tokenizer.decode(clean_out)


def train():
    # macOS のUI・カーソル操作用メモリ(35%)を死守するための上限ロック
    try:
        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        total_mem = info.get("memory_size", 0)
        if total_mem > 0 and hasattr(mx, "set_memory_limit"):
            mx.set_memory_limit(int(total_mem * 0.65))
    except Exception:
        pass

    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(512 * 1024 * 1024)

    m_cfg = ModelConfig()
    t_cfg = TrainConfig()
    save_dir = t_cfg.save_dir
    os.makedirs(save_dir, exist_ok=True)

    model = HybridLoopedDiffusionLM(m_cfg)
    model.set_dtype(mx.bfloat16)
    for layer in model.core_layers:
        layer.moe.expert_bias = layer.moe.expert_bias.astype(mx.float32)
    mx.eval(model.parameters())

    optimizer = build_optimizer(t_cfg)

    start_step = 0
    current_epoch = 1
    if t_cfg.resume:
        start_step, current_epoch = load_checkpoint(save_dir, "latest", model, optimizer)
        mx.eval(model.parameters(), optimizer.state)
        if start_step > 0:
            print(f"Resumed Diffusion checkpoint! Starting at Step {start_step} (Epoch {current_epoch})")

    tokenizer = get_tokenizer(t_cfg.tokenizer_name)

    # ストリームの2重オープンを避けるため、1本のストリームから先頭4バッチを検証用に確保
    data_iter = make_loader(tokenizer, t_cfg, seed=t_cfg.seed + current_epoch - 1)
    print("Preparing validation batches from stream...")
    val_batches = [next(data_iter) for _ in range(4)]

    loss_and_grad_fn = nn.value_and_grad(model, compute_loss)

    tokens_per_step = t_cfg.batch_size * t_cfg.seq_len * t_cfg.grad_accum_steps
    print(
        f"[Sparse MoE + Block Diffusion] Target: {t_cfg.max_steps} steps "
        f"(~{(t_cfg.max_steps * tokens_per_step) / 1e9:.2f}B tokens) | Block Size: {model.block_size}"
    )

    model.train()
    pbar = tqdm(
        range(start_step, t_cfg.max_steps),
        initial=start_step,
        total=t_cfg.max_steps,
        desc=f"Ep {current_epoch}/{t_cfg.num_epochs}",
        dynamic_ncols=True,
    )

    for step in pbar:
        step_t0 = time.time()
        lr = get_lr(step, t_cfg.warmup_steps, t_cfg.max_steps, t_cfg.muon_lr, t_cfg.min_muon_lr)
        optimizer.learning_rate = lr

        num_loops = random.randint(t_cfg.min_train_loops, t_cfg.max_train_loops)

        accum_grads = None
        accum_counts = [mx.zeros((m_cfg.num_routed_experts,), dtype=mx.float32) for _ in model.core_layers]
        total_ce = 0.0

        for _ in range(t_cfg.grad_accum_steps):
            try:
                x = next(data_iter)
            except StopIteration:
                save_checkpoint(save_dir, f"epoch_{current_epoch}", model, optimizer, step, current_epoch)
                save_checkpoint(save_dir, "latest", model, optimizer, step, current_epoch)
                tqdm.write(f"Completed Epoch {current_epoch} at step {step}!")

                current_epoch += 1
                if current_epoch > t_cfg.num_epochs:
                    tqdm.write(f"Reached target num_epochs ({t_cfg.num_epochs}). Stopping training.")
                    return

                pbar.set_description(f"Ep {current_epoch}/{t_cfg.num_epochs}")
                data_iter = make_loader(tokenizer, t_cfg, seed=t_cfg.seed + current_epoch - 1)
                x = next(data_iter)

            (ce_loss, layer_counts), grads = loss_and_grad_fn(model, x, num_loops)

            scaled_grads = tree_map(lambda g: g / t_cfg.grad_accum_steps, grads)
            if accum_grads is None:
                accum_grads = scaled_grads
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, scaled_grads)

            accum_counts = [ac + lc for ac, lc in zip(accum_counts, layer_counts)]
            mx.eval(accum_grads, ce_loss, *accum_counts)

            total_ce += ce_loss.item() / t_cfg.grad_accum_steps

        # 1. 重み更新
        accum_grads, _ = optim.clip_grad_norm(accum_grads, max_norm=t_cfg.max_grad_norm)
        optimizer.update(model, accum_grads)

        # 2. DeepSeek-V3 動的バイアス更新（Loss-Free Balancing）
        model.update_moe_biases(accum_counts, t_cfg.bias_update_rate)
        mx.eval(model.parameters(), optimizer.state)

        imbalance = max(
            (mx.max(c) / mx.maximum(mx.mean(c), 1e-5)).item() for c in accum_counts
        )

        dt = max(time.time() - step_t0, 1e-5)
        tok_per_sec = tokens_per_step / dt
        peak_gb = mx.get_peak_memory() / (1024 ** 3)
        seen_b = ((step + 1) * tokens_per_step) / 1e9

        pbar.set_postfix({
            "loss": f"{total_ce:.3f}",
            "imb": f"{imbalance:.2f}x",
            "loop": num_loops,
            "seen": f"{seen_b:.3f}B",
            "tok/s": f"{tok_per_sec:.0f}",
            "mem": f"{peak_gb:.1f}G",
        })

        if (step + 1) % t_cfg.save_every == 0:
            model.eval()
            val_loss = evaluate_val(model, val_batches, num_loops=m_cfg.default_loops)
            sample_text = generate_sample(model, tokenizer, num_blocks=3, denoise_steps=4, loops_per_step=2)
            model.train()
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()

            save_checkpoint(save_dir, "latest", model, optimizer, step, current_epoch)
            if (step + 1) % (t_cfg.save_every * 10) == 0:
                save_checkpoint(save_dir, f"step_{step+1}", model, optimizer, step, current_epoch)

            tqdm.write(f"\n[Step {step+1}] Val Loss: {val_loss:.3f} | Imbalance: {imbalance:.2f}x | Seen: {seen_b:.3f}B")
            tqdm.write(f"[Diffusion Sample] {sample_text!r}\n")

    save_checkpoint(save_dir, "final", model, optimizer, t_cfg.max_steps - 1, current_epoch)
    print("Training finished!")


if __name__ == "__main__":
    train()