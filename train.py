import os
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
from loopnba_model import HybridLoopedLM
from dataset import get_tokenizer, HybridStreamLoader


def compute_loss(model: HybridLoopedLM, x: mx.array, y: mx.array, num_loops: int, aux_coef: float):
    logits, all_router_probs = model(x, num_loops=num_loops)

    # 1. 次トークン予測ロス
    ce_loss = nn.losses.cross_entropy(logits.astype(mx.float32), y, reduction="mean")

    # 2. MoE Load Balancing Loss
    aux_loss = mx.array(0.0, dtype=mx.float32)
    if all_router_probs:
        for probs in all_router_probs:
            p = probs.astype(mx.float32)
            num_experts = p.shape[-1]
            mean_probs = mx.mean(p, axis=(0, 1))
            aux_loss = aux_loss + num_experts * mx.sum(mean_probs * mean_probs)
        aux_loss = aux_loss / len(all_router_probs)

    total_loss = ce_loss + aux_coef * aux_loss
    return total_loss, (ce_loss, aux_loss)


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


def save_checkpoint(save_dir: str, tag: str, model: HybridLoopedLM, optimizer: optim.Muon, step: int, epoch: int):
    ckpt_dir = os.path.join(save_dir, tag)
    os.makedirs(ckpt_dir, exist_ok=True)

    # 1. モデル重み保存
    model.save_weights(os.path.join(ckpt_dir, "model.safetensors"))

    # 2. Optimizer状態保存
    flat_opt = dict(tree_flatten(optimizer.state))
    if flat_opt:
        mx.save_safetensors(os.path.join(ckpt_dir, "optimizer.safetensors"), flat_opt)

    # 3. 進行状況メタデータ保存
    with open(os.path.join(ckpt_dir, "state.json"), "w") as f:
        json.dump({"step": step, "epoch": epoch}, f)


def load_checkpoint(save_dir: str, tag: str, model: HybridLoopedLM, optimizer: optim.Muon) -> tuple[int, int]:
    ckpt_dir = os.path.join(save_dir, tag)
    state_path = os.path.join(ckpt_dir, "state.json")
    if not os.path.exists(state_path):
        return 0, 1

    with open(state_path, "r") as f:
        state = json.load(f)

    # 1. モデル重み復元
    model.load_weights(os.path.join(ckpt_dir, "model.safetensors"))

    # 2. Optimizer状態復元
    opt_path = os.path.join(ckpt_dir, "optimizer.safetensors")
    if os.path.exists(opt_path):
        loaded_opt = mx.load(opt_path)
        optimizer.state = tree_unflatten(list(loaded_opt.items()))

    start_step = state["step"] + 1
    current_epoch = state.get("epoch", 1)
    return start_step, current_epoch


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


def evaluate_val(model: HybridLoopedLM, val_batches: list, num_loops: int = 4) -> float:
    total_val = 0.0
    for vx, vy in val_batches:
        logits, _ = model(vx, num_loops=num_loops)
        loss = nn.losses.cross_entropy(logits.astype(mx.float32), vy, reduction="mean")
        mx.eval(loss)
        total_val += loss.item()
    return total_val / len(val_batches)


def generate_sample(
    model: HybridLoopedLM,
    tokenizer,
    max_seq_len: int,
    prompt: str = "In science and mathematics,",
    max_new_tokens: int = 40,
    num_loops: int = 4,
    temperature: float = 0.8,
) -> str:
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    x = mx.array([ids], dtype=mx.int32)

    for _ in range(max_new_tokens):
        x_cond = x[:, -max_seq_len:]
        logits, _ = model(x_cond, num_loops=num_loops)
        next_logits = logits[:, -1, :].astype(mx.float32) / max(temperature, 1e-5)
        next_token = mx.random.categorical(next_logits)[:, None]
        x = mx.concatenate([x, next_token], axis=1)
        mx.eval(x)

    return tokenizer.decode(x[0].tolist())


def train():
    m_cfg = ModelConfig()
    t_cfg = TrainConfig()
    os.makedirs(t_cfg.save_dir, exist_ok=True)

    # モデル初期化（bfloat16）
    model = HybridLoopedLM(m_cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    optimizer = build_optimizer(t_cfg)

    # Resume確認
    start_step = 0
    current_epoch = 1
    if t_cfg.resume:
        start_step, current_epoch = load_checkpoint(t_cfg.save_dir, "latest", model, optimizer)
        mx.eval(model.parameters(), optimizer.state)
        if start_step > 0:
            print(f"Resumed from checkpoint! Starting at Step {start_step} (Epoch {current_epoch})")

    tokenizer = get_tokenizer(t_cfg.tokenizer_name)

    # 学習用ローダーと独立したVal専用ローダー（seed=9999）から検証用4バッチを固定確保
    print("Preparing validation batches (seed=9999)...")
    val_iter = make_loader(tokenizer, t_cfg, seed=9999)
    val_batches = [next(val_iter) for _ in range(4)]
    del val_iter

    data_iter = make_loader(tokenizer, t_cfg, seed=t_cfg.seed + current_epoch - 1)
    loss_and_grad_fn = nn.value_and_grad(model, compute_loss)

    tokens_per_step = t_cfg.batch_size * t_cfg.seq_len * t_cfg.grad_accum_steps
    print(
        f"Target: {t_cfg.max_steps} steps (~{(t_cfg.max_steps * tokens_per_step) / 1e9:.2f}B tokens) | "
        f"Max Epochs: {t_cfg.num_epochs}"
    )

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
        total_ce = 0.0
        total_aux = 0.0

        for _ in range(t_cfg.grad_accum_steps):
            try:
                x, y = next(data_iter)
            except StopIteration:
                save_checkpoint(t_cfg.save_dir, f"epoch_{current_epoch}", model, optimizer, step, current_epoch)
                save_checkpoint(t_cfg.save_dir, "latest", model, optimizer, step, current_epoch)
                tqdm.write(f"Completed Epoch {current_epoch} at step {step}!")

                current_epoch += 1
                if current_epoch > t_cfg.num_epochs:
                    tqdm.write(f"Reached target num_epochs ({t_cfg.num_epochs}). Stopping training.")
                    return

                pbar.set_description(f"Ep {current_epoch}/{t_cfg.num_epochs}")
                data_iter = make_loader(tokenizer, t_cfg, seed=t_cfg.seed + current_epoch - 1)
                x, y = next(data_iter)

            (_, (ce_loss, aux_loss)), grads = loss_and_grad_fn(
                model, x, y, num_loops, t_cfg.aux_loss_coef
            )

            scaled_grads = tree_map(lambda g: g / t_cfg.grad_accum_steps, grads)
            if accum_grads is None:
                accum_grads = scaled_grads
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, scaled_grads)

            mx.eval(accum_grads, ce_loss, aux_loss)

            total_ce += ce_loss.item() / t_cfg.grad_accum_steps
            total_aux += aux_loss.item() / t_cfg.grad_accum_steps

        accum_grads, _ = optim.clip_grad_norm(accum_grads, max_norm=t_cfg.max_grad_norm)
        optimizer.update(model, accum_grads)
        mx.eval(model.parameters(), optimizer.state)

        dt = max(time.time() - step_t0, 1e-5)
        tok_per_sec = tokens_per_step / dt
        peak_gb = mx.get_peak_memory() / (1024 ** 3)
        seen_b = ((step + 1) * tokens_per_step) / 1e9

        pbar.set_postfix({
            "loss": f"{total_ce:.3f}",
            "aux": f"{total_aux:.2f}",
            "loop": num_loops,
            "seen": f"{seen_b:.3f}B",
            "tok/s": f"{tok_per_sec:.0f}",
            "mem": f"{peak_gb:.1f}G",
        })

        if (step + 1) % t_cfg.save_every == 0:
            val_loss = evaluate_val(model, val_batches, num_loops=m_cfg.default_loops)
            sample_text = generate_sample(
                model,
                tokenizer,
                max_seq_len=t_cfg.seq_len,
                prompt="In science and mathematics,",
                max_new_tokens=40,
                num_loops=m_cfg.default_loops,
            )

            save_checkpoint(t_cfg.save_dir, "latest", model, optimizer, step, current_epoch)
            if (step + 1) % (t_cfg.save_every * 10) == 0:
                save_checkpoint(t_cfg.save_dir, f"step_{step+1}", model, optimizer, step, current_epoch)

            tqdm.write(f"\n[Step {step+1}] Val Loss: {val_loss:.3f} | Seen: {seen_b:.3f}B")
            tqdm.write(f"[Sample] {sample_text!r}\n")

    save_checkpoint(t_cfg.save_dir, "final", model, optimizer, t_cfg.max_steps - 1, current_epoch)
    print("Training finished!")


if __name__ == "__main__":
    train()