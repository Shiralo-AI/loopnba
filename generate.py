import argparse
import time
from pathlib import Path
import mlx.core as mx
from transformers import AutoTokenizer

from config import ModelConfig, TrainConfig
from loopnba_model import HybridLoopedDiffusionLM


def find_latest_checkpoint(save_dir: str) -> str:
    """save_dir 内の最新チェックポイント（.safetensors / .npz）を自動検出"""
    base = Path(save_dir)
    if not base.exists():
        raise FileNotFoundError(f"チェックポイントフォルダが見つかりません: {save_dir}")

    for ext in ("safetensors", "npz"):
        latest_file = base / f"latest.{ext}"
        if latest_file.exists():
            return str(latest_file)

    candidates = [
        p for p in base.rglob("*")
        if p.suffix in (".safetensors", ".npz") and "opt" not in p.name.lower()
    ]
    if not candidates:
        raise FileNotFoundError(f"{save_dir} 内にモデル重みファイルが見つかりません。")

    latest = max(candidates, key=lambda p: p.stat().st_mtime)
    return str(latest)


def load_model(ckpt_path: str, model_cfg: ModelConfig) -> HybridLoopedDiffusionLM:
    model = HybridLoopedDiffusionLM(model_cfg)
    model.set_dtype(mx.bfloat16)
    for layer in model.core_layers:
        layer.moe.expert_bias = layer.moe.expert_bias.astype(mx.float32)
    model.load_weights(ckpt_path, strict=False)
    for layer in model.core_layers:
        layer.moe.expert_bias = layer.moe.expert_bias.astype(mx.float32)
    model.eval()
    mx.eval(model.parameters())
    return model


def generate_text(
    model: HybridLoopedDiffusionLM,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 96,
    loops_per_step: int = 4,
    temperature: float = 0.7,
    halt_threshold: float = 0.6,
    accept_threshold: float = 0.55,
) -> tuple[str, int, float]:
    tokens = tokenizer.encode(prompt, add_special_tokens=True)
    prompt_ids = mx.array([tokens], dtype=mx.int32)

    t0 = time.perf_counter()
    out_ids = model.generate_diffusion(
        prompt_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        loops_per_step=loops_per_step,
        temperature=temperature,
        halt_threshold=halt_threshold,
        accept_threshold=accept_threshold,
    )
    mx.eval(out_ids)
    dt = max(time.perf_counter() - t0, 1e-6)
    n_gen = out_ids.shape[1] - len(tokens)
    text = tokenizer.decode(out_ids[0].tolist(), skip_special_tokens=True)
    return text, n_gen, n_gen / dt


def main():
    parser = argparse.ArgumentParser(description="Looped Mamba-2 MoE + Multi-Token Draft 推論スクリプト")
    parser.add_argument("--ckpt", type=str, default=None, help="読み込む重みファイルパス（未指定なら最新を自動選択）")
    parser.add_argument("--prompt", type=str, default=None, help="生成プロンプト（未指定なら対話モードで起動）")
    parser.add_argument("--tokens", type=int, default=96, help="生成する最大トークン数")
    parser.add_argument("--loops", type=int, default=4, help="最大コア反復回数（1〜8）")
    parser.add_argument("--halt", type=float, default=0.6, help="動的Halt閾値 (0.3=爆速, 0.6=標準, 1.0=最大ループ強制)")
    parser.add_argument("--accept", type=float, default=0.55, help="並列ドラフト確定閾値 (0.0=常に4トークン同時確定, 0.55=適応的並列, 1.0=1トークンずつ)")
    parser.add_argument("--temp", type=float, default=0.7, help="サンプリング温度")
    args = parser.parse_args()

    model_cfg = ModelConfig()
    train_cfg = TrainConfig()

    ckpt_path = args.ckpt or find_latest_checkpoint(train_cfg.save_dir)
    print(f"Loading checkpoint: {ckpt_path}")

    tokenizer = AutoTokenizer.from_pretrained(train_cfg.tokenizer_name)
    model = load_model(ckpt_path, model_cfg)
    print(
        f"Ready! (Pure SSM / KV Cache=0B | loops={args.loops}, halt={args.halt}, "
        f"accept={args.accept}, temp={args.temp})\n"
    )

    if args.prompt is not None:
        result, n_gen, tps = generate_text(
            model, tokenizer, args.prompt,
            max_new_tokens=args.tokens,
            loops_per_step=args.loops,
            temperature=args.temp,
            halt_threshold=args.halt,
            accept_threshold=args.accept,
        )
        print(f"=== Generated ({n_gen} tokens, {tps:.1f} tok/s) ===")
        print(result)
        return

    print("プロンプトを入力してください（終了は 'exit' または Ctrl+C）")
    while True:
        try:
            prompt = input("\nPrompt > ").strip()
            if not prompt:
                continue
            if prompt.lower() in ("exit", "quit"):
                break

            result, n_gen, tps = generate_text(
                model, tokenizer, prompt,
                max_new_tokens=args.tokens,
                loops_per_step=args.loops,
                temperature=args.temp,
                halt_threshold=args.halt,
                accept_threshold=args.accept,
            )
            print(f"\n--- Output ({n_gen} tokens, {tps:.1f} tok/s) ---")
            print(result)
        except KeyboardInterrupt:
            print("\n終了します。")
            break


if __name__ == "__main__":
    main()