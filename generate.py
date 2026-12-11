import argparse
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
    num_blocks: int = 6,
    denoise_steps: int = 8,
    loops_per_step: int = 4,
    temperature: float = 0.7,
    halt_threshold: float = 0.6,
) -> str:
    blk = model.block_size
    tokens = tokenizer.encode(prompt, add_special_tokens=False)

    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 1
    if len(tokens) == 0:
        tokens = [bos_id] * blk
        pad_len = blk
    else:
        pad_len = (blk - (len(tokens) % blk)) % blk
        if pad_len > 0:
            tokens = [bos_id] * pad_len + tokens

    prompt_ids = mx.array([tokens], dtype=mx.int32)

    out_ids = model.generate_diffusion(
        prompt_ids=prompt_ids,
        num_blocks_to_gen=num_blocks,
        denoise_steps=denoise_steps,
        loops_per_step=loops_per_step,
        temperature=temperature,
        halt_threshold=halt_threshold,
    )
    mx.eval(out_ids)

    valid_ids = out_ids[0, pad_len:].tolist()
    return tokenizer.decode(valid_ids, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description="HybridLoopedDiffusionLM 推論・テストスクリプト")
    parser.add_argument("--ckpt", type=str, default=None, help="読み込む重みファイルパス（未指定なら最新を自動選択）")
    parser.add_argument("--prompt", type=str, default=None, help="生成プロンプト（未指定なら対話モードで起動）")
    parser.add_argument("--blocks", type=int, default=6, help="生成するブロック数（1ブロック=16トークン、6なら96トークン）")
    parser.add_argument("--steps", type=int, default=8, help="1ブロックあたりのデノイズ反復回数")
    parser.add_argument("--loops", type=int, default=4, help="最大コア反復回数（1〜8）")
    parser.add_argument("--halt", type=float, default=0.6, help="動的Halt閾値 (0.3=爆速, 0.6=標準, 1.0=最大ループ強制)")
    parser.add_argument("--temp", type=float, default=0.7, help="サンプリング温度")
    args = parser.parse_args()

    model_cfg = ModelConfig()
    train_cfg = TrainConfig()

    ckpt_path = args.ckpt or find_latest_checkpoint(train_cfg.save_dir)
    print(f"Loading checkpoint: {ckpt_path}")

    tokenizer = AutoTokenizer.from_pretrained(train_cfg.tokenizer_name)
    model = load_model(ckpt_path, model_cfg)
    print(
        f"Ready! (block_size={model_cfg.block_size}, loops={args.loops}, "
        f"halt={args.halt}, denoise_steps={args.steps}, temp={args.temp})\n"
    )

    if args.prompt is not None:
        result = generate_text(
            model, tokenizer, args.prompt,
            num_blocks=args.blocks,
            denoise_steps=args.steps,
            loops_per_step=args.loops,
            temperature=args.temp,
            halt_threshold=args.halt,
        )
        print("=== Generated ===")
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

            result = generate_text(
                model, tokenizer, prompt,
                num_blocks=args.blocks,
                denoise_steps=args.steps,
                loops_per_step=args.loops,
                temperature=args.temp,
                halt_threshold=args.halt,
            )
            print("\n--- Output ---")
            print(result)
        except KeyboardInterrupt:
            print("\n終了します。")
            break


if __name__ == "__main__":
    main()