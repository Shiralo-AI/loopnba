from typing import Iterator, Tuple
import mlx.core as mx
from datasets import load_dataset, interleave_datasets
from transformers import AutoTokenizer

from config import TrainConfig


def get_tokenizer(model_name: str = "TinyLlama/TinyLlama_v1.1"):
    """TinyLlamaトークナイザ（Llama-2互換・語彙数32,000）を取得"""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


class HybridStreamLoader:
    """
    教育テキスト(fineweb-edu-dedup) と 論理・解説データ(cosmopedia-v2) を
    リアルタイム混合し、パッキングして (batch_size, seq_len) を返すローダー
    """
    def __init__(
        self,
        tokenizer,
        batch_size: int = 2,
        seq_len: int = 512,
        edu_ratio: float = 0.75,
        cosmo_ratio: float = 0.25,
        seed: int = 42,
    ):
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.eos_id = tokenizer.eos_token_id

        # スキーマ衝突を防ぐため "text" 列のみ抽出
        ds_edu = load_dataset(
            "HuggingFaceTB/smollm-corpus",
            "fineweb-edu-dedup",
            split="train",
            streaming=True,
        ).select_columns(["text"])

        ds_cosmo = load_dataset(
            "HuggingFaceTB/smollm-corpus",
            "cosmopedia-v2",
            split="train",
            streaming=True,
        ).select_columns(["text"])

        mixed = interleave_datasets(
            [ds_edu, ds_cosmo],
            probabilities=[edu_ratio, cosmo_ratio],
            seed=seed,
            stopping_strategy="first_exhausted",
        )
        self.dataset = mixed.shuffle(seed=seed, buffer_size=10_000)

    def __iter__(self) -> Iterator[Tuple[mx.array, mx.array]]:
        token_buffer = []
        tokens_per_batch = self.batch_size * (self.seq_len + 1)

        for row in self.dataset:
            text = row.get("text", "")
            if not text:
                continue

            ids = self.tokenizer.encode(text, add_special_tokens=False)
            token_buffer.extend(ids)
            token_buffer.append(self.eos_id)

            while len(token_buffer) >= tokens_per_batch:
                chunk = token_buffer[:tokens_per_batch]
                token_buffer = token_buffer[tokens_per_batch:]

                arr = mx.array(chunk, dtype=mx.int32).reshape(
                    self.batch_size, self.seq_len + 1
                )
                yield arr[:, :-1], arr[:, 1:]


if __name__ == "__main__":
    t_cfg = TrainConfig()
    tok = get_tokenizer(t_cfg.tokenizer_name)
    print(f"Tokenizer: {t_cfg.tokenizer_name} | Vocab size: {len(tok)} (Model slot: 32768)")

    loader = HybridStreamLoader(
        tok,
        batch_size=t_cfg.batch_size,
        seq_len=t_cfg.seq_len,
        edu_ratio=t_cfg.edu_ratio,
        cosmo_ratio=t_cfg.cosmo_ratio,
        seed=t_cfg.seed,
    )
    x, y = next(iter(loader))
    print(f"Batch X shape: {x.shape}, Batch Y shape: {y.shape}")
    print(f"Sample decoded: {tok.decode(x[0, :30].tolist())!r}")