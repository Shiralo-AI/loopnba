import random
from typing import Iterator
import mlx.core as mx
from datasets import load_dataset
from transformers import AutoTokenizer


def get_tokenizer(tokenizer_name: str = "TinyLlama/TinyLlama_v1.1"):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


class HybridStreamLoader:
    """
    FineWeb-Edu-Dedup と Cosmopedia-v2 を指定比率でストリーミング混合し、
    Block Diffusion 用の固定長トークンバッチ (batch_size, seq_len) を供給するローダー
    """
    def __init__(
        self,
        tokenizer,
        batch_size: int = 2,
        seq_len: int = 512,
        edu_ratio: float = 0.75,
        cosmo_ratio: float = 0.25,
        seed: int = 42,
        shuffle_buffer: int = 32,
    ):
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.edu_ratio = edu_ratio
        self.cosmo_ratio = cosmo_ratio
        self.seed = seed
        self.shuffle_buffer = shuffle_buffer
        self.eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 2

    def _format_cosmopedia(self, row: dict) -> str:
        prompt = row.get("prompt", "").strip()
        text = row.get("text", "").strip()
        if prompt:
            return f"Topic: {prompt}\n\n{text}"
        return text

    def _build_streams(self):
        edu_iter = None
        cosmo_iter = None

        if self.edu_ratio > 0:
            edu_ds = load_dataset(
                "HuggingFaceTB/smollm-corpus",
                "fineweb-edu-dedup",
                split="train",
                streaming=True,
            ).shuffle(seed=self.seed, buffer_size=self.shuffle_buffer)
            edu_iter = iter(edu_ds)

        if self.cosmo_ratio > 0:
            cosmo_ds = load_dataset(
                "HuggingFaceTB/smollm-corpus",
                "cosmopedia-v2",
                split="train",
                streaming=True,
            ).shuffle(seed=self.seed + 10000, buffer_size=self.shuffle_buffer)
            cosmo_iter = iter(cosmo_ds)

        return edu_iter, cosmo_iter

    def __iter__(self) -> Iterator[mx.array]:
        rng = random.Random(self.seed)
        edu_iter, cosmo_iter = self._build_streams()
        total_ratio = max(self.edu_ratio + self.cosmo_ratio, 1e-8)
        threshold = self.edu_ratio / total_ratio

        buf = []
        batch_x = []

        while True:
            use_edu = (cosmo_iter is None) or (edu_iter is not None and rng.random() < threshold)
            try:
                if use_edu:
                    row = next(edu_iter)
                    text = row.get("text", "")
                else:
                    row = next(cosmo_iter)
                    text = self._format_cosmopedia(row)
            except StopIteration:
                break

            if not text or not text.strip():
                continue

            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if not ids:
                continue

            buf.extend(ids)
            buf.append(self.eos_id)

            while len(buf) >= self.seq_len:
                chunk = buf[: self.seq_len]
                buf = buf[self.seq_len :]
                batch_x.append(chunk)

                if len(batch_x) == self.batch_size:
                    yield mx.array(batch_x, dtype=mx.int32)
                    batch_x = []


if __name__ == "__main__":
    tok = get_tokenizer()
    loader = HybridStreamLoader(tok, batch_size=2, seq_len=512, seed=42)
    sample_batch = next(iter(loader))
    print(f"Batch shape: {sample_batch.shape}, dtype: {sample_batch.dtype}")