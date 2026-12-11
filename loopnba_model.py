import math
from typing import Tuple, Optional
import mlx.core as mx
import mlx.nn as nn

from config import ModelConfig


class Mamba2Block(nn.Module):
    """チャンク行列積(SSD)によるMamba-2ブロック（学習並列 ＋ 推論O(1)状態引き継ぎ対応）"""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.d_inner = cfg.dim * cfg.mamba_expand
        self.head_dim = cfg.mamba_head_dim
        self.n_heads = self.d_inner // self.head_dim
        self.d_state = cfg.mamba_d_state
        self.n_groups = cfg.mamba_n_groups
        self.d_conv = cfg.mamba_d_conv
        self.chunk_size = cfg.mamba_chunk_size

        self.norm = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.conv_dim = self.d_inner + 2 * self.n_groups * self.d_state
        proj_dim = self.d_inner + self.conv_dim + self.n_heads

        self.in_proj = nn.Linear(cfg.dim, proj_dim, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim, self.conv_dim,
            kernel_size=self.d_conv, groups=self.conv_dim, bias=True
        )

        self.A_log = mx.log(mx.random.uniform(1.0, 16.0, shape=(self.n_heads,)))
        self.D = mx.ones((self.n_heads,))
        self.dt_bias = mx.zeros((self.n_heads,))

        self.out_norm = nn.RMSNorm(self.d_inner, eps=cfg.norm_eps)
        self.out_proj = nn.Linear(self.d_inner, cfg.dim, bias=False)

    def init_state(self, batch_size: int, dtype: mx.Dtype) -> Tuple[mx.array, mx.array]:
        ssm_state = mx.zeros((batch_size, self.n_heads, self.d_state, self.head_dim), dtype=mx.float32)
        conv_state = mx.zeros((batch_size, self.d_conv - 1, self.conv_dim), dtype=dtype)
        return ssm_state, conv_state

    def __call__(
        self,
        x: mx.array,
        state: Optional[Tuple[mx.array, mx.array]] = None,
    ) -> Tuple[mx.array, Tuple[mx.array, mx.array]]:
        residual = x
        B, L, _ = x.shape
        proj = self.in_proj(self.norm(x))
        z, xbc, dt = mx.split(proj, [self.d_inner, self.d_inner + self.conv_dim], axis=-1)

        if state is None:
            ssm_state, conv_state = self.init_state(B, xbc.dtype)
        else:
            ssm_state, conv_state = state

        xbc_padded = mx.concatenate([conv_state, xbc], axis=1)
        next_conv_state = xbc_padded[:, -(self.d_conv - 1):, :]
        xbc = nn.silu(self.conv1d(xbc_padded))

        x_ssm, B_ssm, C_ssm = mx.split(
            xbc, [self.d_inner, self.d_inner + self.n_groups * self.d_state], axis=-1
        )

        repeats = self.n_heads // self.n_groups
        x_ssm = x_ssm.reshape(B, L, self.n_heads, self.head_dim)
        B_ssm = mx.repeat(B_ssm.reshape(B, L, self.n_groups, self.d_state), repeats, axis=2)
        C_ssm = mx.repeat(C_ssm.reshape(B, L, self.n_groups, self.d_state), repeats, axis=2)

        dt = nn.softplus(dt.astype(mx.float32) + self.dt_bias.astype(mx.float32))
        dA = -dt * mx.exp(self.A_log.astype(mx.float32))

        C_len = self.chunk_size
        pad = (C_len - (L % C_len)) % C_len
        if pad > 0:
            x_ssm = mx.pad(x_ssm, [(0, 0), (0, pad), (0, 0), (0, 0)])
            B_ssm = mx.pad(B_ssm, [(0, 0), (0, pad), (0, 0), (0, 0)])
            C_ssm = mx.pad(C_ssm, [(0, 0), (0, pad), (0, 0), (0, 0)])
            dt = mx.pad(dt, [(0, 0), (0, pad), (0, 0)])
            dA = mx.pad(dA, [(0, 0), (0, pad), (0, 0)])

        L_pad = x_ssm.shape[1]
        n_chunks = L_pad // C_len

        x_dt = (x_ssm.astype(mx.float32) * dt[..., None]).reshape(
            B, n_chunks, C_len, self.n_heads, self.head_dim
        )
        B_chk = B_ssm.reshape(B, n_chunks, C_len, self.n_heads, self.d_state).astype(mx.float32)
        C_chk = C_ssm.reshape(B, n_chunks, C_len, self.n_heads, self.d_state).astype(mx.float32)
        dA_chk = dA.reshape(B, n_chunks, C_len, self.n_heads)

        dA_cs = mx.cumsum(dA_chk, axis=2)
        decay_diff = dA_cs[:, :, :, None, :] - dA_cs[:, :, None, :, :]
        causal = mx.tril(mx.ones((C_len, C_len), dtype=decay_diff.dtype))
        decay_mask = mx.exp(mx.minimum(decay_diff, 0.0)) * causal[None, None, :, :, None]

        CB = mx.einsum("bclhd,bcshd->bclsh", C_chk, B_chk)
        Y_diag = mx.einsum("bclsh,bcshp->bclhp", CB * decay_mask, x_dt)

        Y_off = []
        for c in range(n_chunks):
            dA_c = dA_cs[:, c]
            Y_off.append(mx.einsum("blhd,bhdp->blhp", C_chk[:, c], ssm_state) * mx.exp(dA_c)[..., None])
            dA_end = dA_c[:, -1:, :]
            decay_end = mx.exp(dA_end - dA_c)[..., None]
            ssm_state = ssm_state * mx.exp(dA_end[:, 0])[..., None, None] + mx.einsum(
                "bchd,bchp->bhdp", B_chk[:, c], x_dt[:, c] * decay_end
            )

        Y = (Y_diag + mx.stack(Y_off, axis=1)).reshape(B, L_pad, self.n_heads, self.head_dim)[:, :L]
        Y = (Y.astype(x.dtype) + x_ssm[:, :L] * self.D.astype(x.dtype)[None, None, :, None]).reshape(B, L, self.d_inner)
        out = residual + self.out_proj(self.out_norm(Y * nn.silu(z)))
        return out, (ssm_state, next_conv_state)


class GQAttention(nn.Module):
    """ブロック内双方向 RoPE付き Grouped Query Attention"""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.repeats = self.n_heads // self.n_kv_heads
        self.scale = self.head_dim ** -0.5

        self.wq = nn.Linear(cfg.dim, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(self.n_heads * self.head_dim, cfg.dim, bias=False)
        self.rope = nn.RoPE(self.head_dim)

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None) -> mx.array:
        B, L, _ = x.shape
        q = self.rope(self.wq(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3))
        k = self.rope(self.wk(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3))
        v = self.wv(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        if self.repeats > 1:
            k = mx.repeat(k, self.repeats, axis=1)
            v = mx.repeat(v, self.repeats, axis=1)

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.wo(out.transpose(0, 2, 1, 3).reshape(B, L, -1))


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


class MoELayer(nn.Module):
    """
    Capacity-based Batched Matmul によるスパース Top-K MoE
    （Top-2の担当トークンだけを計算しつつ、gather_mmの逆伝播メモリ爆発を回避）
    """
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.dim = cfg.dim
        self.hidden_dim = cfg.moe_hidden_dim
        self.num_routed = cfg.num_routed_experts
        self.top_k = cfg.top_k
        self.capacity_factor = 1.3

        self.shared = SwiGLU(cfg.dim, cfg.moe_hidden_dim * cfg.num_shared_experts)
        self.router = nn.Linear(cfg.dim, self.num_routed, bias=False)

        s_in = 1.0 / math.sqrt(cfg.dim)
        s_out = 1.0 / math.sqrt(cfg.moe_hidden_dim)
        self.w1 = mx.random.uniform(-s_in, s_in, shape=(self.num_routed, cfg.dim, cfg.moe_hidden_dim))
        self.w3 = mx.random.uniform(-s_in, s_in, shape=(self.num_routed, cfg.dim, cfg.moe_hidden_dim))
        self.w2 = mx.random.uniform(-s_out, s_out, shape=(self.num_routed, cfg.moe_hidden_dim, cfg.dim))

        self.expert_bias = mx.zeros((self.num_routed,), dtype=mx.float32)
        self.freeze(keys=["expert_bias"], recurse=False)

    def __call__(self, x: mx.array) -> Tuple[mx.array, mx.array]:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.dim)
        N = x_flat.shape[0]
        E = self.num_routed
        K = self.top_k

        shared_out = self.shared(x_flat)

        # 1. ルーターでTop-Kエキスパートを決定
        raw_probs = mx.softmax(self.router(x_flat).astype(mx.float32), axis=-1)
        biased_scores = raw_probs + mx.stop_gradient(self.expert_bias)
        top_idx = mx.argpartition(-biased_scores, kth=K - 1, axis=-1)[..., :K]
        top_idx = mx.stop_gradient(top_idx)

        top_w = mx.take_along_axis(raw_probs, top_idx, axis=-1)
        top_w = top_w / mx.sum(top_w, axis=-1, keepdims=True)

        one_hot = mx.equal(top_idx[..., None], mx.arange(E))
        expert_counts = mx.stop_gradient(mx.sum(one_hot.astype(mx.float32), axis=(0, 1)))

        # 2. 各エキスパートの担当トークンだけを固定定員 C にディスパッチ
        M = N * K
        capacity = N if N <= 64 else min(N, max(4, int(math.ceil((M / E) * self.capacity_factor))))

        flat_token_idx = mx.repeat(mx.arange(N), K)   # (M,)
        flat_expert_idx = top_idx.reshape(-1)         # (M,)
        flat_weights = top_w.reshape(-1)              # (M,)

        is_expert = mx.equal(mx.arange(E)[:, None], flat_expert_idx[None, :])  # (E, M)
        order = mx.argpartition(-is_expert.astype(mx.int32), kth=capacity - 1, axis=-1)[:, :capacity]  # (E, C)
        valid_mask = mx.take_along_axis(is_expert, order, axis=-1)              # (E, C)           

        selected_tokens = flat_token_idx[order]  # (E, C)
        selected_w = mx.take_along_axis(mx.broadcast_to(flat_weights[None, :], (E, M)), order, axis=-1)
        selected_w = mx.where(valid_mask, selected_w, 0.0).astype(x.dtype)

        # 3. 選ばれた担当分だけを標準 Batched Matmul (@) で計算
        x_dispatched = x_flat[selected_tokens]  # (E, C, dim)
        h1 = x_dispatched @ self.w1
        h3 = x_dispatched @ self.w3
        act = nn.silu(h1) * h3
        y_weighted = (act @ self.w2) * selected_w[..., None]  # (E, C, dim)

        # 4. 元のトークン位置に加算して戻す
        routed_out = mx.zeros((N, self.dim), dtype=x.dtype)
        routed_out = routed_out.at[selected_tokens.reshape(-1)].add(y_weighted.reshape(-1, self.dim))

        out = (shared_out + routed_out).reshape(orig_shape)
        return out, expert_counts

    def update_bias(self, total_counts: mx.array, update_rate: float):
        avg_count = mx.mean(total_counts)
        error = avg_count - total_counts
        self.expert_bias = self.expert_bias + update_rate * mx.sign(error)


class LoopedCoreBlock(nn.Module):
    """ブロック内を双方向デノイズするループコア（GQA + Loss-Free MoE）"""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.attn = GQAttention(cfg)
        self.norm2 = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.moe = MoELayer(cfg)

    def __call__(self, x: mx.array, step_emb: mx.array, mask: Optional[mx.array] = None) -> Tuple[mx.array, mx.array]:
        x = x + self.attn(self.norm1(x + step_emb), mask=mask)
        moe_out, expert_counts = self.moe(self.norm2(x))
        return x + moe_out, expert_counts


class HybridLoopedDiffusionLM(nn.Module):
    """
    Mamba-2（因果的コンテキスト圧縮: O(1)メモリ）
    + Looped MoE Transformer（ブロック内双方向Masked Diffusionデノイズ）
    """
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.block_size = getattr(cfg, "block_size", 16)
        self.mask_token_id = getattr(cfg, "mask_token_id", 0)

        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.bos_ctx = mx.zeros((1, self.block_size, cfg.dim))

        self.context_mamba = [Mamba2Block(cfg) for _ in range(cfg.mamba_layers_in + cfg.mamba_layers_out)]
        self.ctx_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)

        self.core_layers = [LoopedCoreBlock(cfg) for _ in range(cfg.core_layers)]
        self.step_emb = nn.Embedding(cfg.max_loops, cfg.dim)

        self.norm_out = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

        # 推論用の固定シェイプ関数のみコンパイル
        self._compiled_encode = mx.compile(self.encode_context)
        self._compiled_denoise = mx.compile(self.denoise_blocks)

    def encode_context(self, clean_ids: mx.array, states: Optional[list] = None) -> Tuple[mx.array, list]:
        h = self.embed(clean_ids)
        next_states = []
        for i, layer in enumerate(self.context_mamba):
            st = None if states is None else states[i]
            h, next_st = layer(h, state=st)
            next_states.append(next_st)
        return self.ctx_proj(h), next_states

    def denoise_blocks(
        self,
        noisy_ids: mx.array,
        block_ctx: mx.array,
        num_loops: Optional[int] = None,
    ) -> Tuple[mx.array, list]:
        loops = num_loops or self.cfg.default_loops
        x = self.embed(noisy_ids) + block_ctx

        layer_counts = [mx.zeros((self.cfg.num_routed_experts,), dtype=mx.float32) for _ in self.core_layers]
        for step in range(loops):
            s_emb = self.step_emb(mx.array([step]))
            for idx, layer in enumerate(self.core_layers):
                x, counts = layer(x, s_emb, mask=None)
                layer_counts[idx] = layer_counts[idx] + counts

        logits = self.lm_head(self.norm_out(x))
        return logits, layer_counts

    def update_moe_biases(self, accum_layer_counts: list, update_rate: float):
        for layer, counts in zip(self.core_layers, accum_layer_counts):
            layer.moe.update_bias(counts, update_rate)

    def __call__(
        self,
        clean_ids: mx.array,
        noisy_ids: mx.array,
        num_loops: Optional[int] = None,
    ) -> Tuple[mx.array, list]:
        B, L = clean_ids.shape
        blk = self.block_size
        assert L % blk == 0, f"seq_len ({L}) must be divisible by block_size ({blk})"
        n_blocks = L // blk

        full_ctx, _ = self.encode_context(clean_ids)
        bos = mx.broadcast_to(self.bos_ctx.astype(full_ctx.dtype), (B, blk, self.cfg.dim))
        shifted_ctx = mx.concatenate([bos, full_ctx[:, :-blk, :]], axis=1)

        noisy_blocks = noisy_ids.reshape(B * n_blocks, blk)
        ctx_blocks = shifted_ctx.reshape(B * n_blocks, blk, self.cfg.dim)

        logits, layer_counts = self.denoise_blocks(noisy_blocks, ctx_blocks, num_loops=num_loops)
        return logits.reshape(B, L, self.cfg.vocab_size), layer_counts

    def generate_diffusion(
        self,
        prompt_ids: mx.array,
        num_blocks_to_gen: int = 4,
        denoise_steps: int = 4,
        loops_per_step: int = 2,
        temperature: float = 0.8,
    ) -> mx.array:
        B, L_prompt = prompt_ids.shape
        blk = self.block_size
        dtype = self.embed.weight.dtype

        states = [layer.init_state(B, dtype) for layer in self.context_mamba]
        curr_ctx = mx.broadcast_to(self.bos_ctx.astype(dtype), (B, blk, self.cfg.dim))

        n_full_prompt_blocks = L_prompt // blk
        for b in range(n_full_prompt_blocks):
            chunk = prompt_ids[:, b * blk : (b + 1) * blk]
            curr_ctx, states = self._compiled_encode(chunk, states)

        generated = [prompt_ids[:, : n_full_prompt_blocks * blk]]

        for _ in range(num_blocks_to_gen):
            tokens = mx.full((B, blk), self.mask_token_id, dtype=mx.int32)
            is_masked = mx.ones((B, blk), dtype=mx.bool_)

            for step in range(denoise_steps):
                logits, _ = self._compiled_denoise(tokens, curr_ctx, loops_per_step)
                logits_f32 = logits.astype(mx.float32) / max(temperature, 1e-5)
                probs = mx.softmax(logits_f32, axis=-1)
                sampled = mx.random.categorical(logits_f32)
                conf = mx.take_along_axis(probs, sampled[..., None], axis=-1)[..., 0]

                keep_ratio = (step + 1) / denoise_steps
                k_unmask = max(1, int(blk * keep_ratio))
                score = mx.where(is_masked, conf, 1e9)
                thresh = mx.sort(score, axis=-1)[:, blk - k_unmask : blk - k_unmask + 1]
                unmask_now = score >= thresh

                tokens = mx.where(unmask_now & is_masked, sampled, tokens)
                is_masked = is_masked & (~unmask_now)
                mx.eval(tokens, is_masked)

            generated.append(tokens)
            curr_ctx, states = self._compiled_encode(tokens, states)

        return mx.concatenate(generated, axis=1)


if __name__ == "__main__":
    cfg = ModelConfig()
    model = HybridLoopedDiffusionLM(cfg)
    model.set_dtype(mx.bfloat16)
    for layer in model.core_layers:
        layer.moe.expert_bias = layer.moe.expert_bias.astype(mx.float32)
    mx.eval(model.parameters())

    total = sum(v.size for _, v in nn.utils.tree_flatten(model.parameters()))
    print(f"Total Parameters: {total / 1e6:.2f}M")

    model.eval()
    prompt = mx.random.randint(1, cfg.vocab_size, (1, 32))
    out = model.generate_diffusion(prompt, num_blocks_to_gen=2, denoise_steps=4)
    mx.eval(out)
    print(f"Sparse MoE Diffusion Output shape: {out.shape}")