from typing import Tuple, Optional
import mlx.core as mx
import mlx.nn as nn

from config import ModelConfig


class Mamba2Block(nn.Module):
    """チャンク行列積(SSD)によるMamba-2ブロック"""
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

    def __call__(self, x: mx.array) -> mx.array:
        residual = x
        B, L, _ = x.shape
        proj = self.in_proj(self.norm(x))
        z, xbc, dt = mx.split(proj, [self.d_inner, self.d_inner + self.conv_dim], axis=-1)

        xbc = nn.silu(self.conv1d(mx.pad(xbc, [(0, 0), (self.d_conv - 1, 0), (0, 0)])))
        x_ssm, B_ssm, C_ssm = mx.split(
            xbc, [self.d_inner, self.d_inner + self.n_groups * self.d_state], axis=-1
        )

        repeats = self.n_heads // self.n_groups
        x_ssm = x_ssm.reshape(B, L, self.n_heads, self.head_dim)
        B_ssm = mx.repeat(B_ssm.reshape(B, L, self.n_groups, self.d_state), repeats, axis=2)
        C_ssm = mx.repeat(C_ssm.reshape(B, L, self.n_groups, self.d_state), repeats, axis=2)

        # SSM離散化パラメータはオーバーフロー防止のためfloat32で計算
        dt = nn.softplus(dt.astype(mx.float32) + self.dt_bias.astype(mx.float32))
        dA = -dt * mx.exp(self.A_log.astype(mx.float32))

        # チャンク倍数へパディング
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

        # 1. チャンク内計算（分岐なし：正の差分を0にクランプしてからexpし下三角マスクを乗算）
        dA_cs = mx.cumsum(dA_chk, axis=2)
        decay_diff = dA_cs[:, :, :, None, :] - dA_cs[:, :, None, :, :]
        causal = mx.tril(mx.ones((C_len, C_len), dtype=decay_diff.dtype))
        decay_mask = mx.exp(mx.minimum(decay_diff, 0.0)) * causal[None, None, :, :, None]

        CB = mx.einsum("bclhd,bcshd->bclsh", C_chk, B_chk)
        Y_diag = mx.einsum("bclsh,bcshp->bclhp", CB * decay_mask, x_dt)

        # 2. チャンク間状態伝播
        state = mx.zeros((B, self.n_heads, self.d_state, self.head_dim), dtype=mx.float32)
        Y_off = []
        for c in range(n_chunks):
            dA_c = dA_cs[:, c]
            Y_off.append(mx.einsum("blhd,bhdp->blhp", C_chk[:, c], state) * mx.exp(dA_c)[..., None])
            dA_end = dA_c[:, -1:, :]
            decay_end = mx.exp(dA_end - dA_c)[..., None]
            state = state * mx.exp(dA_end[:, 0])[..., None, None] + mx.einsum(
                "bchd,bchp->bhdp", B_chk[:, c], x_dt[:, c] * decay_end
            )

        Y = (Y_diag + mx.stack(Y_off, axis=1)).reshape(B, L_pad, self.n_heads, self.head_dim)[:, :L]
        Y = (Y.astype(x.dtype) + x_ssm[:, :L] * self.D.astype(x.dtype)[None, None, :, None]).reshape(B, L, self.d_inner)
        return residual + self.out_proj(self.out_norm(Y * nn.silu(z)))


class GQAttention(nn.Module):
    """RoPE付き Grouped Query Attention"""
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
    """Shared + Fine-grained Top-K MoE"""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.num_routed = cfg.num_routed_experts
        self.top_k = cfg.top_k

        self.shared = [SwiGLU(cfg.dim, cfg.moe_hidden_dim) for _ in range(cfg.num_shared_experts)]
        self.router = nn.Linear(cfg.dim, self.num_routed, bias=False)
        self.experts = [SwiGLU(cfg.dim, cfg.moe_hidden_dim) for _ in range(self.num_routed)]

    def __call__(self, x: mx.array) -> Tuple[mx.array, mx.array]:
        shared_out = sum(exp(x) for exp in self.shared)

        probs = mx.softmax(self.router(x), axis=-1)
        top_idx = mx.argpartition(-probs, kth=self.top_k - 1, axis=-1)[..., :self.top_k]
        top_idx = mx.stop_gradient(top_idx)

        top_w = mx.take_along_axis(probs, top_idx, axis=-1)
        top_w = top_w / mx.sum(top_w, axis=-1, keepdims=True)

        routed_out = mx.zeros_like(x)
        for i, expert in enumerate(self.experts):
            w = mx.sum(mx.where(top_idx == i, top_w, 0.0), axis=-1, keepdims=True)
            routed_out = routed_out + w * expert(x)

        return shared_out + routed_out, probs


class LoopedCoreBlock(nn.Module):
    """ループさせる中央ブロック（GQA + MoE）"""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.attn = GQAttention(cfg)
        self.norm2 = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.moe = MoELayer(cfg)

    def __call__(self, x: mx.array, step_emb: mx.array, mask: Optional[mx.array]) -> Tuple[mx.array, mx.array]:
        x = x + self.attn(self.norm1(x + step_emb), mask=mask)
        moe_out, router_probs = self.moe(self.norm2(x))
        return x + moe_out, router_probs


class HybridLoopedLM(nn.Module):
    """Mamba-2(前後) + Looped MoE Transformer(中央)"""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.in_mamba = [Mamba2Block(cfg) for _ in range(cfg.mamba_layers_in)]
        self.core_layers = [LoopedCoreBlock(cfg) for _ in range(cfg.core_layers)]
        self.step_emb = nn.Embedding(cfg.max_loops, cfg.dim)
        self.out_mamba = [Mamba2Block(cfg) for _ in range(cfg.mamba_layers_out)]
        self.norm_out = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

    def __call__(self, input_ids: mx.array, num_loops: Optional[int] = None) -> Tuple[mx.array, list]:
        loops = num_loops or self.cfg.default_loops
        L = input_ids.shape[1]

        x = self.embed(input_ids)
        mask = nn.MultiHeadAttention.create_additive_causal_mask(L).astype(x.dtype)

        for layer in self.in_mamba:
            x = layer(x)

        all_router_probs = []
        for step in range(loops):
            s_emb = self.step_emb(mx.array([step]))
            for layer in self.core_layers:
                x, probs = layer(x, s_emb, mask)
                all_router_probs.append(probs)

        for layer in self.out_mamba:
            x = layer(x)

        logits = self.lm_head(self.norm_out(x))
        return logits, all_router_probs


if __name__ == "__main__":
    cfg = ModelConfig()
    model = HybridLoopedLM(cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    total = sum(v.size for _, v in nn.utils.tree_flatten(model.parameters()))
    print(f"Total Parameters: {total / 1e6:.2f}M")

    dummy = mx.zeros((1, 64), dtype=mx.int32)
    logits, probs = model(dummy, num_loops=4)
    mx.eval(logits)
    print(f"Logits shape: {logits.shape}, dtype: {logits.dtype}")