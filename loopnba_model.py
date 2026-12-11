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

        # 公式 Mamba-2 準拠の時間減衰初期化（16トークン先まで文脈を確実に保持）
        self.A_log = mx.log(mx.random.uniform(1.0, 4.0, shape=(self.n_heads,)))
        self.D = mx.ones((self.n_heads,))
        dt_init = mx.exp(mx.random.uniform(math.log(0.001), math.log(0.1), shape=(self.n_heads,)))
        self.dt_bias = mx.log(mx.expm1(dt_init))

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
    ループ専用 expert_bias + Router Conditioning 付きスパース Top-K MoE
    """
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.dim = cfg.dim
        self.hidden_dim = cfg.moe_hidden_dim
        self.num_routed = cfg.num_routed_experts
        self.max_loops = cfg.max_loops
        self.top_k = cfg.top_k
        self.capacity_factor = 1.6

        self.shared = SwiGLU(cfg.dim, cfg.moe_hidden_dim * cfg.num_shared_experts)
        self.router = nn.Linear(cfg.dim, self.num_routed, bias=False)

        s_in = 1.0 / math.sqrt(cfg.dim)
        s_out = 1.0 / math.sqrt(cfg.moe_hidden_dim)
        self.w1 = mx.random.uniform(-s_in, s_in, shape=(self.num_routed, cfg.dim, cfg.moe_hidden_dim))
        self.w3 = mx.random.uniform(-s_in, s_in, shape=(self.num_routed, cfg.dim, cfg.moe_hidden_dim))
        self.w2 = mx.random.uniform(-s_out, s_out, shape=(self.num_routed, cfg.moe_hidden_dim, cfg.dim))

        # ループ番号ごとの独立バイアス (max_loops, E)
        self.expert_bias = mx.zeros((self.max_loops, self.num_routed), dtype=mx.float32)
        self.freeze(keys=["expert_bias"], recurse=False)

    def __call__(self, x: mx.array, step_idx: int, step_emb: mx.array) -> Tuple[mx.array, mx.array]:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.dim)
        N = x_flat.shape[0]
        E = self.num_routed
        K = self.top_k

        shared_out = self.shared(x_flat)

        # Router Conditioning: 現在のループ埋め込みをルーターに直接見せる
        router_in = x_flat + step_emb.astype(x_flat.dtype)
        raw_probs = mx.softmax(self.router(router_in).astype(mx.float32), axis=-1)

        # ループ専用のバイアスを適用（float32保証）
        step_bias = mx.stop_gradient(self.expert_bias[step_idx].astype(mx.float32))
        biased_scores = raw_probs + step_bias
        top_idx = mx.argpartition(-biased_scores, kth=K - 1, axis=-1)[..., :K]
        top_idx = mx.stop_gradient(top_idx)

        top_w = mx.take_along_axis(raw_probs, top_idx, axis=-1)
        top_w = top_w / mx.sum(top_w, axis=-1, keepdims=True)

        one_hot = mx.equal(top_idx[..., None], mx.arange(E))
        expert_counts = mx.stop_gradient(mx.sum(one_hot.astype(mx.float32), axis=(0, 1)))

        # 各エキスパートの担当トークンだけを固定定員 C にディスパッチ
        M = N * K
        capacity = N if N <= 64 else min(N, max(4, int(math.ceil((M / E) * self.capacity_factor))))

        flat_token_idx = mx.repeat(mx.arange(N), K)
        flat_expert_idx = top_idx.reshape(-1)
        flat_weights = top_w.reshape(-1)

        is_expert = mx.equal(mx.arange(E)[:, None], flat_expert_idx[None, :])
        order = mx.argpartition(-is_expert.astype(mx.int32), kth=capacity - 1, axis=-1)[:, :capacity]
        valid_mask = mx.take_along_axis(is_expert, order, axis=-1)

        selected_tokens = flat_token_idx[order]
        selected_w = mx.take_along_axis(mx.broadcast_to(flat_weights[None, :], (E, M)), order, axis=-1)
        selected_w = mx.where(valid_mask, selected_w, 0.0).astype(x.dtype)

        x_dispatched = x_flat[selected_tokens]
        h1 = x_dispatched @ self.w1
        h3 = x_dispatched @ self.w3
        act = nn.silu(h1) * h3
        y_weighted = (act @ self.w2) * selected_w[..., None]

        routed_out = mx.zeros((N, self.dim), dtype=x.dtype)
        routed_out = routed_out.at[selected_tokens.reshape(-1)].add(y_weighted.reshape(-1, self.dim))

        out = (shared_out + routed_out).reshape(orig_shape)
        return out, expert_counts

    def update_bias(self, total_counts: mx.array, update_rate: float):
        """total_counts: (max_loops, E) をループごとに独立更新＋クリップ"""
        active_loops = (mx.sum(total_counts, axis=-1, keepdims=True) > 0).astype(mx.float32)
        avg_count = mx.mean(total_counts, axis=-1, keepdims=True)
        error = avg_count - total_counts
        new_bias = self.expert_bias.astype(mx.float32) + active_loops * update_rate * mx.sign(error)
        self.expert_bias = mx.clip(new_bias, -0.30, 0.30)


class LoopedCoreBlock(nn.Module):
    """ブロック内を双方向デノイズするループコア（GQA + ループ対応 MoE）"""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.attn = GQAttention(cfg)
        self.norm2 = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.moe = MoELayer(cfg)

    def __call__(
        self,
        x: mx.array,
        step_idx: int,
        step_emb: mx.array,
        mask: Optional[mx.array] = None,
    ) -> Tuple[mx.array, mx.array]:
        x = x + self.attn(self.norm1(x + step_emb), mask=mask)
        moe_out, expert_counts = self.moe(self.norm2(x), step_idx=step_idx, step_emb=step_emb)
        return x + moe_out, expert_counts


class HybridLoopedDiffusionLM(nn.Module):
    """
    Mamba-2 + Looped MoE Transformer（ユーザー調整可能 Halt 付き Block Diffusion）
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

        # 動的打ち切り（Halt）判定ヘッド（初期バイアスを負にして学習初期の早すぎる停止を防ぐ）
        self.halt_head = nn.Linear(cfg.dim, 1, bias=True)
        self.halt_head.bias = mx.array([-1.5])

        self._compiled_encode = mx.compile(self.encode_context)
        self._compiled_denoise_step = mx.compile(self.denoise_single_loop)

    def encode_context(self, clean_ids: mx.array, states: Optional[list] = None) -> Tuple[mx.array, list]:
        h = self.embed(clean_ids)
        next_states = []
        for i, layer in enumerate(self.context_mamba):
            st = None if states is None else states[i]
            h, next_st = layer(h, state=st)
            next_states.append(next_st)
        return self.ctx_proj(h), next_states

    def denoise_single_loop(
        self,
        x: mx.array,
        step_idx: int,
    ) -> Tuple[mx.array, mx.array, mx.array, list]:
        """1ループ分のコア処理＋出力ロジット＋Haltロジットを返す（推論時の動的Halt用）"""
        eff_idx = min(step_idx, self.cfg.max_loops - 1)
        s_emb = self.step_emb(mx.array([eff_idx]))
        step_counts = []
        for layer in self.core_layers:
            x, counts = layer(x, step_idx=eff_idx, step_emb=s_emb, mask=None)
            step_counts.append(counts)

        h_norm = self.norm_out(x)
        logits = self.lm_head(h_norm)
        halt_logit = self.halt_head(mx.mean(h_norm, axis=1))  # (B_blk, 1)
        return x, logits, halt_logit, step_counts

    def denoise_blocks(
        self,
        noisy_ids: mx.array,
        block_ctx: mx.array,
        num_loops: Optional[int] = None,
        return_all_steps: bool = False,
    ):
        loops = num_loops or self.cfg.default_loops
        x = self.embed(noisy_ids) + block_ctx

        layer_counts = [
            mx.zeros((self.cfg.max_loops, self.cfg.num_routed_experts), dtype=mx.float32)
            for _ in self.core_layers
        ]
        all_logits = []
        all_halt_logits = []

        for step in range(loops):
            eff_idx = min(step, self.cfg.max_loops - 1)
            x, logits, halt_logit, step_counts = self.denoise_single_loop(x, eff_idx)
            for idx, counts in enumerate(step_counts):
                layer_counts[idx] = layer_counts[idx].at[eff_idx].add(counts)
            if return_all_steps:
                all_logits.append(logits)
                all_halt_logits.append(halt_logit)

        if return_all_steps:
            return all_logits, all_halt_logits, layer_counts
        return logits, layer_counts

    def update_moe_biases(self, accum_layer_counts: list, update_rate: float):
        for layer, counts in zip(self.core_layers, accum_layer_counts):
            layer.moe.update_bias(counts, update_rate)

    def _get_shifted_block_ctx(self, clean_ids: mx.array) -> mx.array:
        B, L = clean_ids.shape
        blk = self.block_size
        n_blocks = L // blk

        full_ctx, _ = self.encode_context(clean_ids)
        block_end_ctx = full_ctx.reshape(B, n_blocks, blk, self.cfg.dim)[:, :, -1:, :]
        bos_blk = mx.broadcast_to(self.bos_ctx[:, :1, :].astype(full_ctx.dtype), (B, 1, 1, self.cfg.dim))
        shifted_end_ctx = mx.concatenate([bos_blk, block_end_ctx[:, :-1, :, :]], axis=1)
        return mx.broadcast_to(shifted_end_ctx, (B, n_blocks, blk, self.cfg.dim)).reshape(
            B * n_blocks, blk, self.cfg.dim
        )

    def __call__(
        self,
        clean_ids: mx.array,
        noisy_ids: mx.array,
        num_loops: Optional[int] = None,
    ) -> Tuple[mx.array, list]:
        B, L = clean_ids.shape
        blk = self.block_size
        assert L % blk == 0, f"seq_len ({L}) must be divisible by block_size ({blk})"
        ctx_blocks = self._get_shifted_block_ctx(clean_ids)
        noisy_blocks = noisy_ids.reshape(-1, blk)

        logits, layer_counts = self.denoise_blocks(noisy_blocks, ctx_blocks, num_loops=num_loops)
        return logits.reshape(B, L, self.cfg.vocab_size), layer_counts

    def compute_loss_with_halt(
        self,
        clean_ids: mx.array,
        noisy_ids: mx.array,
        mask_bool: mx.array,
        inv_t: mx.array,
        num_loops: int,
    ) -> Tuple[mx.array, list]:
        """語彙ロジット計算を最終ループ1回のみに抑えつつ、隠れ状態の収束度から動的 Halt を学習"""
        B, L = clean_ids.shape
        blk = self.block_size
        n_blocks = L // blk

        ctx_blocks = self._get_shifted_block_ctx(clean_ids)
        noisy_blocks = noisy_ids.reshape(B * n_blocks, blk)

        x = self.embed(noisy_blocks) + ctx_blocks
        layer_counts = [
            mx.zeros((self.cfg.max_loops, self.cfg.num_routed_experts), dtype=mx.float32)
            for _ in self.core_layers
        ]
        all_h = []
        all_halt_logits = []

        for step in range(num_loops):
            eff_idx = min(step, self.cfg.max_loops - 1)
            s_emb = self.step_emb(mx.array([eff_idx]))
            for idx, layer in enumerate(self.core_layers):
                x, counts = layer(x, step_idx=eff_idx, step_emb=s_emb, mask=None)
                layer_counts[idx] = layer_counts[idx].at[eff_idx].add(counts)

            h_norm = self.norm_out(x)
            all_h.append(h_norm)
            all_halt_logits.append(self.halt_head(mx.mean(h_norm, axis=1)))

        # 最終ループのみで語彙予測ロスを計算（32,768次元の計算を1回に削減しメモリ・速度を最適化）
        final_logits = self.lm_head(all_h[-1])
        targets_blk = clean_ids.reshape(B * n_blocks, blk)
        mask_f = mask_bool.reshape(B * n_blocks, blk).astype(mx.float32)
        inv_t_blk = mx.broadcast_to(inv_t[:, None], (B, n_blocks)).reshape(B * n_blocks)

        ce = nn.losses.cross_entropy(final_logits, targets_blk, reduction="none")
        blk_ce = mx.sum(ce * mask_f, axis=-1) / mx.maximum(mx.sum(mask_f, axis=-1), 1.0)
        main_loss = mx.mean(blk_ce * inv_t_blk)

        # PonderNet 停止分布 + 最終表現との差分による Halt 学習（両端に stop_gradient で思考崩壊を防止）
        halt_probs = [mx.sigmoid(hl.astype(mx.float32)) for hl in all_halt_logits]
        unhalted = mx.ones_like(halt_probs[0])
        step_weights = []
        for s in range(num_loops):
            if s == num_loops - 1:
                p_s = unhalted
            else:
                p_s = unhalted * halt_probs[s]
                unhalted = unhalted * (1.0 - halt_probs[s])
            step_weights.append(p_s)

        h_target = mx.stop_gradient(all_h[-1].astype(mx.float32))
        halt_refine_loss = mx.array(0.0, dtype=mx.float32)
        for s in range(num_loops):
            diff = mx.stop_gradient(mx.mean((all_h[s].astype(mx.float32) - h_target) ** 2, axis=(1, 2)))
            halt_refine_loss = halt_refine_loss + mx.mean(step_weights[s][:, 0] * diff)

        prior_p = getattr(self.cfg, "halt_prior_p", 0.35)
        kl_weight = getattr(self.cfg, "halt_kl_weight", 0.02)
        kl_loss = mx.array(0.0, dtype=mx.float32)
        rem_prior = 1.0
        for s in range(num_loops):
            prior_s = rem_prior if s == num_loops - 1 else rem_prior * prior_p
            rem_prior *= (1.0 - prior_p)
            p_s = mx.clip(step_weights[s], 1e-6, 1.0)
            kl_loss = kl_loss + mx.mean(p_s * (mx.log(p_s) - math.log(max(prior_s, 1e-6))))

        total_loss = main_loss + 0.5 * halt_refine_loss + kl_weight * kl_loss
        return total_loss, layer_counts

    def generate_diffusion(
        self,
        prompt_ids: mx.array,
        num_blocks_to_gen: int = 4,
        denoise_steps: int = 8,
        loops_per_step: int = 4,
        temperature: float = 0.7,
        halt_threshold: float = 0.6,
    ) -> mx.array:
        """
        halt_threshold:
          - 0.3〜0.4: 自信がある箇所は1〜2ループで即打ち切り（爆速モード）
          - 0.6〜0.7: バランス型（標準）
          - 1.0: Halt無効（必ず loops_per_step 回フル思考）
        """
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
            step_ctx = mx.broadcast_to(curr_ctx[:, -1:, :], (B, blk, self.cfg.dim))

            for step in range(denoise_steps):
                x = self.embed(tokens) + step_ctx
                cum_halt = 0.0
                rem_prob = 1.0

                for loop_idx in range(loops_per_step):
                    x, logits, halt_logit, _ = self._compiled_denoise_step(x, loop_idx)
                    if halt_threshold < 1.0 and loop_idx < loops_per_step - 1:
                        h_prob = float(mx.mean(mx.sigmoid(halt_logit.astype(mx.float32))).item())
                        cum_halt += rem_prob * h_prob
                        rem_prob *= (1.0 - h_prob)
                        if cum_halt >= halt_threshold:
                            break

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
    out = model.generate_diffusion(prompt, num_blocks_to_gen=2, denoise_steps=4, halt_threshold=0.6)
    mx.eval(out)
    print(f"Sparse MoE Diffusion Output shape: {out.shape}")