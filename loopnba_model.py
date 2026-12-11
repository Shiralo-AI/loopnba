import math
from typing import Tuple, Optional, List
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

        # 公式 Mamba-2 準拠の時間減衰初期化（長期・短期の記憶ヘッドをバランスよく配置）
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


class LoopedMambaMoEBlock(nn.Module):
    """Attentionゼロの純粋 SSM (Mamba-2) + ループ対応 MoE コアブロック"""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.mamba = Mamba2Block(cfg)
        self.norm2 = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.moe = MoELayer(cfg)

    def __call__(
        self,
        x: mx.array,
        step_idx: int,
        step_emb: mx.array,
        state: Optional[Tuple[mx.array, mx.array]] = None,
    ) -> Tuple[mx.array, mx.array, Tuple[mx.array, mx.array]]:
        x, next_state = self.mamba(x + step_emb.astype(x.dtype), state=state)
        moe_out, expert_counts = self.moe(self.norm2(x), step_idx=step_idx, step_emb=step_emb)
        return x + moe_out, expert_counts, next_state


class HybridLoopedDiffusionLM(nn.Module):
    """
    Attention ゼロ・KVキャッシュ 0バイトの純粋 Looped Mamba-2 MoE
    ＋ Multi-Token Diffusion Draft 推敲モデル（ユーザー調整可能 Halt 付き）
    """
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.draft_horizon = getattr(cfg, "draft_horizon", 4)
        self.draft_top_k = getattr(cfg, "draft_top_k", 32)

        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.stem_mamba = Mamba2Block(cfg)

        self.core_layers = [LoopedMambaMoEBlock(cfg) for _ in range(cfg.core_layers)]
        self.step_emb = nn.Embedding(cfg.max_loops, cfg.dim)

        self.norm_out = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

        # 未来 H トークン（t+1 .. t+H）を並列予測するマルチトークン・ドラフトヘッド
        # h=0 は標準 lm_head を直接使い、h=1..H-1 は残差アダプタ経由で予測
        self.horizon_proj = [
            nn.Linear(cfg.dim, cfg.dim, bias=False) for _ in range(max(0, self.draft_horizon - 1))
        ]
        # 予測した未来 H トークンの下書き埋め込みを次ループへ戻して同時推敲する融合層
        self.draft_fuse = nn.Linear(self.draft_horizon * cfg.dim, cfg.dim, bias=False)
        self.norm_fuse = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)

        # トークン単位の動的打ち切り（Halt）判定ヘッド
        self.halt_head = nn.Linear(cfg.dim, 1, bias=True)
        self.halt_head.bias = mx.array([-1.5])

    def _predict_multi_horizon(self, x: mx.array) -> List[mx.array]:
        """現在の隠れ状態 x (B, L, D) から未来 H トークン分のロジットリストを返す"""
        h_norm = self.norm_out(x)
        logits_list = [self.lm_head(h_norm)]
        for proj in self.horizon_proj:
            h_fut = self.norm_out(x + proj(h_norm))
            logits_list.append(self.lm_head(h_fut))
        return logits_list

    def _draft_feedback_emb(self, logits_list: List[mx.array], dtype: mx.Dtype) -> mx.array:
        """Top-K 確率の期待埋め込みを計算し、次ループの推敲入力を生成（省メモリ・完全因果）"""
        K = self.draft_top_k
        embs = []
        for logits in logits_list:
            lg = mx.stop_gradient(logits.astype(mx.float32))
            top_idx = mx.argpartition(-lg, kth=K - 1, axis=-1)[..., :K]
            top_vals = mx.take_along_axis(lg, top_idx, axis=-1)
            top_probs = mx.softmax(top_vals, axis=-1).astype(dtype)     # (B, L, K)
            gathered = self.embed.weight[top_idx]                       # (B, L, K, D)
            soft_emb = mx.sum(gathered * top_probs[..., None], axis=-2) # (B, L, D)
            embs.append(soft_emb)

        concat_embs = mx.concatenate(embs, axis=-1)  # (B, L, H * D)
        return self.norm_fuse(self.draft_fuse(concat_embs))

    def forward_loops(
        self,
        input_ids: mx.array,
        num_loops: Optional[int] = None,
        return_all_steps: bool = False,
    ):
        loops = num_loops or self.cfg.default_loops
        x = self.embed(input_ids)
        x, _ = self.stem_mamba(x)

        layer_counts = [
            mx.zeros((self.cfg.max_loops, self.cfg.num_routed_experts), dtype=mx.float32)
            for _ in self.core_layers
        ]
        all_step_logits = []
        all_halt_logits = []

        for step in range(loops):
            eff_idx = min(step, self.cfg.max_loops - 1)
            s_emb = self.step_emb(mx.array([eff_idx]))

            for idx, layer in enumerate(self.core_layers):
                x, counts, _ = layer(x, step_idx=eff_idx, step_emb=s_emb, state=None)
                layer_counts[idx] = layer_counts[idx].at[eff_idx].add(counts)

            logits_list = self._predict_multi_horizon(x)
            if return_all_steps:
                all_step_logits.append(logits_list)
                all_halt_logits.append(self.halt_head(self.norm_out(x)))

            # 最終ループ以外は、予測した未来4トークンの下書きを戻して次ループで同時推敲
            if step < loops - 1:
                x = x + self._draft_feedback_emb(logits_list, x.dtype)

        if return_all_steps:
            return all_step_logits, all_halt_logits, layer_counts
        return logits_list, layer_counts

    def update_moe_biases(self, accum_layer_counts: list, update_rate: float):
        for layer, counts in zip(self.core_layers, accum_layer_counts):
            layer.moe.update_bias(counts, update_rate)

    def __call__(
        self,
        input_ids: mx.array,
        num_loops: Optional[int] = None,
    ) -> Tuple[List[mx.array], list]:
        return self.forward_loops(input_ids, num_loops=num_loops, return_all_steps=False)

    def compute_loss_with_halt(
        self,
        chunk_ids: mx.array,
        num_loops: int,
    ) -> Tuple[mx.array, list]:
        """
        chunk_ids: (B, L + H)
          - 入力: chunk_ids[:, :L]
          - 正解: h=0..H-1 に対して chunk_ids[:, 1+h : L+1+h]
        全ループの Multi-Token 予測改善 + PonderNet 動的 Halt を同時学習
        """
        H = self.draft_horizon
        L = chunk_ids.shape[1] - H
        input_ids = chunk_ids[:, :L]
        targets_list = [chunk_ids[:, 1 + h : L + 1 + h] for h in range(H)]

        # 近い未来ほど重みを高くしつつ、4トークン先まで同時に学習（合計重み = 1.0）
        raw_h_weights = [1.0 / (1.0 + 0.5 * h) for h in range(H)]
        w_sum = sum(raw_h_weights)
        h_weights = [w / w_sum for w in raw_h_weights]

        all_step_logits, all_halt_logits, layer_counts = self.forward_loops(
            input_ids, num_loops=num_loops, return_all_steps=True
        )

        # PonderNet 停止確率分布の計算（トークン単位: 各 (B, L, 1)）
        halt_probs = [mx.sigmoid(hl.astype(mx.float32)) for hl in all_halt_logits]
        unhalted = mx.ones_like(halt_probs[0])
        step_weights = []
        for s in range(num_loops):
            if s == num_loops - 1:
                p_s = unhalted
            else:
                p_s = unhalted * halt_probs[s]
                unhalted = unhalted * (1.0 - halt_probs[s])
            step_weights.append(p_s[..., 0])  # (B, L)

        # 各ループ s での Multi-Token Cross-Entropy 損失
        step_ce_losses = []
        for s in range(num_loops):
            ce_s = mx.array(0.0, dtype=mx.float32)
            for h in range(H):
                ce_sh = nn.losses.cross_entropy(all_step_logits[s][h], targets_list[h], reduction="none")
                ce_s = ce_s + h_weights[h] * ce_sh  # (B, L)
            step_ce_losses.append(ce_s)

        # 最終ループの確実な予測損失 + PonderNet 期待損失（深いループほど下がるなら継続を学習）
        final_task_loss = mx.mean(step_ce_losses[-1])
        ponder_task_loss = mx.array(0.0, dtype=mx.float32)
        for s in range(num_loops):
            ponder_task_loss = ponder_task_loss + mx.mean(step_weights[s] * step_ce_losses[s])

        # 幾何分布事前分布との KL ダイバージェンス（Halt 崩壊の防止）
        prior_p = getattr(self.cfg, "halt_prior_p", 0.35)
        kl_weight = getattr(self.cfg, "halt_kl_weight", 0.02)
        kl_loss = mx.array(0.0, dtype=mx.float32)
        rem_prior = 1.0
        for s in range(num_loops):
            prior_s = rem_prior if s == num_loops - 1 else rem_prior * prior_p
            rem_prior *= (1.0 - prior_p)
            p_s = mx.clip(step_weights[s], 1e-6, 1.0)
            kl_loss = kl_loss + mx.mean(p_s * (mx.log(p_s) - math.log(max(prior_s, 1e-6))))

        total_loss = 0.7 * final_task_loss + 0.3 * ponder_task_loss + kl_weight * kl_loss
        return total_loss, layer_counts

    def _step_ssm_and_draft(
        self,
        tokens: mx.array,
        stem_state: Tuple[mx.array, mx.array],
        core_states: List[List[Tuple[mx.array, mx.array]]],
        loops_per_step: int,
        halt_threshold: float,
    ):
        """
        1〜H トークンを Mamba-2 の O(1) ステートへ送り込み、
        最後の位置から未来 H トークンの下書きをループ推敲して返す（KVキャッシュ 0バイト）
        """
        x, next_stem_state = self.stem_mamba(self.embed(tokens), state=stem_state)
        _, L_cur, _ = x.shape

        next_core_states = []
        cum_halt = 0.0
        rem_prob = 1.0
        logits_list = None

        for loop_idx in range(loops_per_step):
            eff_idx = min(loop_idx, self.cfg.max_loops - 1)
            s_emb = self.step_emb(mx.array([eff_idx]))

            layer_states_out = []
            for l_idx, layer in enumerate(self.core_layers):
                x, _, st_out = layer(x, step_idx=eff_idx, step_emb=s_emb, state=core_states[loop_idx][l_idx])
                layer_states_out.append(st_out)
            next_core_states.append(layer_states_out)

            # 末尾トークン位置で未来 H トークンを下書き
            x_last = x[:, -1:, :]
            logits_list = self._predict_multi_horizon(x_last)

            if halt_threshold < 1.0 and loop_idx < loops_per_step - 1:
                h_logit = self.halt_head(self.norm_out(x_last))
                h_prob = float(mx.mean(mx.sigmoid(h_logit.astype(mx.float32))).item())
                cum_halt += rem_prob * h_prob
                rem_prob *= (1.0 - h_prob)
                if cum_halt >= halt_threshold:
                    for rem_idx in range(loop_idx + 1, loops_per_step):
                        next_core_states.append(core_states[rem_idx])
                    break

            if loop_idx < loops_per_step - 1:
                fb = self._draft_feedback_emb(logits_list, x.dtype)
                if L_cur == 1:
                    x = x + fb
                else:
                    x = mx.concatenate([x[:, :-1, :], x_last + fb], axis=1)

        return logits_list, next_stem_state, next_core_states

    def generate_diffusion(
        self,
        prompt_ids: mx.array,
        max_new_tokens: int = 96,
        loops_per_step: int = 4,
        temperature: float = 0.7,
        halt_threshold: float = 0.6,
        accept_threshold: float = 0.55,
    ) -> mx.array:
        """
        KVキャッシュ完全ゼロの並列ドラフト推敲生成:
          - loops_per_step: 未来4トークンを何ループ推敲するか（1〜8）
          - halt_threshold: 動的Halt感度（0.3=爆速 / 0.6=標準 / 1.0=最大ループ強制）
          - accept_threshold: 並列確定の確信度閾値（0.0=常に4トークン同時確定 / 0.55=適応的並列 / 1.0=1トークンずつ確定）
        """
        B, _ = prompt_ids.shape
        dtype = self.embed.weight.dtype

        stem_state = self.stem_mamba.init_state(B, dtype)
        core_states = [
            [layer.mamba.init_state(B, dtype) for layer in self.core_layers]
            for _ in range(loops_per_step)
        ]

        # プロンプト全体を一度にチャンク並列処理して O(1) ステートへ圧縮
        logits_list, stem_state, core_states = self._step_ssm_and_draft(
            prompt_ids, stem_state, core_states, loops_per_step, halt_threshold
        )
        mx.eval(logits_list, stem_state, core_states)

        generated = [prompt_ids]
        total_gen = 0

        while total_gen < max_new_tokens:
            # 未来 H トークンの候補と確信度を一括サンプリング
            cand_tokens = []
            cand_confs = []
            for h_logits in logits_list:
                lg = h_logits[:, 0, :].astype(mx.float32) / max(temperature, 1e-5)
                probs = mx.softmax(lg, axis=-1)
                tok = mx.random.categorical(lg)  # (B,)
                conf = mx.take_along_axis(probs, tok[:, None], axis=-1)[:, 0]
                cand_tokens.append(tok)
                cand_confs.append(conf)

            mx.eval(cand_tokens, cand_confs)

            # 先頭1トークンは必ず確定し、2〜Hトークン目は確信度が閾値以上なら並列一括確定
            n_accept = 1
            for h in range(1, min(self.draft_horizon, max_new_tokens - total_gen)):
                if float(mx.min(cand_confs[h]).item()) >= accept_threshold:
                    n_accept += 1
                else:
                    break

            accepted_chunk = mx.stack(cand_tokens[:n_accept], axis=1)  # (B, n_accept)
            generated.append(accepted_chunk)
            total_gen += n_accept

            if total_gen >= max_new_tokens:
                break

            # 確定した n_accept トークンを O(1) ステートへ反映し、次の H トークンを推敲
            logits_list, stem_state, core_states = self._step_ssm_and_draft(
                accepted_chunk, stem_state, core_states, loops_per_step, halt_threshold
            )

        return mx.concatenate(generated, axis=1)