# ERNIE-5.5-Flash-Preview -- `model_type: ernie5_5_moe` (280B-A14B).
#
# Port OdyssAI (2026-11-29). Pas de reference transformers (PR #50812 fermee).
# Sources de la semantique, lues dans le code :
#   - vLLM-ERNIE ba322a5 (src/vllm_ernie/models/ernie5_5/nvidia/{attention,moe,model}.py)
#     au-dessus de vLLM 0.32.0 (vllm/models/deepseek_v4/{attention,compressor}.py) ;
#   - SGLang c8bade9 (python/sglang/srt/models/ernie55.py) ;
#   - fonctions de reference torch des tests Baidu (tests/models/ernie5_5/test_mhc.py,
#     test_multimax.py) et vllm/model_executor/kernels/mhc/torch.py.
#
# Les couches HCA (37 sur 43, ratio 128) sont l'attention DeepSeek-V4 a compression 128
# (vLLM : Ernie5_5HCAAttentionMixin sur DeepseekV4Attention) ; on reprend donc les pieces
# de deepseek_v4.py (RoPE YaRN, Compressor avec APE, PoolingCache, noyau sinkhorn), plus
# les ajouts ERNIE : porte de sortie sigmoid(o_gate(qr)) avant wo_b, melange de tetes VHA
# (I + V U^T) avant la RoPE inverse. Les 6 couches MLA-DSA (compress_ratio -2) suivent le
# MLA de deepseek_v32 avec : sink d'attention (softmax_offset), meme porte et VHA sur la
# sortie des tetes, et un indexeur qui ne note que les tokens plus vieux que la fenetre
# glissante de 128, dont le top-2048 est fusionne avec cette fenetre (merge_swa_topk).
#
# Ecarts ERNIE vs DeepSeek-V4 hors attention :
#   - mHC : facteur RMS 1 / (sqrt(mean(x^2)) + eps), eps HORS de la racine (test_mhc.py) ;
#   - activation SiTU : beta*tanh(g/beta)*sigmoid(g) * lbeta*tanh(u/lbeta), en fp32 ;
#   - MoE latent : fc1_latent_proj -> experts (espace 2048) -> combine -> latent_norm ->
#     fc2_latent_proj ; l'expert partage lit l'etat cache d'origine ;
#   - routage : sigmoid(l0) + sigmoid(l1) (deux routeurs), top-k sur score + biais,
#     renormalisation, x echelle apprise par expert (le scalaire 3.0 ne sert pas) ;
#   - tete : logits fp32 puis multimax.
#
# Hors v1 : DSpark (`model.mtp.*`), routage de tetes FlashIndexer (pas de poids), TP/PP.
# Les poids attendus sont ceux ecrits par le dispatcher mlxconvert `ernie5_5_moe`
# (noms DeepSeek-V4 : attn/ffn/attn_hc/ffn_hc/hc_head).

from dataclasses import dataclass, field
from functools import partial
from typing import Any, Dict, List, Optional

import mlx.core as mx
import mlx.nn as nn

from . import dsv4_hyper_connection as _dhc
from .base import BaseModelArgs, create_attention_mask, scaled_dot_product_attention
from .cache import CacheList, KVCache, RotatingKVCache
from .deepseek_v4 import Compressor, DeepseekV4RoPE, _extend_mask
from .dsv4_cache import PoolingCache
from .dsv4_hyper_connection import hc_expand
from .mla import MultiLinear
from .switch_layers import SwitchGLU


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "ernie5_5_moe"
    vocab_size: int = 201216
    hidden_size: int = 4096
    intermediate_size: int = 14336
    moe_intermediate_size: int = 2048
    moe_latent_size: int = 2048
    num_hidden_layers: int = 43
    num_attention_heads: int = 64
    head_dim: int = 512
    q_lora_rank: int = 1024
    qk_rope_head_dim: int = 64
    o_groups: int = 8
    o_lora_rank: int = 1024
    sliding_window: int = 128
    compress_ratios: List[int] = field(default_factory=list)
    compress_rope_theta: float = 160000.0
    rope_theta: float = 8000000.0
    rope_scaling: Optional[Dict] = None
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-6
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    hybrid_mla_num_attention_heads: int = 64
    hybrid_mla_q_lora_rank: int = 1024
    hybrid_mla_kv_lora_rank: int = 512
    hybrid_mla_qk_nope_head_dim: int = 192
    hybrid_mla_qk_rope_head_dim: int = 64
    hybrid_mla_v_head_dim: int = 256
    index_n_heads: int = 64
    index_head_dim: int = 128
    index_topk: int = 2048
    n_routed_experts: int = 512
    n_shared_experts: int = 1
    num_experts_per_tok: int = 10
    first_k_dense_replace: int = 1
    norm_topk_prob: bool = True
    activation_situ_beta: float = 4.0
    activation_situ_linear_beta: float = 25.0
    tie_word_embeddings: bool = False

    @classmethod
    def from_dict(cls, params):
        # The converted config nests the text config (transformers 5.x crashes on a flat
        # config with rope_scaling for an unknown model_type when loading the tokenizer).
        return super().from_dict({**params, **params.get("text_config", {})})

    def __post_init__(self):
        if len(self.compress_ratios) != self.num_hidden_layers:
            raise ValueError(
                f"compress_ratios: {len(self.compress_ratios)} entries for "
                f"{self.num_hidden_layers} layers"
            )
        bad = sorted({r for r in self.compress_ratios if r != 128 and r > 0})
        if bad:
            raise ValueError(f"ERNIE 5.5: unsupported compress ratios {bad}")


def _is_mla(args: ModelArgs, layer_idx: int) -> bool:
    return args.compress_ratios[layer_idx] <= 0


# ----- mHC (eps outside the square root) ---------------------------------------


def _rms_factor_mixes(flat: mx.array, fn: mx.array, eps: float) -> mx.array:
    # test_mhc.py:_mhc_pre_ref : (x @ fn^T) / (sqrt(mean(x^2)) + eps)
    rms = mx.sqrt(mx.mean(flat * flat, axis=-1, keepdims=True)) + eps
    return (flat @ fn.T) / rms


class HyperConnection(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.hc_mult = args.hc_mult
        self.sinkhorn_iters = args.hc_sinkhorn_iters
        self.hc_eps = args.hc_eps
        self.norm_eps = args.rms_norm_eps
        mix = (2 + self.hc_mult) * self.hc_mult
        self.fn = mx.zeros((mix, self.hc_mult * args.hidden_size), dtype=mx.float32)
        self.base = mx.zeros((mix,), dtype=mx.float32)
        self.scale = mx.ones((3,), dtype=mx.float32)

    def __call__(self, x: mx.array):
        y = x.astype(mx.float32)
        mixes = _rms_factor_mixes(y.flatten(-2), self.fn, self.norm_eps)
        use_ops = (
            self.training
            or mx.default_device() != mx.gpu
            or _dhc._hc_sinkhorn_collapse_kernel is None
        )
        hc_func = _dhc._hc_ops if use_ops else _dhc._hc_kernel
        return hc_func(
            x, y, mixes, self.scale, self.base,
            self.hc_mult, self.sinkhorn_iters, self.hc_eps,
        )


class HyperHead(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.hc_mult = args.hc_mult
        self.norm_eps = args.rms_norm_eps
        self.hc_eps = args.hc_eps
        self.fn = mx.zeros((self.hc_mult, self.hc_mult * args.hidden_size), dtype=mx.float32)
        self.base = mx.zeros((self.hc_mult,), dtype=mx.float32)
        self.scale = mx.ones((1,), dtype=mx.float32)

    def __call__(self, x: mx.array):
        y = x.astype(mx.float32)
        mixes = _rms_factor_mixes(y.flatten(-2), self.fn, self.norm_eps)
        pre = mx.sigmoid(mixes * self.scale + self.base) + self.hc_eps
        return (pre[..., None] * y).sum(axis=2).astype(x.dtype)


# ----- shared attention pieces -------------------------------------------------------


def _vha_mix(o: mx.array, u: mx.array, v: mx.array) -> mx.array:
    """o[h] <- sum_g (I + V U^T)[h, g] o[g] over the head axis of o [B, H, L, D]."""
    B, H, L, D = o.shape
    m = mx.eye(H, dtype=mx.float32) + v.astype(mx.float32) @ u.astype(mx.float32).T
    out = m @ o.astype(mx.float32).reshape(B, H, L * D)
    return out.reshape(B, H, L, D).astype(o.dtype)


class HCAAttention(nn.Module):
    """DeepSeek-V4 compressed attention (ratio 128) + ERNIE output gate and VHA."""

    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.args = args
        self.compress_ratio = args.compress_ratios[layer_idx]
        self.n_heads = args.num_attention_heads
        self.head_dim = args.head_dim
        self.o_groups = args.o_groups
        self.scale = self.head_dim**-0.5

        self.wq_a = nn.Linear(args.hidden_size, args.q_lora_rank, bias=False)
        self.q_norm = nn.RMSNorm(args.q_lora_rank, eps=args.rms_norm_eps)
        self.wq_b = nn.Linear(args.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.o_gate = nn.Linear(
            args.q_lora_rank, args.o_groups * args.o_lora_rank, bias=False
        )
        self.wkv = nn.Linear(args.hidden_size, self.head_dim, bias=False)
        self.kv_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.wo_a = MultiLinear(
            self.n_heads * self.head_dim // args.o_groups, args.o_lora_rank, args.o_groups
        )
        self.wo_b = nn.Linear(args.o_groups * args.o_lora_rank, args.hidden_size, bias=False)
        self.vha_u = mx.zeros((self.n_heads, self.n_heads // 4))
        self.vha_v = mx.zeros((self.n_heads, self.n_heads // 4))
        self.attn_sink = mx.zeros((self.n_heads,), dtype=mx.float32)
        # build_deepseek_v4_rope : compressed layers use YaRN at compress_rope_theta
        self.rope = DeepseekV4RoPE(
            args.qk_rope_head_dim,
            args.compress_rope_theta,
            args.rope_scaling,
            args.max_position_embeddings,
        )
        self.compressor = Compressor(args, self.compress_ratio, self.head_dim)

    def __call__(self, x: mx.array, mask: Optional[mx.array], cache: Optional[Any]):
        B, L, _ = x.shape
        local_cache = cache[0] if cache is not None else None
        pool_cache = cache[1] if cache is not None else None
        offset = local_cache.offset if local_cache is not None else 0

        qr = self.q_norm(self.wq_a(x))
        gate = self.o_gate(qr)
        q = self.wq_b(qr).reshape(B, L, self.n_heads, self.head_dim)
        q = mx.fast.rms_norm(q, None, self.args.rms_norm_eps)
        q = self.rope(q.transpose(0, 2, 1, 3), offset)

        kv = self.kv_norm(self.wkv(x)).reshape(B, 1, L, self.head_dim)
        kv = self.rope(kv, offset)
        if local_cache is not None:
            kv, _ = local_cache.update_and_fetch(kv, mx.zeros((B, 1, L, 0)))

        pooled = self.compressor(x, pool_cache, offset)
        pooled_mask = None
        if pooled.shape[1] > 0:
            if pool_cache is not None:
                pooled_mask = pool_cache.make_mask(L, offset)
            elif L > 1:
                # no cache: pooled block i is complete for query p iff i < (p + 1) // ratio
                q_end = mx.arange(offset + 1, offset + L + 1)[:, None] // self.compress_ratio
                pooled_mask = mx.arange(pooled.shape[1])[None] < q_end
            kv = mx.concatenate([kv, pooled[:, None]], axis=2)
        mask = _extend_mask(mask, pooled_mask, kv.shape[2])

        out = scaled_dot_product_attention(
            q, kv, kv, cache=local_cache, scale=self.scale, mask=mask,
            sinks=self.attn_sink.astype(q.dtype),
        )
        # VHA mixes heads, the inverse RoPE rotates every head alike: order is free.
        out = _vha_mix(out, self.vha_u, self.vha_v)
        out = self.rope(out, offset, inverse=True)

        out = out.reshape(B, self.o_groups, -1, L, self.head_dim)
        out = out.transpose(0, 1, 3, 2, 4).flatten(-2)
        out = self.wo_a(out)
        out = out.transpose(0, 2, 1, 3).flatten(-2)
        return self.wo_b(out * mx.sigmoid(gate))


class Indexer(nn.Module):
    """Lightning indexer over the tokens older than the sliding window.

    The reference applies a Hadamard transform to q and k only to quantize them
    (FP8 / FP4 cache); it is orthonormal, so q.k is unchanged and it is omitted here.
    """

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.index_topk = args.index_topk
        self.window = args.sliding_window
        self.wq_b = nn.Linear(
            args.hybrid_mla_q_lora_rank, self.n_heads * self.head_dim, bias=False
        )
        self.wk = nn.Linear(args.hidden_size, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
        self.weights_proj = nn.Linear(args.hidden_size, self.n_heads, bias=False)
        self.weights_scale = self.head_dim**-0.5 * self.n_heads**-0.5
        # partial NeoX RoPE on the leading rope dims, plain theta (mla_rope_parameters)
        self.rope = nn.RoPE(
            args.hybrid_mla_qk_rope_head_dim, traditional=False, base=args.rope_theta
        )

    def __call__(self, x: mx.array, qr: mx.array, offset: int, cache: Optional[Any]):
        B, L, _ = x.shape
        q = self.wq_b(qr).reshape(B, L, self.n_heads, self.head_dim).swapaxes(1, 2)
        k = self.k_norm(self.wk(x)).reshape(B, 1, L, self.head_dim)
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)
        if cache is not None:
            k, _ = cache.update_and_fetch(k, mx.zeros((B, 1, L, 0), dtype=k.dtype))
        S = k.shape[2]
        # merge_swa_topk : every query is dense while seq <= window + topk
        if S <= self.window + self.index_topk:
            return None

        w = self.weights_proj(x).astype(mx.float32) * self.weights_scale
        w = w.swapaxes(-1, -2)[..., None]  # [B, H, L, 1]
        scores = None
        for h in range(self.n_heads):
            s = mx.maximum(q[:, h : h + 1] @ k.swapaxes(-1, -2), 0).astype(mx.float32)
            s = s * w[:, h : h + 1]
            scores = s if scores is None else scores + s
        q_pos = mx.arange(offset, offset + L)[:, None]
        old = mx.arange(S)[None] <= q_pos - self.window  # [L, S]
        scores = mx.where(old, scores, -mx.inf)
        topk = mx.argpartition(-scores, kth=self.index_topk - 1, axis=-1)
        return topk[..., : self.index_topk]  # [B, 1, L, topk]


class MLAAttention(nn.Module):
    """MLA + DSA (deepseek_v32) with attention sink, output gate and VHA."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_heads = args.hybrid_mla_num_attention_heads
        self.q_lora_rank = args.hybrid_mla_q_lora_rank
        self.kv_lora_rank = args.hybrid_mla_kv_lora_rank
        self.nope_dim = args.hybrid_mla_qk_nope_head_dim
        self.rope_dim = args.hybrid_mla_qk_rope_head_dim
        self.v_dim = args.hybrid_mla_v_head_dim
        self.q_head_dim = self.nope_dim + self.rope_dim
        self.scale = self.q_head_dim**-0.5
        self.window = args.sliding_window
        eps = args.rms_norm_eps

        self.q_a_proj = nn.Linear(args.hidden_size, self.q_lora_rank, bias=False)
        self.q_a_layernorm = nn.RMSNorm(self.q_lora_rank, eps=eps)
        self.q_b_proj = nn.Linear(self.q_lora_rank, self.n_heads * self.q_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(
            args.hidden_size, self.kv_lora_rank + self.rope_dim, bias=False
        )
        self.kv_a_layernorm = nn.RMSNorm(self.kv_lora_rank, eps=eps)
        self.embed_q = MultiLinear(self.nope_dim, self.kv_lora_rank, self.n_heads)
        self.unembed_out = MultiLinear(self.kv_lora_rank, self.v_dim, self.n_heads)
        self.o_proj = nn.Linear(self.n_heads * self.v_dim, args.hidden_size, bias=False)
        self.o_gate = nn.Linear(self.q_lora_rank, self.n_heads * self.v_dim, bias=False)
        self.vha_u = mx.zeros((self.n_heads, self.n_heads // 4))
        self.vha_v = mx.zeros((self.n_heads, self.n_heads // 4))
        self.attn_sink = mx.zeros((self.n_heads,), dtype=mx.float32)
        # interleaved plain RoPE at rope_theta (YaRN belongs to the HCA layers)
        self.rope = nn.RoPE(self.rope_dim, traditional=True, base=args.rope_theta)
        self.indexer = Indexer(args)

    def __call__(self, x: mx.array, mask: Optional[mx.array], cache: Optional[Any]):
        B, L, _ = x.shape
        qr = self.q_a_layernorm(self.q_a_proj(x))
        gate = self.o_gate(qr)
        q = self.q_b_proj(qr).reshape(B, L, self.n_heads, self.q_head_dim)
        q_nope, q_pe = mx.split(q.transpose(0, 2, 1, 3), [self.nope_dim], axis=-1)
        ckv, k_pe = mx.split(self.kv_a_proj_with_mqa(x), [self.kv_lora_rank], axis=-1)
        k_pe = k_pe.reshape(B, L, 1, self.rope_dim).transpose(0, 2, 1, 3)
        kv_latent = self.kv_a_layernorm(ckv)[:, None]

        offset = cache[0].offset if cache is not None else 0
        q_pe = self.rope(q_pe, offset)
        k_pe = self.rope(k_pe, offset)
        if cache is not None:
            kv_latent, k_pe = cache[0].update_and_fetch(kv_latent, k_pe)
        S = kv_latent.shape[2]

        topk = self.indexer(x, qr, offset, cache[1] if cache is not None else None)
        if cache is not None:
            # keep the indexer cache in the graph even when its top-k is unused
            cache[0].keys = mx.depends(cache[0].keys, cache[1].keys)
        if topk is not None:
            topk = mx.stop_gradient(topk)
            if L == 1:
                win = mx.broadcast_to(
                    mx.arange(S - self.window, S, dtype=topk.dtype),
                    topk.shape[:-1] + (self.window,),
                )
                idx = mx.concatenate([topk, win], axis=-1)[:, :, 0, :, None]
                kv_latent = mx.take_along_axis(
                    kv_latent, mx.broadcast_to(idx, idx.shape[:-1] + (self.kv_lora_rank,)),
                    axis=2,
                )
                k_pe = mx.take_along_axis(
                    k_pe, mx.broadcast_to(idx, idx.shape[:-1] + (self.rope_dim,)), axis=2
                )
                mask = None
            else:
                q_pos = mx.arange(offset, offset + L)[:, None]
                k_pos = mx.arange(S)[None]
                old = k_pos <= q_pos - self.window
                recent = (k_pos <= q_pos) & ~old
                shape = list(topk.shape)
                shape[-1] = S
                picked = mx.put_along_axis(
                    mx.zeros(shape, dtype=mx.bool_), topk, mx.array(True), axis=-1
                )
                mask = (picked & old) | recent

        pe_scores = (q_pe * self.scale) @ k_pe.swapaxes(-1, -2)
        if mask is not None:
            pe_scores = mx.where(
                mask, pe_scores, mx.array(mx.finfo(pe_scores.dtype).min, pe_scores.dtype)
            )
        sinks = self.attn_sink.astype(q_nope.dtype)
        if L == 1:
            out = scaled_dot_product_attention(
                self.embed_q(q_nope), kv_latent, kv_latent, cache=None,
                scale=self.scale, mask=pe_scores, sinks=sinks,
            )
            out = self.unembed_out(out)
        else:
            k = self.embed_q(kv_latent, transpose=False)
            v = self.unembed_out(kv_latent)
            out = scaled_dot_product_attention(
                q_nope, k, v, cache=None, scale=self.scale, mask=pe_scores, sinks=sinks
            )
        out = _vha_mix(out, self.vha_u, self.vha_v)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(out * mx.sigmoid(gate))


# ----- feed-forward --------------------------------------------------------------------


@partial(mx.compile, shapeless=True)
def _situ_glu(up: mx.array, gate: mx.array, beta: float, linear_beta: float) -> mx.array:
    # vllm SituAndMul.forward_native
    g = gate.astype(mx.float32)
    u = up.astype(mx.float32)
    g = beta * mx.tanh(g / beta) * mx.sigmoid(g)
    u = linear_beta * mx.tanh(u / linear_beta)
    return (g * u).astype(gate.dtype)


class SiTU(nn.Module):
    def __init__(self, beta: float, linear_beta: float):
        super().__init__()
        self.beta = float(beta)
        self.linear_beta = float(linear_beta)

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        return _situ_glu(x, gate, self.beta, self.linear_beta)


class MLP(nn.Module):
    def __init__(self, args: ModelArgs, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(args.hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(args.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, args.hidden_size, bias=False)
        self.act = SiTU(args.activation_situ_beta, args.activation_situ_linear_beta)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(self.act(self.up_proj(x), self.gate_proj(x)))


@mx.compile
def _route(logits, bias, expert_scale, top_k: int, n_experts: int, renorm: bool):
    # nvidia/moe.py split_sigmoid_sum + _ernie5_5_routing_torch
    scores = mx.sigmoid(logits[..., :n_experts]) + mx.sigmoid(logits[..., n_experts:])
    inds = mx.argpartition(-(scores + bias), kth=top_k - 1, axis=-1)[..., :top_k]
    weights = mx.take_along_axis(scores, inds, axis=-1)
    if renorm:
        weights = weights / mx.maximum(weights.sum(axis=-1, keepdims=True), 1e-20)
    return inds, weights * expert_scale[inds]


class Router(nn.Module):
    """Split-feature routing: `gate.weight` and `gate.weight_1` stacked as [2E, H], fp32."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.n_experts = args.n_routed_experts
        self.renorm = args.norm_topk_prob
        self.weight = mx.zeros((2 * self.n_experts, args.hidden_size), dtype=mx.float32)
        self.e_score_correction_bias = mx.zeros((self.n_experts,), dtype=mx.float32)
        self.expert_scale = mx.ones((self.n_experts,), dtype=mx.float32)

    def __call__(self, x: mx.array):
        logits = x.astype(mx.float32) @ self.weight.T
        return _route(
            logits, self.e_score_correction_bias, self.expert_scale,
            self.top_k, self.n_experts, self.renorm,
        )


class MoE(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        latent = args.moe_latent_size
        self.gate = Router(args)
        self.fc1_latent_proj = nn.Linear(args.hidden_size, latent, bias=False)
        self.latent_norm = nn.RMSNorm(latent, eps=args.rms_norm_eps)
        self.fc2_latent_proj = nn.Linear(latent, args.hidden_size, bias=False)
        self.switch_mlp = SwitchGLU(
            latent,
            args.moe_intermediate_size,
            args.n_routed_experts,
            activation=SiTU(args.activation_situ_beta, args.activation_situ_linear_beta),
        )
        self.shared_experts = MLP(args, args.moe_intermediate_size * args.n_shared_experts)

    def __call__(self, x: mx.array) -> mx.array:
        inds, weights = self.gate(x)
        y = self.switch_mlp(self.fc1_latent_proj(x), inds)
        y = (y.astype(mx.float32) * weights[..., None]).sum(axis=-2).astype(x.dtype)
        y = self.fc2_latent_proj(self.latent_norm(y))
        return y + self.shared_experts(x)


# ----- model ---------------------------------------------------------------------------


class Block(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.is_mla = _is_mla(args, layer_idx)
        self.attn = MLAAttention(args) if self.is_mla else HCAAttention(args, layer_idx)
        if layer_idx < args.first_k_dense_replace:
            self.ffn = MLP(args, args.intermediate_size)
        else:
            self.ffn = MoE(args)
        self.attn_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.ffn_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.attn_hc = HyperConnection(args)
        self.ffn_hc = HyperConnection(args)

    def __call__(self, h: mx.array, mask: Optional[mx.array], cache: Optional[Any]):
        residual = h
        x, post, comb = self.attn_hc(h)
        x = self.attn(self.attn_norm(x), mask, cache)
        h = hc_expand(x, residual, post, comb)

        residual = h
        x, post, comb = self.ffn_hc(h)
        x = self.ffn(self.ffn_norm(x))
        return hc_expand(x, residual, post, comb)


class ErnieModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [Block(args, i) for i in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.hc_head = HyperHead(args)
        self._first_hca = next(i for i, l in enumerate(self.layers) if not l.is_mla)
        mla = [i for i, l in enumerate(self.layers) if l.is_mla]
        self._first_mla = mla[0] if mla else None

    def __call__(self, inputs: mx.array, cache: Optional[Any] = None) -> mx.array:
        h = self.embed_tokens(inputs)
        h = mx.contiguous(
            mx.broadcast_to(h[:, :, None, :], (*h.shape[:2], self.args.hc_mult, h.shape[-1]))
        )
        if cache is None:
            cache = [None] * len(self.layers)

        h0 = h[:, :, 0, :]
        c = cache[self._first_hca]
        hca_mask = create_attention_mask(
            h0, c[0] if c is not None else None,
            window_size=self.args.sliding_window, return_array=True,
        )
        mla_mask = None
        if self._first_mla is not None:
            c = cache[self._first_mla]
            mla_mask = create_attention_mask(
                h0, c[0] if c is not None else None, return_array=True
            )

        for layer, layer_cache in zip(self.layers, cache):
            h = layer(h, mla_mask if layer.is_mla else hca_mask, layer_cache)
        return self.norm(self.hc_head(h))


class Multimax(nn.Module):
    def __init__(self):
        super().__init__()
        self.ranges = mx.zeros((4,), dtype=mx.float32)
        self.ts = mx.zeros((4,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        # nvidia/model.py Ernie5_5ParallelLMHead.multimax (torch path)
        r, t = self.ranges, self.ts
        return (
            x
            + t[0] * nn.relu(r[0] - x)
            + t[1] * nn.relu(x - r[1])
            + t[2] * mx.square(nn.relu(r[2] - x))
            + t[3] * mx.square(nn.relu(x - r[3]))
        )


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = ErnieModel(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        self.multimax = Multimax()

    def __call__(self, inputs: mx.array, cache: Optional[Any] = None):
        h = self.model(inputs, cache)
        # the trainer computes logits and multimax in fp32 (vllm-ernie config head_dtype)
        if self.lm_head.weight.dtype == mx.float32:
            h = h.astype(mx.float32)
        return self.multimax(self.lm_head(h).astype(mx.float32))

    @property
    def layers(self):
        return self.model.layers

    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        # Weights come from the mlxconvert dispatcher already in final layout.
        # lm_head runs in fp32 like the reference; its bf16 copy on disk is exact.
        w = weights.get("lm_head.weight")
        if w is not None and w.dtype == mx.bfloat16:
            weights["lm_head.weight"] = w.astype(mx.float32)
        return weights

    @property
    def cast_predicate(self):
        def predicate(k):
            return not (
                "attn_sink" in k
                or "e_score_correction_bias" in k
                or "expert_scale" in k
                or ".gate.weight" in k
                or "_hc." in k
                or "hc_head." in k
                or "multimax." in k
                or "compressor.ape" in k
                or k == "lm_head.weight"
            )

        return predicate

    def make_cache(self):
        caches = []
        for layer in self.layers:
            if layer.is_mla:
                caches.append(CacheList(KVCache(), KVCache()))
            else:
                caches.append(
                    CacheList(
                        RotatingKVCache(max_size=self.args.sliding_window),
                        PoolingCache(layer.attn.compress_ratio),
                    )
                )
        return caches
