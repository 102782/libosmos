#!/usr/bin/env python3
"""tools/convert/m5_oracle.py - pure NumPy FP32 ground-truth oracle for Mistral 5 (NemoChonk-Nano-95B).

Runs directly from raw safetensors (or quantized MXFP8 dense weights matching m5_gguf.py's default GGUF) to:
  1. Verify every equation (Wide Residual, GDP Householder-3, DSA FP8 KV + 4-head FP8 Indexer,
     Shortcut Latent MoE MXFP4 + Clamped ReLU^2, 3-step MTP, 30-layer Pixtral Vision).
  2. Sanity-check real greedy generation on a prompt (proving end-to-end math correctness).
  3. Dump compact binary golden fixtures for C/HIP unit and full-trunk parity tests:
       - <out>        : trunk prefill + decode logits, hidden states, layer checkpoints, and 3-step MTP logits/hiddens
       - <vision-out> : 30-layer Pixtral ViT embeddings on a deterministic synthetic 56x84 RGB image
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m5_gguf import (  # noqa: E402
    CLIP_MEAN,
    CLIP_STD,
    SafetensorsDir,
    bf16_to_f32,
    e4m3fn_to_f32,
    f32_to_e4m3fn,
    parse_blocks,
    quantize_mxfp8,
)

E2M1 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def f32_to_bf16_round(x: np.ndarray) -> np.ndarray:
    """Round FP32 array to BF16 and back to FP32 (RTNE)."""
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    u32 = (u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return u32.view(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-x.astype(np.float64)))).astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return (x64 / (1.0 + np.exp(-x64))).astype(np.float32)


def softplus(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return np.where(x64 > 20.0, x64, np.log1p(np.exp(np.minimum(x64, 20.0)))).astype(np.float32)


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    xf = x.astype(np.float32)
    ms = np.mean(xf * xf, axis=-1, keepdims=True)
    return (xf / np.sqrt(ms + np.float32(eps))) * w.astype(np.float32)


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    xf = x.astype(np.float32)
    mean = np.mean(xf, axis=-1, keepdims=True)
    diff = xf - mean
    var = np.mean(diff * diff, axis=-1, keepdims=True)
    return (diff / np.sqrt(var + np.float32(eps))) * w.astype(np.float32) + b.astype(np.float32)


def clamped_relu2(x: np.ndarray, clamp_scale: float) -> np.ndarray:
    # Match moe.py:clamped_relu2: clamp_scale * tanh(x / clamp_scale), relu, square
    c = np.float32(clamp_scale) * np.tanh(x.astype(np.float32) / np.float32(clamp_scale))
    r = np.maximum(c, np.float32(0.0))
    return r * r


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32)
    k = np.float32(math.sqrt(2.0 / math.pi))
    return np.float32(0.5) * xf * (np.float32(1.0) + np.tanh(k * (xf + np.float32(0.044715) * xf * xf * xf)))


def ue8m0_quant_fp8(x: np.ndarray, amax_floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Quantize last dim to E4M3FN with upward power-of-two UE8M0 scale (matches indexer.py & sparse_mqa_fp8_cache.py)."""
    xf = x.astype(np.float32)
    amax = np.maximum(np.max(np.abs(xf), axis=-1), np.float32(amax_floor))
    scale = amax / np.float32(448.0)
    sbits = ((scale.view(np.uint32) + np.uint32(0x007FFFFF)) & np.uint32(0x7F800000))
    scale = sbits.view(np.float32)
    qscale = np.where(scale == 0.0, np.float32(0.0), np.float32(1.0) / scale)
    q = f32_to_e4m3fn(xf * qscale[..., None])
    return q, scale


def dequant_ocp_mxfp4(w_raw: bytes, s_raw: bytes, rows: int, cols: int) -> np.ndarray:
    w = np.frombuffer(w_raw, np.uint8).reshape(rows, cols // 2)
    sc = np.frombuffer(s_raw, np.uint8).reshape(rows, cols // 32)
    sc_f = (sc.astype(np.uint32) << np.uint32(23)).view(np.float32)
    out = np.empty((rows, cols), dtype=np.float32)
    out[:, 0::2] = E2M1[w & 0x0F]
    out[:, 1::2] = E2M1[w >> 4]
    return (out.reshape(rows, cols // 32, 32) * sc_f[:, :, None]).reshape(rows, cols)


class M5Oracle:
    def __init__(self, src_dir: str, mxfp8_dense: bool = True):
        self.src_dir = src_dir
        self.mxfp8_dense = mxfp8_dense
        with open(os.path.join(src_dir, "params.json"), encoding="utf-8") as f:
            self.p = json.load(f)
        self.blocks = parse_blocks(self.p["hybrid_layer_pattern"])
        self.st = SafetensorsDir(src_dir)
        self.D = int(self.p["dim"])
        self.V = int(self.p["vocab_size"])
        self.eps = float(self.p["norm_eps"])
        self.clamp = float(self.p["squared_relu_tanh_clamp_scale"])
        self.S = int(self.p["residual"]["wide_residual"]["num_residuals"])
        self.max_forget = float(self.p["residual"]["wide_residual"]["retention"]["max_forget"])
        self.HQ = int(self.p["n_heads"])
        self.HKV = int(self.p["n_kv_heads"])
        self.HD = int(self.p["head_dim"])
        self.IXH = int(self.p["dsa"]["n_heads"])
        self.IXD = int(self.p["dsa"]["head_dim"])
        self.ix_eps = float(self.p["dsa"]["norm_eps"])
        self.ix_topk = int(self.p["dsa"]["topk"])
        self.GQK_H = int(self.p["gdp"]["n_qk_heads"])
        self.GV_H = int(self.p["gdp"]["n_v_heads"])
        self.GQK_D = int(self.p["gdp"]["qk_head_dim"])
        self.GV_D = int(self.p["gdp"]["v_head_dim"])
        self.PH = int(self.p["gdp"]["num_householder"])
        self.CK = int(self.p["gdp"]["conv_kernel_size"])
        self.E = int(self.p["moe"]["num_experts"])
        self.K = int(self.p["moe"]["num_experts_per_tok"])
        self.EL = int(self.p["moe"]["expert_latent_dim"])
        self.EFF = int(self.p["moe"]["expert_hidden_dim"])
        self.routed_scale = float(self.p["moe"]["routed_scale"])
        self.router_logit_bias = (str(self.p["moe"].get("router_bias_space", "score")) == "logit")
        decay_cfg = self.p["gdp"].get("decay")
        self.gdp_decay_min = (float(decay_cfg["lower_bound"])
                              if isinstance(decay_cfg, dict) and decay_cfg.get("lower_bound") is not None else None)
        self.mtp_shortcut_moe = self.st.has("mtp_layers.0.shortcut_moe_pre_norm.weight")

        # Per-block recurrent / KV caches
        self.gdp_conv: dict[int, np.ndarray] = {}  # [d_conv, CK-1]
        self.gdp_ssm: dict[int, np.ndarray] = {}   # [GV_H, GV_D, GQK_D] FP32
        self.dsa_k: dict[str, list[np.ndarray]] = {}
        self.dsa_v: dict[str, list[np.ndarray]] = {}
        self.dsa_ik_q: dict[str, list[np.ndarray]] = {}  # dequantized FP8 indexer K [T, IXD]
        self._embed_row_cache: dict[int, np.ndarray] = {}

    def close(self) -> None:
        self.st.close()

    def load_bf16(self, name: str) -> np.ndarray:
        _, shape = self.st.shape_dtype(name)
        return bf16_to_f32(self.st.read(name)).reshape(shape)

    def load_f32(self, name: str) -> np.ndarray:
        _, shape = self.st.shape_dtype(name)
        return np.frombuffer(self.st.read(name), dtype="<f4").reshape(shape).copy()

    def load_scaled(self, prefix: str) -> np.ndarray:
        wk = f"{prefix}.weight"
        sk = f"{prefix}.qscale_weight"
        _, shape = self.st.shape_dtype(wk)
        if not self.mxfp8_dense or not self.st.has(sk):
            return bf16_to_f32(self.st.read(wk)).reshape(shape)
        rows, cols = shape
        m8 = quantize_mxfp8(self.st.read(wk), self.st.read(sk), rows, cols)
        arr = np.frombuffer(m8, np.uint8).reshape(rows, cols // 32, 33)
        sc = (arr[:, :, 0].astype(np.uint32) << np.uint32(23)).view(np.float32)
        return (e4m3fn_to_f32(arr[:, :, 1:]) * sc[:, :, None]).reshape(rows, cols)

    def embed(self, token_ids: list[int]) -> np.ndarray:
        sh, _, _, off, _ = self.st.meta["tok_embeddings.weight"]
        fd = self.st.fds[sh]
        row_b = self.D * 2
        out = np.empty((len(token_ids), self.D), dtype=np.float32)
        for i, tid in enumerate(token_ids):
            if tid not in self._embed_row_cache:
                self._embed_row_cache[tid] = bf16_to_f32(os.pread(fd, row_b, off + tid * row_b)).copy()
            out[i] = self._embed_row_cache[tid]
        return out

    def lm_head(self, h: np.ndarray) -> np.ndarray:
        """Compute logits [T, V] streaming output.weight in chunks to keep RAM modest."""
        sh, _, _, off, _ = self.st.meta["output.weight"]
        fd = self.st.fds[sh]
        out = np.empty((h.shape[0], self.V), dtype=np.float32)
        chunk = 16384
        for r0 in range(0, self.V, chunk):
            r1 = min(self.V, r0 + chunk)
            raw = os.pread(fd, (r1 - r0) * self.D * 2, off + r0 * self.D * 2)
            w = bf16_to_f32(raw).reshape(r1 - r0, self.D)
            out[:, r0:r1] = h @ w.T
        return out

    def wide_read_norm(self, R: np.ndarray, read_logit: np.ndarray, gamma: np.ndarray) -> np.ndarray:
        # R: [T, S, D], read_logit: [S]
        a = sigmoid(read_logit)
        mix = np.tensordot(a, R, axes=([0], [1]))  # [T, D]
        return rms_norm(mix, gamma, self.eps)

    def wide_write(self, R: np.ndarray, u: np.ndarray, write_logit: np.ndarray, ret_logit: np.ndarray) -> np.ndarray:
        # w_s = 2 * sigmoid(l_w), rho_s = 1 - max_forget * sigmoid(-l_ret)
        w = np.float32(2.0) * sigmoid(write_logit)
        rho = np.float32(1.0) - np.float32(self.max_forget) * sigmoid(-ret_logit)
        return R * rho[None, :, None] + u[:, None, :] * w[None, :, None]

    def run_gdp(self, bi: int, spfx: str, x: np.ndarray) -> np.ndarray:
        T = x.shape[0]
        gqk = self.GQK_H * self.GQK_D  # 3072
        gv = self.GV_H * self.GV_D     # 1536
        d_conv = gqk + gqk * self.PH + gv * self.PH  # 16896

        wq = self.load_bf16(f"{spfx}.attention.wq.weight")
        wk = self.load_bf16(f"{spfx}.attention.wk.weight")
        wv = self.load_bf16(f"{spfx}.attention.wv.weight")
        qkv = np.concatenate([x @ wq.T, x @ wk.T, x @ wv.T], axis=-1)  # [T, 16896]

        cw = np.concatenate([
            self.load_bf16(f"{spfx}.attention.q_conv1d.weight").reshape(-1, self.CK),
            self.load_bf16(f"{spfx}.attention.k_conv1d.weight").reshape(-1, self.CK),
            self.load_bf16(f"{spfx}.attention.v_conv1d.weight").reshape(-1, self.CK),
        ], axis=0)  # [16896, 4] (tap 0 oldest, tap 3 newest)

        if bi not in self.gdp_conv:
            self.gdp_conv[bi] = np.zeros((d_conv, self.CK - 1), dtype=np.float32)
            self.gdp_ssm[bi] = np.zeros((self.GV_H, self.GV_D, self.GQK_D), dtype=np.float32)

        # Causal depthwise conv1d + SiLU (raw pre-conv state)
        cstate = self.gdp_conv[bi]
        seq = np.concatenate([cstate.T, qkv], axis=0)  # [T + 3, d_conv]
        conv_out = (seq[0:T] * cw[:, 0] + seq[1:T + 1] * cw[:, 1]
                    + seq[2:T + 2] * cw[:, 2] + seq[3:T + 3] * cw[:, 3])
        self.gdp_conv[bi] = seq[T:T + self.CK - 1].T.copy()
        conv_out = silu(conv_out)

        q = conv_out[:, :gqk].reshape(T, self.GQK_H, self.GQK_D)
        k = conv_out[:, gqk:gqk + gqk * self.PH].reshape(T, self.GQK_H, self.PH, self.GQK_D)
        v = conv_out[:, gqk + gqk * self.PH:].reshape(T, self.GV_H, self.PH, self.GV_D)

        # FP32 L2 norm (eps=1e-6) on q and k, query scale 1/sqrt(128)
        q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + np.float32(1e-6))
        q = q * np.float32(1.0 / math.sqrt(self.GQK_D))
        k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + np.float32(1e-6))

        a_raw = x @ self.load_bf16(f"{spfx}.attention.w_decay.weight").T  # [T, 24]
        b_raw = (x @ self.load_bf16(f"{spfx}.attention.w_beta.weight").T).reshape(T, self.GV_H, self.PH)
        a_log = self.load_bf16(f"{spfx}.attention.decay.A_log")
        dt_bias = self.load_bf16(f"{spfx}.attention.decay.dt_bias")
        g = -np.exp(a_log)[None, :] * softplus(a_raw + dt_bias[None, :])
        if self.gdp_decay_min is not None:
            g = np.maximum(g, np.float32(self.gdp_decay_min))
        beta = sigmoid(b_raw)

        S = self.gdp_ssm[bi]  # [24, 64, 128]
        out = np.empty((T, self.GV_H, self.GV_D), dtype=np.float32)
        for t in range(T):
            # Decay ONCE per token before h=0
            S *= np.exp(g[t])[:, None, None]
            for h in range(self.PH):
                kh = k[t, :, h, :]      # [24, 128]
                vh = v[t, :, h, :]      # [24, 64]
                bh = beta[t, :, h]      # [24]
                proj = np.einsum("hvd,hd->hv", S, kh)
                delta = (vh - proj) * bh[:, None]
                S += delta[:, :, None] * kh[:, None, :]
            # Readout ONCE per token after h=2
            out[t] = np.einsum("hvd,hd->hv", S, q[t])

        # Output gate: RMSNorm_64(o * silu(z), 1e-5) * o_norm
        z = (x @ self.load_bf16(f"{spfx}.attention.wo_gate.weight").T).reshape(T, self.GV_H, self.GV_D)
        gated = out * silu(z)
        o_norm_w = self.load_bf16(f"{spfx}.attention.o_norm.weight").reshape(self.GV_H, self.GV_D)
        ms = np.mean(gated * gated, axis=-1, keepdims=True)
        normed = (gated / np.sqrt(ms + np.float32(self.eps))) * o_norm_w[None, :, :]
        return normed.reshape(T, gv) @ self.load_bf16(f"{spfx}.attention.wo.weight").T

    def run_dsa(self, cache_key: str, spfx: str, x: np.ndarray, fp8_kv: bool) -> np.ndarray:
        T = x.shape[0]
        if cache_key not in self.dsa_k:
            self.dsa_k[cache_key] = []
            self.dsa_v[cache_key] = []
            self.dsa_ik_q[cache_key] = []
        pos0 = len(self.dsa_k[cache_key])

        # 1. Indexer
        q_in = layer_norm(
            x,
            self.load_bf16(f"{spfx}.attention.indexer.q_input_norm.weight"),
            self.load_bf16(f"{spfx}.attention.indexer.q_input_norm.bias"),
            self.ix_eps,
        )
        iq = (q_in @ self.load_scaled(f"{spfx}.attention.indexer.wq_b").T).reshape(T, self.IXH, self.IXD)
        ik = x @ self.load_bf16(f"{spfx}.attention.indexer.wk.weight").T
        iw = x @ self.load_bf16(f"{spfx}.attention.indexer.weights_proj.weight").T  # [T, 4]
        ik = layer_norm(
            ik,
            self.load_bf16(f"{spfx}.attention.indexer.k_norm.weight"),
            self.load_bf16(f"{spfx}.attention.indexer.k_norm.bias"),
            self.ix_eps,
        )
        ik = f32_to_bf16_round(ik)
        ik_fp8, ik_s = ue8m0_quant_fp8(ik, 1e-10)
        ik_deq = e4m3fn_to_f32(ik_fp8) * ik_s[:, None]
        for t in range(T):
            self.dsa_ik_q[cache_key].append(ik_deq[t])
        iq_fp8, iq_s = ue8m0_quant_fp8(iq, 1e-10)
        iq_deq = e4m3fn_to_f32(iq_fp8) * iq_s[:, :, None]  # [T, 4, 128]
        w_scale = np.float32(1.0 / math.sqrt(self.IXH * self.IXD))

        # 2. Main MQA Q, K, V
        q = (x @ self.load_scaled(f"{spfx}.attention.wq").T).reshape(T, self.HQ, self.HD)
        k = x @ self.load_scaled(f"{spfx}.attention.wk").T  # [T, 256]
        v = x @ self.load_scaled(f"{spfx}.attention.wv").T  # [T, 256]
        if fp8_kv:
            # 2 groups of 128 per K and V, scale_floor = 0.0
            k_g = k.reshape(T, 2, 128)
            v_g = v.reshape(T, 2, 128)
            kq, ks = ue8m0_quant_fp8(k_g, 0.0)
            vq, vs = ue8m0_quant_fp8(v_g, 0.0)
            k_store = (e4m3fn_to_f32(kq) * ks[:, :, None]).reshape(T, self.HD)
            v_store = (e4m3fn_to_f32(vq) * vs[:, :, None]).reshape(T, self.HD)
        else:
            k_store = f32_to_bf16_round(k)
            v_store = f32_to_bf16_round(v)
        for t in range(T):
            self.dsa_k[cache_key].append(k_store[t])
            self.dsa_v[cache_key].append(v_store[t])

        K_all = np.stack(self.dsa_k[cache_key], axis=0)      # [L, 256]
        V_all = np.stack(self.dsa_v[cache_key], axis=0)      # [L, 256]
        IK_all = np.stack(self.dsa_ik_q[cache_key], axis=0)  # [L, 128]

        attn_scale = np.float32(1.0 / math.sqrt(self.HD))
        out = np.empty((T, self.HQ, self.HD), dtype=np.float32)
        for t in range(T):
            n_ctx = pos0 + t + 1
            if n_ctx <= self.ix_topk:
                idx = np.arange(n_ctx, dtype=np.int32)
            else:
                # Score = sum_h (iw[t, h] / sqrt(512)) * relu(iq_deq[t, h] . IK_all[:n_ctx])
                dots = iq_deq[t] @ IK_all[:n_ctx].T  # [4, n_ctx]
                scores = (iw[t] * w_scale) @ np.maximum(dots, np.float32(0.0))
                idx = np.argpartition(-scores, self.ix_topk - 1)[:self.ix_topk]
                idx.sort()
            ksel = K_all[idx]  # [M, 256]
            vsel = V_all[idx]  # [M, 256]
            logits = (q[t] @ ksel.T) * attn_scale  # [16, M]
            logits -= np.max(logits, axis=-1, keepdims=True)
            probs = np.exp(logits)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            out[t] = probs @ vsel
        return out.reshape(T, self.HQ * self.HD) @ self.load_scaled(f"{spfx}.attention.wo").T

    def run_dense_ffn(self, fpfx: str, x: np.ndarray) -> np.ndarray:
        h = clamped_relu2(x @ self.load_scaled(f"{fpfx}.ffn.ffn.w1").T, self.clamp)
        return h @ self.load_scaled(f"{fpfx}.ffn.ffn.w2").T

    def run_moe(self, spfx: str, x_ffn: np.ndarray, x_sc: np.ndarray) -> np.ndarray:
        T = x_sc.shape[0]
        # 1. Shared expert on x_ffn
        sh_h = clamped_relu2(x_ffn @ self.load_scaled(f"{spfx}.shared_experts.w1").T, self.clamp)
        sh_out = sh_h @ self.load_scaled(f"{spfx}.shared_experts.w2").T

        # 2. Router on x_sc
        logits = x_sc @ self.load_bf16(f"{spfx}.gate.weight").T  # [T, E]
        scores = sigmoid(logits)
        bias = self.load_f32(f"{spfx}.router_biases")
        keys = (logits + bias[None, :]) if self.router_logit_bias else (scores + bias[None, :])
        # Exact top-K (tie-break lowest expert index, matching moe.py)
        topk_ids = np.empty((T, self.K), dtype=np.int32)
        topk_w = np.empty((T, self.K), dtype=np.float32)
        for t in range(T):
            order = np.argsort(-keys[t], kind="stable")[:self.K]
            topk_ids[t] = order
            w = scores[t, order]
            topk_w[t] = (w / np.sum(w)) * np.float32(self.routed_scale)

        # 3. Down-project into 768d latent
        z = x_sc @ self.load_bf16(f"{spfx}.routed_expert_down_proj.weight").T  # [T, 768]

        # 4. Run ONLY the active MXFP4 experts
        active = sorted(set(int(e) for e in topk_ids.ravel()))
        acc = np.zeros((T, self.EL), dtype=np.float32)
        for e in active:
            w1 = dequant_ocp_mxfp4(
                self.st.read(f"{spfx}.experts.{e}.w1.weight"),
                self.st.read(f"{spfx}.experts.{e}.w1.weight_scale"),
                self.EFF, self.EL,
            )
            w2 = dequant_ocp_mxfp4(
                self.st.read(f"{spfx}.experts.{e}.w2.weight"),
                self.st.read(f"{spfx}.experts.{e}.w2.weight_scale"),
                self.EL, self.EFF,
            )
            rows, slots = np.where(topk_ids == e)
            h_e = clamped_relu2(z[rows] @ w1.T, self.clamp)
            y_e = h_e @ w2.T
            for r, s, yv in zip(rows, slots, y_e):
                acc[r] += topk_w[r, s] * yv

        # 5. Post-expert norm + up_proj
        acc = rms_norm(acc, self.load_bf16(f"{spfx}.routed_expert_norm.weight"), self.eps)
        routed_out = acc @ self.load_bf16(f"{spfx}.routed_expert_up_proj.weight").T
        return routed_out + sh_out

    def forward_trunk(self, token_ids: list[int], record_blocks: set[int] | None = None) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        x0 = self.embed(token_ids)
        R = np.repeat(x0[:, None, :], self.S, axis=1)  # [T, 3, 3072]
        ckpts: dict[int, np.ndarray] = {}
        for b in self.blocks:
            bi = b["idx"]
            ms = b["mixer_sub"]
            spfx = f"layers.{ms}"
            # Pre-mixer shortcut read if MoE
            x_sc = None
            if b["ffn"] == "E":
                x_sc = self.wide_read_norm(
                    R,
                    self.load_bf16(f"{spfx}.shortcut_moe_reader.read_logit"),
                    self.load_bf16(f"{spfx}.shortcut_moe_pre_norm.weight"),
                )
            # Mixer read + run + write
            x_mix = self.wide_read_norm(
                R,
                self.load_bf16(f"{spfx}.attention_connection.reader.read_logit"),
                self.load_bf16(f"{spfx}.attention_norm.weight"),
            )
            if b["mixer"] == "M":
                u_mix = self.run_gdp(bi, spfx, x_mix)
            else:
                u_mix = self.run_dsa(f"blk.{bi}", spfx, x_mix, fp8_kv=True)
            R = self.wide_write(
                R, u_mix,
                self.load_bf16(f"{spfx}.attention_connection.writer.write_logit"),
                self.load_bf16(f"{spfx}.attention_connection.writer.discount.retention_logit"),
            )
            # Optional FFN / Shortcut MoE
            if b["ffn"] == "-":
                fpfx = f"layers.{b['ffn_sub']}"
                x_ffn = self.wide_read_norm(
                    R,
                    self.load_bf16(f"{fpfx}.ffn_connection.reader.read_logit"),
                    self.load_bf16(f"{fpfx}.ffn_norm.weight"),
                )
                u_ffn = self.run_dense_ffn(fpfx, x_ffn)
                R = self.wide_write(
                    R, u_ffn,
                    self.load_bf16(f"{fpfx}.ffn_connection.writer.write_logit"),
                    self.load_bf16(f"{fpfx}.ffn_connection.writer.discount.retention_logit"),
                )
            elif b["ffn"] == "E":
                x_ffn = self.wide_read_norm(
                    R,
                    self.load_bf16(f"{spfx}.ffn_connection.reader.read_logit"),
                    self.load_bf16(f"{spfx}.ffn_norm.weight"),
                )
                assert x_sc is not None
                u_ffn = self.run_moe(spfx, x_ffn, x_sc)
                R = self.wide_write(
                    R, u_ffn,
                    self.load_bf16(f"{spfx}.ffn_connection.writer.write_logit"),
                    self.load_bf16(f"{spfx}.ffn_connection.writer.discount.retention_logit"),
                )
            if record_blocks and bi in record_blocks:
                ckpts[bi] = R.copy()
        h = self.wide_read_norm(
            R,
            self.load_bf16("wide_residual_readout.read_logit"),
            self.load_bf16("norm.weight"),
        )
        return h, ckpts

    def forward_mtp_step(self, token_ids: list[int], h_in: np.ndarray) -> np.ndarray:
        """One pass of mtp_layers.0 (no wide residual, BF16 KV + FP8 indexer, shortcut MoE)."""
        e = rms_norm(self.embed(token_ids), self.load_bf16("mtp_norm_e.weight"), self.eps)
        hn = rms_norm(h_in, self.load_bf16("mtp_norm_h.weight"), self.eps)
        # Concat order: [norm_e(e), norm_h(h)] (verified in mtp.py:115)
        cat = np.concatenate([e, hn], axis=-1)
        x = cat @ self.load_scaled("mtp_linear").T
        res = x.copy()
        x_attn = rms_norm(x, self.load_bf16("mtp_layers.0.attention_norm.weight"), self.eps)
        attn_out = self.run_dsa("mtp.0", "mtp_layers.0", x_attn, fp8_kv=False)
        res = res + attn_out
        x_ffn = rms_norm(res, self.load_bf16("mtp_layers.0.ffn_norm.weight"), self.eps)
        x_sc = (rms_norm(x, self.load_bf16("mtp_layers.0.shortcut_moe_pre_norm.weight"), self.eps)
                if self.mtp_shortcut_moe else x_ffn)
        ffn_out = self.run_moe("mtp_layers.0", x_ffn, x_sc)
        res = res + ffn_out
        return rms_norm(res, self.load_bf16("mtp_norm.weight"), self.eps)

    def forward_pixtral(self, rgb_u8: np.ndarray) -> np.ndarray:
        """30-layer Pixtral Vision encoder + PatchMerger + Adapter + img_break interleaving.
        rgb_u8: [H, W, 3] uint8 where H, W are multiples of 28 (14 * 2).
        Returns [h_m * w_m + (h_m - 1), 3072] FP32 embeddings.
        """
        ve = self.p["vision_encoder"]
        VD = int(ve["hidden_size"])
        NH = int(ve["num_attention_heads"])
        HD = VD // NH
        PS = int(ve["patch_size"])
        MG = int(ve["spatial_merge_size"])
        NL = int(ve["num_hidden_layers"])
        theta = float(ve["rope_theta"])
        H, W, _ = rgb_u8.shape
        assert H % (PS * MG) == 0 and W % (PS * MG) == 0
        ph, pw = H // PS, W // PS

        # Normalize to (3, H, W)
        img = (rgb_u8.astype(np.float32) / np.float32(255.0) - np.asarray(CLIP_MEAN, np.float32)) / np.asarray(CLIP_STD, np.float32)
        img = img.transpose(2, 0, 1)  # [3, H, W]
        # Extract patches [ph*pw, 3*PS*PS]
        patches = img.reshape(3, ph, PS, pw, PS).transpose(1, 3, 0, 2, 4).reshape(ph * pw, 3 * PS * PS)
        pw_w = self.load_bf16("vision_encoder.patch_conv.weight").reshape(VD, 3 * PS * PS)
        h = patches @ pw_w.T
        h = rms_norm(h, self.load_bf16("vision_encoder.ln_pre.weight"), self.eps)

        # 2D RoPE (even=H, odd=W, adjacent pairs)
        rows = np.repeat(np.arange(ph, dtype=np.float32), pw)
        cols = np.tile(np.arange(pw, dtype=np.float32), ph)
        freqs = 1.0 / (theta ** (2.0 * np.arange(HD // 2, dtype=np.float32) / HD))
        ang = np.concatenate([rows[:, None] * freqs[0::2][None, :], cols[:, None] * freqs[1::2][None, :]], axis=1)
        cos_t, sin_t = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        scale = np.float32(1.0 / math.sqrt(HD))

        for i in range(NL):
            sp = f"vision_encoder.transformer.layers.{i}"
            xn = rms_norm(h, self.load_bf16(f"{sp}.attention_norm.weight"), self.eps)
            q = (xn @ self.load_bf16(f"{sp}.attention.wq.weight").T).reshape(ph * pw, NH, HD)
            k = (xn @ self.load_bf16(f"{sp}.attention.wk.weight").T).reshape(ph * pw, NH, HD)
            v = (xn @ self.load_bf16(f"{sp}.attention.wv.weight").T).reshape(ph * pw, NH, HD)
            qr = np.empty_like(q)
            kr = np.empty_like(k)
            qr[:, :, 0::2] = q[:, :, 0::2] * cos_t - q[:, :, 1::2] * sin_t
            qr[:, :, 1::2] = q[:, :, 0::2] * sin_t + q[:, :, 1::2] * cos_t
            kr[:, :, 0::2] = k[:, :, 0::2] * cos_t - k[:, :, 1::2] * sin_t
            kr[:, :, 1::2] = k[:, :, 0::2] * sin_t + k[:, :, 1::2] * cos_t
            # Full bidirectional attention [NH, N, N]
            scores = np.einsum("nhd,mhd->hnm", qr, kr) * scale
            scores -= np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            ao = np.einsum("hnm,mhd->nhd", probs, v).reshape(ph * pw, VD)
            h = h + ao @ self.load_bf16(f"{sp}.attention.wo.weight").T

            fn = rms_norm(h, self.load_bf16(f"{sp}.ffn_norm.weight"), self.eps)
            fg = silu(fn @ self.load_bf16(f"{sp}.feed_forward.w1.weight").T)
            fu = fn @ self.load_bf16(f"{sp}.feed_forward.w3.weight").T
            h = h + (fg * fu) @ self.load_bf16(f"{sp}.feed_forward.w2.weight").T

        # pre_mm_projector_norm -> patch_merger (channel-major unfold) -> vision_language_adapter
        h = rms_norm(h, self.load_bf16("pre_mm_projector_norm.weight"), self.eps)
        hm, wm = ph // MG, pw // MG
        # [hm, MG, wm, MG, VD] -> [hm, wm, VD, MG*MG] -> [hm*wm, 4*VD]
        merged = h.reshape(hm, MG, wm, MG, VD).transpose(0, 2, 4, 1, 3).reshape(hm * wm, MG * MG * VD)
        pm = merged @ self.load_bf16("patch_merger.merging_layer.weight").T
        ad = gelu_tanh(pm @ self.load_bf16("vision_language_adapter.w_in.weight").T)
        vis = ad @ self.load_bf16("vision_language_adapter.w_out.weight").T  # [hm*wm, 3072]

        # Interleave img_break (tok_embeddings[12]) after rows 0..hm-2, and img_end (tok_embeddings[13]) after last row
        img_break = self.embed([int(ve["image_break_token_id"])])[0]
        img_end = self.embed([int(ve["image_end_token_id"])])[0]
        rows_out = []
        for r in range(hm):
            rows_out.append(vis[r * wm:(r + 1) * wm])
            rows_out.append((img_break if r + 1 < hm else img_end)[None, :])
        return np.concatenate(rows_out, axis=0)


def load_tekken_decode(src_dir: str) -> dict[int, str]:
    with open(os.path.join(src_dir, "tekken.json"), encoding="utf-8") as f:
        tk = json.load(f)
    n_spec = int(tk["config"]["default_num_special_tokens"])
    d = {int(s["rank"]): s["token_str"] for s in tk["special_tokens"]}
    for v in tk["vocab"]:
        d[int(v["rank"]) + n_spec] = base64.b64decode(v["token_bytes"]).decode("utf-8", errors="replace")
    return d


def find_tok_id(src_dir: str, raw_bytes: bytes) -> int:
    with open(os.path.join(src_dir, "tekken.json"), encoding="utf-8") as f:
        tk = json.load(f)
    n_spec = int(tk["config"]["default_num_special_tokens"])
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    for v in tk["vocab"]:
        if v["token_bytes"] == b64:
            return int(v["rank"]) + n_spec
    raise KeyError(f"token not found: {raw_bytes!r}")


def write_golden(path: str, prompt_ids: list[int], decode_ids: list[int],
                 prefill_h: np.ndarray, prefill_logits: np.ndarray,
                 decode_h: list[np.ndarray], decode_logits: list[np.ndarray],
                 ckpts: dict[int, np.ndarray],
                 mtp_h: list[np.ndarray], mtp_logits: list[np.ndarray],
                 mtp_ids: list[int]) -> None:
    """Compact binary golden fixture (magic 'M5GL', v1) for GPU parity tests."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ckpt_ids = sorted(ckpts.keys())
    with open(path, "wb") as f:
        # Header: magic(4) ver(u32) n_prompt(u32) n_decode(u32) dim(u32) vocab(u32) n_ckpts(u32) n_mtp(u32)
        f.write(b"M5GL")
        f.write(struct.pack("<7I", 1, len(prompt_ids), len(decode_ids),
                            prefill_h.shape[1], prefill_logits.shape[1], len(ckpt_ids), len(mtp_h)))
        f.write(np.asarray(prompt_ids, dtype="<i4").tobytes())
        f.write(np.asarray(decode_ids, dtype="<i4").tobytes())
        f.write(np.asarray(ckpt_ids, dtype="<i4").tobytes())
        f.write(np.asarray(mtp_ids, dtype="<i4").tobytes())
        # Prefill: full hidden [T, D], last-token logits [V]
        f.write(np.ascontiguousarray(prefill_h, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(prefill_logits[-1], dtype="<f4").tobytes())
        # Selected block checkpoints [S, D] of last prompt token
        for bi in ckpt_ids:
            f.write(np.ascontiguousarray(ckpts[bi][-1], dtype="<f4").tobytes())
        # Decode steps: hidden [D] and full logits [V] each
        for h, lg in zip(decode_h, decode_logits):
            f.write(np.ascontiguousarray(h[0], dtype="<f4").tobytes())
            f.write(np.ascontiguousarray(lg[0], dtype="<f4").tobytes())
        # 3-step MTP: hidden [D] and full logits [V] each
        for h, lg in zip(mtp_h, mtp_logits):
            f.write(np.ascontiguousarray(h[0], dtype="<f4").tobytes())
            f.write(np.ascontiguousarray(lg[0], dtype="<f4").tobytes())


def write_vision_golden(path: str, rgb: np.ndarray, embeds: np.ndarray) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    H, W, _ = rgb.shape
    N, D = embeds.shape
    with open(path, "wb") as f:
        f.write(b"M5VG")
        f.write(struct.pack("<5I", 1, H, W, N, D))
        f.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(embeds, dtype="<f4").tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description="Mistral 5 Nano pure-NumPy ground-truth oracle")
    ap.add_argument("--src", required=True, help="Checkpoint directory")
    ap.add_argument("--out", default="", help="Output golden binary for trunk + MTP")
    ap.add_argument("--vision-out", default="", help="Output golden binary for 30L Pixtral ViT")
    ap.add_argument("--bf16-dense", action="store_true", help="Use raw BF16 instead of MXFP8 for qscale layers")
    ap.add_argument("--vision-only", action="store_true", help="Only run Pixtral 30L vision encoder")
    ap.add_argument("--decode-steps", type=int, default=4, help="Number of greedy decode steps after prefill")
    args = ap.parse_args()

    t0 = time.time()
    oracle = M5Oracle(args.src, mxfp8_dense=not args.bf16_dense)
    try:
        if not args.vision_only:
            id2str = load_tekken_decode(args.src)
            # Build prompt: <s> + "The" + " capital" + " of" + " France" + " is"
            pieces = [b"The", b" capital", b" of", b" France", b" is"]
            prompt_ids = [1] + [find_tok_id(args.src, b) for b in pieces]
            print(f"Prompt ids ({len(prompt_ids)}): {prompt_ids} -> {''.join(id2str[i] for i in prompt_ids)!r}", flush=True)
            t1 = time.time()
            record = {0, len(oracle.blocks) - 1}
            for want in (("M", "."), ("*", "E"), ("M", "E")):
                for b in oracle.blocks:
                    if (b["mixer"], b["ffn"]) == want:
                        record.add(b["idx"])
                        break
            prefill_h, ckpts = oracle.forward_trunk(prompt_ids, record_blocks=record)
            prefill_logits = oracle.lm_head(prefill_h[-1:])
            next_id = int(np.argmax(prefill_logits[0]))
            top5 = np.argsort(-prefill_logits[0])[:5]
            print(f"Prefill ({time.time() - t1:.1f}s): top5 = "
                  + ", ".join(f"{id2str[int(i)]!r}({int(i)}:{prefill_logits[0, i]:.2f})" for i in top5), flush=True)

            # Seed MTP with prompt tokens 1..T-1 + prefill_h[:-1], then predict depth=3 starting from (next_id, prefill_h[-1])
            t_mtp = time.time()
            if len(prompt_ids) > 1:
                _ = oracle.forward_mtp_step(prompt_ids[1:], prefill_h[:-1])
            mtp_h_list, mtp_lg_list, mtp_ids = [], [], []
            cur_tok = next_id
            cur_h = prefill_h[-1:]
            for d in range(int(oracle.p["mtp"]["depth"])):
                mh = oracle.forward_mtp_step([cur_tok], cur_h)
                mlg = oracle.lm_head(mh)
                mtok = int(np.argmax(mlg[0]))
                mtp_h_list.append(mh)
                mtp_lg_list.append(mlg)
                mtp_ids.append(mtok)
                print(f"  MTP d={d}: pred {id2str[mtok]!r} ({mtok}, logit={mlg[0, mtok]:.2f})", flush=True)
                cur_tok = mtok
                cur_h = mh
            print(f"MTP 3-step done ({time.time() - t_mtp:.1f}s)", flush=True)

            # Trunk greedy decode
            decode_ids = [next_id]
            decode_h, decode_logits = [], []
            cur = next_id
            for step in range(args.decode_steps):
                ts = time.time()
                dh, _ = oracle.forward_trunk([cur])
                dlg = oracle.lm_head(dh)
                decode_h.append(dh)
                decode_logits.append(dlg)
                cur = int(np.argmax(dlg[0]))
                decode_ids.append(cur)
                print(f"Decode step {step} ({time.time() - ts:.1f}s): {id2str[cur]!r} ({cur}, logit={dlg[0, cur]:.2f})",
                      flush=True)
            gen = "".join(id2str[i] for i in decode_ids)
            print(f"Generated: {gen!r}", flush=True)

            if args.out:
                write_golden(args.out, prompt_ids, decode_ids[:-1], prefill_h, prefill_logits,
                             decode_h, decode_logits, ckpts, mtp_h_list, mtp_lg_list, mtp_ids)
                print(f"Wrote trunk+MTP golden: {args.out} ({os.path.getsize(args.out) / (1 << 20):.2f} MiB)", flush=True)

        if args.vision_out:
            tv = time.time()
            # Deterministic 56x84 synthetic gradient+checkerboard RGB image (2x3 merged grid -> 7 tokens)
            H, W = 56, 84
            yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
            rgb = np.stack([
                ((xx * 3 + yy) % 256).astype(np.uint8),
                ((yy * 4 + (xx // 7) * 19) % 256).astype(np.uint8),
                (((xx ^ yy) * 5) % 256).astype(np.uint8),
            ], axis=-1)
            vis_emb = oracle.forward_pixtral(rgb)
            write_vision_golden(args.vision_out, rgb, vis_emb)
            print(f"Pixtral 30L ({time.time() - tv:.1f}s): shape={vis_emb.shape}, "
                  f"norm={float(np.linalg.norm(vis_emb)):.3f} -> {args.vision_out}", flush=True)
        print(f"Total oracle time: {time.time() - t0:.1f}s", flush=True)
    finally:
        oracle.close()


if __name__ == "__main__":
    main()
