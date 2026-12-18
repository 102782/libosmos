#!/usr/bin/env python3
"""tools/convert/m5_gguf.py - standalone Mistral 5 (NemoChonk-Nano-95B) safetensors -> sharded GGUF v3 + mmproj + Q8_0 overlay converter.

    python3 tools/convert/m5_gguf.py --src ~/Models/nemochonk-nano-95b --out ~/Models/nemochonk-nano-95b-gguf/m5-nano \\
        [--mmproj-out ~/Models/nemochonk-nano-95b-gguf/mmproj-m5-nano-bf16.gguf] \\
        [--overlay-q8 ~/Models/nemochonk-nano-95b-gguf/m5-nano-dense-q8.gguf] [--bf16-dense] [--split-gb 16] [--check]

    python3 tools/convert/m5_gguf.py --from-gguf ~/Models/nemochonk-nano-95b-gguf/m5-nano-00001-of-00004.gguf \\
        --overlay-q8 ~/Models/nemochonk-nano-95b-gguf/m5-nano-dense-q8.gguf

Conversions (verified against params.json, tekken.json, and MistralLarge5 reference):
  - Routed experts (28 trunk + 1 MTP, 512 x {w1, w2}): lossless OCP MXFP4 (adjacent nibbles, UE8M0) -> GGML MXFP4 (39).
  - 104 qscale_weight linear layers (DSA attn, dense FFN, shared experts, MTP linear/attn/shared):
      default: quantized via checkpoint's exact UE8M0 qscale_weight -> GGML MXFP8 (43) (matches vLLM default).
      --bf16-dense: stored verbatim as BF16 (30) (qscale_weight dropped).
  - GDP layers (32), latent down/up, router gates, embeddings, LM head, norms: BF16 (30) / F32 (0).
    GDP q/k/v stacked into blk.N.gdp_qkv.weight ([3072, 16896]) and q/k/v conv1d into blk.N.gdp_qkv_conv.weight ([4, 16896]).
  - Wide-residual logits & GDP A_log/dt_bias: stored as F32 (converted once from BF16, matching reference FP32 parameters).
  - Tokenizer: Tekken v15 (262,144 tokens = 1,000 specials + 261,144 GPT-2 byte-encoded rank-BPE tokens, pre="tekken-num3").
  - Optional --mmproj-out: standalone Pixtral 30-layer vision GGUF (BF16 matrices, F32 norms/patch_embd, patch_merger
    columns permuted (D,4)->(4,D) for group=4 tiling, attn_q/k permuted to NeoX half-split 2D RoPE, plus
    v.token_embd.img_break = tok_embeddings[12]).
  - Optional --overlay-q8: standalone ~3.10 GB Q8_0 overlay quantizing the 2D BF16 GDP projections, MoE latent
    down/up projections, and output.weight (keeps embeddings, routers, DSA indexers, convs, and 1D norms/biases
    lossless in the base GGUF; slashes decode traffic 8.11 -> 5.38 GB/tok and saves 2.73 GB VRAM).
"""
from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import struct
import sys
import time

import numpy as np

from qtypes import SIZES

F32, Q8_0, BF16, MXFP4, MXFP8 = 0, 8, 30, 39, 43
BLOCK = 32
ALIGN = 4096

_Q8_OVERLAY_SUFFIXES = (
    ".gdp_qkv.weight",
    ".gdp_o_gate.weight",
    ".gdp_decay.weight",
    ".gdp_beta.weight",
    ".gdp_out.weight",
    ".ffn_lat_down.weight",
    ".ffn_lat_up.weight",
)


def is_q8_overlay_tensor(name: str) -> bool:
    """Heavy 2D BF16 projections quantized in --overlay-q8 (keeps embeddings, routers, indexers, convs, 1D norms lossless)."""
    return name == "output.weight" or name.endswith(_Q8_OVERLAY_SUFFIXES)

GGUF_T_UINT8 = 0
GGUF_T_UINT16 = 2
GGUF_T_UINT32 = 4
GGUF_T_INT32 = 5
GGUF_T_FLOAT32 = 6
GGUF_T_BOOL = 7
GGUF_T_STRING = 8
GGUF_T_ARRAY = 9

TOK_NORMAL = 1
TOK_UNKNOWN = 2
TOK_CONTROL = 3
TOK_USER = 4

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_u16(k: str, v: int) -> bytes:
    return _gguf_str(k) + struct.pack("<IH", GGUF_T_UINT16, v)


def kv_u32(k: str, v: int) -> bytes:
    return _gguf_str(k) + struct.pack("<II", GGUF_T_UINT32, v)


def kv_i32(k: str, v: int) -> bytes:
    return _gguf_str(k) + struct.pack("<Ii", GGUF_T_INT32, v)


def kv_f32(k: str, v: float) -> bytes:
    return _gguf_str(k) + struct.pack("<If", GGUF_T_FLOAT32, v)


def kv_bool(k: str, v: bool) -> bytes:
    return _gguf_str(k) + struct.pack("<IB", GGUF_T_BOOL, 1 if v else 0)


def kv_str(k: str, v: str) -> bytes:
    return _gguf_str(k) + struct.pack("<I", GGUF_T_STRING) + _gguf_str(v)


def kv_arr_str(k: str, vals: list[str]) -> bytes:
    head = _gguf_str(k) + struct.pack("<IIQ", GGUF_T_ARRAY, GGUF_T_STRING, len(vals))
    return head + b"".join(_gguf_str(v) for v in vals)


def kv_arr_i32(k: str, vals: list[int]) -> bytes:
    return (_gguf_str(k) + struct.pack("<IIQ", GGUF_T_ARRAY, GGUF_T_INT32, len(vals))
            + np.asarray(vals, dtype="<i4").tobytes())


def kv_arr_f32(k: str, vals: tuple[float, ...] | list[float]) -> bytes:
    return (_gguf_str(k) + struct.pack("<IIQ", GGUF_T_ARRAY, GGUF_T_FLOAT32, len(vals))
            + np.asarray(vals, dtype="<f4").tobytes())


def gguf_header(kvs: list[bytes], specs: list[tuple[str, tuple[int, ...], int, int]]) -> bytes:
    """Build aligned GGUF v3 header for specs = [(name, gguf_dims, qtype, nbytes)]."""
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(specs), len(kvs)))
    for kv in kvs:
        out += kv
    off = 0
    for name, dims, qtype, nbytes in specs:
        out += _gguf_str(name) + struct.pack("<I", len(dims))
        out += struct.pack(f"<{len(dims)}Q", *dims)
        out += struct.pack("<IQ", qtype, off)
        off += (nbytes + ALIGN - 1) // ALIGN * ALIGN
    pad = (-len(out)) % ALIGN
    if pad:
        out += b"\x00" * pad
    return bytes(out)


def bf16_to_f32(raw: bytes) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype("<u4") << 16
    return u32.view("<f4")


def f32_to_e4m3fn(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 F32 -> FP8 E4M3FN (round-to-nearest-even, clamp to +-448.0, zero NaN/Inf)."""
    v = np.clip(x.astype(np.float32, copy=False), -448.0, 448.0)
    bits = v.view(np.uint32)
    sign = ((bits >> 24) & np.uint32(0x80)).astype(np.uint8)
    abits = bits & np.uint32(0x7FFFFFFF)
    out = np.zeros(v.shape, dtype=np.uint8)

    # Normal E4M3FN range: >= 2^-6 (0x3C800000); biased exp in 1..15 (e_f32 - 120)
    # Threshold for rounding subnormal 0x07 -> normal 0x08 is 2^-6 - 2^-10 = 0x3C700000
    norm = abits >= np.uint32(0x3C700000)
    if np.any(norm):
        nb = abits[norm]
        # Shift 23-bit mantissa down to 3-bit mantissa (shift 20) with RTNE
        lsb = (nb >> np.uint32(20)) & np.uint32(1)
        rounded = nb + np.uint32(0x7FFFF) + lsb
        e_unb = (rounded >> np.uint32(23)).astype(np.int32) - 120
        m3 = ((rounded >> np.uint32(20)) & np.uint32(7)).astype(np.uint8)
        code = ((e_unb.astype(np.uint8)) << np.uint8(3)) | m3
        # Clamp max finite E4M3FN = 0x7E (448.0; 0x7F is NaN!)
        code = np.minimum(code, np.uint8(0x7E))
        out[norm] = code

    sub = (~norm) & (abits > np.uint32(0))
    if np.any(sub):
        # Subnormal value = m * 2^-9 for m in 0..7; scale by 2^9 and round-to-nearest-even
        sv = abits[sub].view(np.float32) * np.float32(512.0)
        q = np.rint(sv).astype(np.uint8)  # NumPy rint uses IEEE round-to-nearest-even
        out[sub] = np.minimum(q, np.uint8(7))

    return sign | out


def e4m3fn_to_f32(codes: np.ndarray) -> np.ndarray:
    """Decode FP8 E4M3FN uint8 array to F32."""
    c = codes.astype(np.uint32)
    sign = np.where((c & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    exp = ((c >> 3) & 0x0F).astype(np.int32)
    mant = (c & 0x07).astype(np.float32)
    val = np.where(exp == 0, mant * np.float32(2.0 ** -9),
                   (np.float32(1.0) + mant * np.float32(0.125)) * np.exp2((exp - 7).astype(np.float32)))
    return sign * val


def repack_mxfp4(weight_raw: bytes, scale_raw: bytes, rows: int, cols: int) -> bytes:
    """Lossless OCP MXFP4 ([rows, cols/2] adjacent nibbles + [rows, cols/32] UE8M0) -> GGML MXFP4 (39)."""
    w = np.frombuffer(weight_raw, np.uint8).reshape(rows, cols // 2)
    e = np.frombuffer(scale_raw, np.uint8).reshape(rows, cols // BLOCK)
    codes = np.empty((rows, cols), np.uint8)
    codes[:, 0::2] = w & 0x0F
    codes[:, 1::2] = w >> 4
    codes = codes.reshape(rows, cols // BLOCK, BLOCK)
    qs = codes[:, :, :16] | (codes[:, :, 16:] << 4)
    return np.concatenate([e[:, :, None], qs], axis=2).tobytes()


def quantize_mxfp8(weight_bf16_raw: bytes, qscale_f32_raw: bytes, rows: int, cols: int) -> bytes:
    """Quantize unscaled BF16 [rows, cols] + exact power-of-2 F32 qscale [rows, cols/32] -> GGML MXFP8 (43)."""
    w = bf16_to_f32(weight_bf16_raw).reshape(rows, cols // BLOCK, BLOCK)
    s = np.frombuffer(qscale_f32_raw, dtype="<f4").reshape(rows, cols // BLOCK)
    sbits = s.view(np.uint32)
    bad = (sbits & np.uint32(0x807FFFFF)) != 0
    if np.any(bad) and np.any(s[bad] != 0.0):
        raise ValueError("qscale_weight contains non-power-of-two or negative scale")
    e8m0 = ((sbits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.uint8)
    inv_s = np.divide(np.float32(1.0), s, out=np.zeros_like(s), where=s > 0.0)
    q = f32_to_e4m3fn(w * inv_s[:, :, None])
    return np.concatenate([e8m0[:, :, None], q], axis=2).tobytes()


def quantize_q8_0(bf16_raw: bytes, rows: int, cols: int) -> bytes:
    """Quantize BF16 [rows, cols] -> GGML Q8_0 (8): 2-byte f16 scale d + 32 int8 qs per 32-value block (34 bytes)."""
    if cols % BLOCK != 0:
        raise ValueError(f"Q8_0 cols={cols} not divisible by {BLOCK}")
    nb = cols // BLOCK
    row_bytes = nb * 34
    out = bytearray(rows * row_bytes)
    u16 = np.frombuffer(bf16_raw, dtype="<u2").reshape(rows, cols)
    chunk = 8192
    for r0 in range(0, rows, chunk):
        r1 = min(r0 + chunk, rows)
        w = (u16[r0:r1].astype("<u4") << 16).view("<f4").reshape(r1 - r0, nb, BLOCK)
        amax = np.max(np.abs(w), axis=-1)
        d16 = np.minimum(amax / np.float32(127.0), np.float32(65504.0)).astype("<f2")
        d32 = d16.astype(np.float32)
        inv = np.divide(np.float32(1.0), d32, out=np.zeros_like(d32), where=d32 > 0.0)
        q = np.clip(np.rint(w * inv[:, :, None]), -127.0, 127.0).astype(np.int8)
        blk = np.empty((r1 - r0, nb, 34), dtype=np.uint8)
        blk[:, :, :2] = d16.view(np.uint8).reshape(r1 - r0, nb, 2)
        blk[:, :, 2:] = q.view(np.uint8)
        out[r0 * row_bytes:r1 * row_bytes] = blk.tobytes()
    return bytes(out)


def dequantize_q8_0(q8_raw: bytes, rows: int, cols: int) -> np.ndarray:
    """Decode GGML Q8_0 [rows, cols] bytes back to F32."""
    nb = cols // BLOCK
    arr = np.frombuffer(q8_raw, dtype=np.uint8).reshape(rows, nb, 34)
    d = np.ascontiguousarray(arr[:, :, :2]).view("<f2").reshape(rows, nb).astype(np.float32)
    q = arr[:, :, 2:].view(np.int8).astype(np.float32)
    return (d[:, :, None] * q).reshape(rows, cols)


def parse_blocks(pattern: str) -> list[dict]:
    """Parse Mistral hybrid_layer_pattern into ordered blocks with exact safetensors sublayer indices."""
    blocks = []
    i, n = 0, len(pattern)
    while i < n:
        c = pattern[i]
        if c not in ("M", "*"):
            raise ValueError(f"pattern[{i}]={c!r}: expected mixer M or *")
        blk = {"idx": len(blocks), "mixer": c, "mixer_sub": i, "ffn": ".", "ffn_sub": -1}
        i += 1
        if i < n and pattern[i] in ("-", "E"):
            blk["ffn"] = pattern[i]
            # Critical safetensors quirk: shortcut MoE ('E') tensors live under mixer_sub, dense ('-') under ffn_sub.
            blk["ffn_sub"] = i if pattern[i] == "-" else blk["mixer_sub"]
            i += 1
        blocks.append(blk)
    return blocks


def gpt2_bytes_to_unicode() -> list[str]:
    bs = [b for b in range(256) if (33 <= b <= 126) or (161 <= b <= 172) or (174 <= b <= 255)]
    out = [""] * 256
    extra = 0
    for b in range(256):
        if b in bs:
            out[b] = chr(b)
        else:
            out[b] = chr(256 + extra)
            extra += 1
    return out


def build_tekken_kvs(tekken_path: str) -> list[bytes]:
    """Build tokenizer.ggml.* KVs for Tekken v15 (direct rank-BPE, no merges array needed)."""
    with open(tekken_path, encoding="utf-8") as f:
        tk = json.load(f)
    cfg = tk["config"]
    n_spec = int(cfg["default_num_special_tokens"])
    n_total = int(cfg["default_vocab_size"])
    specials = tk["special_tokens"]
    vocab = tk["vocab"]
    if len(specials) != n_spec or len(specials) + len(vocab) != n_total:
        raise ValueError(f"tekken.json counts mismatch: {len(specials)} + {len(vocab)} != {n_total}")
    b2u = gpt2_bytes_to_unicode()
    tokens = [""] * n_total
    ttypes = [0] * n_total
    for s in specials:
        r = int(s["rank"])
        tokens[r] = s["token_str"]
        # All special tokens 1..999 (including [THINK]=34, [/THINK]=35) are TOK_CONTROL so
        # parse_special=false never emits specials from user text (matching Tekken & Qwen4).
        ttypes[r] = TOK_UNKNOWN if r == 0 else TOK_CONTROL
    for v in vocab:
        r = int(v["rank"])
        tid = r + n_spec
        raw = base64.b64decode(v["token_bytes"])
        tokens[tid] = "".join(b2u[b] for b in raw)
        ttypes[tid] = TOK_NORMAL
    return [
        kv_str("tokenizer.ggml.model", "gpt2"),
        kv_str("tokenizer.ggml.pre", "tekken-num3"),
        kv_arr_str("tokenizer.ggml.tokens", tokens),
        kv_arr_i32("tokenizer.ggml.token_type", ttypes),
        kv_u32("tokenizer.ggml.bos_token_id", 1),
        kv_u32("tokenizer.ggml.eos_token_id", 2),
        kv_u32("tokenizer.ggml.unknown_token_id", 0),
        kv_u32("tokenizer.ggml.padding_token_id", 11),
    ]


class SafetensorsDir:
    """Lazy reader over a sharded safetensors directory using direct file offsets."""

    def __init__(self, src_dir: str):
        self.src_dir = src_dir
        idx_path = os.path.join(src_dir, "consolidated.safetensors.index.json")
        with open(idx_path, encoding="utf-8") as f:
            wmap = json.load(f)["weight_map"]
        self.shards = sorted(set(wmap.values()))
        self.meta: dict[str, tuple[str, str, list[int], int, int]] = {}
        self.fds: dict[str, int] = {}
        for sh in self.shards:
            p = os.path.join(src_dir, sh)
            fd = os.open(p, os.O_RDONLY)
            self.fds[sh] = fd
            hlen = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            hdr = json.loads(os.pread(fd, hlen, 8))
            base = 8 + hlen
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                a, b = v["data_offsets"]
                self.meta[k] = (sh, v["dtype"], v["shape"], base + a, b - a)

    def close(self) -> None:
        for fd in self.fds.values():
            os.close(fd)
        self.fds.clear()

    def shape_dtype(self, name: str) -> tuple[str, list[int]]:
        _, dt, sh, _, _ = self.meta[name]
        return dt, sh

    def read(self, name: str) -> bytes:
        sh, _, _, off, n = self.meta[name]
        data = os.pread(self.fds[sh], n, off)
        if len(data) != n:
            raise IOError(f"{sh}: short read for {name}: {len(data)} != {n}")
        return data


def permute_pixtral_qk_neox(bf16_raw: bytes, n_heads: int, head_dim: int, cols: int) -> bytes:
    """Permute Mistral adjacent complex pairs (H: 0..63, W: 64..127) -> NeoX half-split (re=[H,W], im=[H,W])."""
    w = np.frombuffer(bf16_raw, dtype="<u2").reshape(n_heads, head_dim, cols)
    half = head_dim // 2  # 64
    qtr = half // 2       # 32
    idx = np.empty(head_dim, dtype=np.int32)
    idx[0:qtr] = np.arange(0, half, 2)            # re_H
    idx[qtr:half] = np.arange(half, head_dim, 2)  # re_W
    idx[half:half + qtr] = np.arange(1, half, 2)  # im_H
    idx[half + qtr:head_dim] = np.arange(half + 1, head_dim, 2)  # im_W
    return np.ascontiguousarray(w[:, idx, :]).tobytes()


def permute_patch_merger(bf16_raw: bytes, out_dim: int, in_dim: int) -> bytes:
    """Permute patch_merger [out_dim, in_dim*4] from channel-major (in_dim, 4) -> patch-major (4, in_dim)."""
    w = np.frombuffer(bf16_raw, dtype="<u2").reshape(out_dim, in_dim, 4)
    return np.ascontiguousarray(np.transpose(w, (0, 2, 1))).tobytes()


def qtype_nbytes(qtype: int, dims: tuple[int, ...]) -> int:
    ne0 = dims[0]
    rows = 1
    for d in dims[1:]:
        rows *= d
    bv, bb = SIZES[qtype]
    if ne0 % bv != 0:
        raise ValueError(f"ne0={ne0} not divisible by block values {bv} for qtype {qtype}")
    return rows * (ne0 // bv) * bb


def write_gguf_file(path: str, kvs: list[bytes],
                    entries: list[tuple[str, tuple[int, ...], int, object]]) -> None:
    """Write a single GGUF shard atomically via .part; entry[3] is a callable returning exact bytes."""
    specs = []
    for name, dims, qtype, _ in entries:
        nb = qtype_nbytes(qtype, dims)
        specs.append((name, dims, qtype, nb))
    hdr = gguf_header(kvs, specs)
    part = path + ".part"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(part, "wb") as f:
        f.write(hdr)
        for (name, dims, qtype, nb), (_, _, _, producer) in zip(specs, entries):
            data = producer()
            if len(data) != nb:
                raise ValueError(f"{name}: produced {len(data)} bytes, expected {nb}")
            f.write(data)
            pad = (-nb) % ALIGN
            if pad:
                f.write(b"\x00" * pad)
    os.replace(part, path)


def build_model_kvs(p: dict, blocks: list[dict], tekken_path: str) -> list[bytes]:
    d = p["dim"]
    gdp = p["gdp"]
    dsa = p["dsa"]
    moe = p["moe"]
    wr = p["residual"]["wide_residual"]
    mtp = p["mtp"]
    mixer_str = "".join(b["mixer"] for b in blocks)
    ffn_str = "".join(b["ffn"] for b in blocks)
    kvs = [
        kv_u32("general.alignment", ALIGN),
        kv_str("general.architecture", "mistral5"),
        kv_str("general.name", "Mistral-5-Nano-NemoChonk-95B"),
        kv_u32("mistral5.block_count", len(blocks)),
        kv_u32("mistral5.embedding_length", d),
        kv_u32("mistral5.context_length", int(p["max_position_embeddings"])),
        kv_u32("mistral5.vocab_size", int(p["vocab_size"])),
        kv_str("mistral5.block_mixer", mixer_str),
        kv_str("mistral5.block_ffn", ffn_str),
        kv_u32("mistral5.attention.head_count", int(p["n_heads"])),
        kv_u32("mistral5.attention.head_count_kv", int(p["n_kv_heads"])),
        kv_u32("mistral5.attention.key_length", int(p["head_dim"])),
        kv_u32("mistral5.attention.value_length", int(p["head_dim"])),
        kv_f32("mistral5.attention.layer_norm_rms_epsilon", float(p["norm_eps"])),
        kv_u32("mistral5.dsa.topk", int(dsa["topk"])),
        kv_u32("mistral5.dsa.head_count", int(dsa["n_heads"])),
        kv_u32("mistral5.dsa.head_dim", int(dsa["head_dim"])),
        kv_f32("mistral5.dsa.norm_eps", float(dsa["norm_eps"])),
        kv_bool("mistral5.dsa.fp8_kv_cache", bool(dsa["fp8_kv_cache"])),
        kv_u32("mistral5.gdp.qk_head_count", int(gdp["n_qk_heads"])),
        kv_u32("mistral5.gdp.v_head_count", int(gdp["n_v_heads"])),
        kv_u32("mistral5.gdp.qk_head_dim", int(gdp["qk_head_dim"])),
        kv_u32("mistral5.gdp.v_head_dim", int(gdp["v_head_dim"])),
        kv_u32("mistral5.gdp.conv_kernel", int(gdp["conv_kernel_size"])),
        kv_u32("mistral5.gdp.num_householder", int(gdp["num_householder"])),
        kv_u32("mistral5.feed_forward_length", int(p["hidden_dim"])),
        kv_f32("mistral5.ffn.clamp_scale", float(p["squared_relu_tanh_clamp_scale"])),
        kv_u32("mistral5.expert_count", int(moe["num_experts"])),
        kv_u32("mistral5.expert_used_count", int(moe["num_experts_per_tok"])),
        kv_u32("mistral5.expert_feed_forward_length", int(moe["expert_hidden_dim"])),
        kv_u32("mistral5.expert_shared_count", int(moe["num_shared_experts"])),
        kv_u32("mistral5.expert_latent_dim", int(moe["expert_latent_dim"])),
        kv_f32("mistral5.expert_weights_scale", float(moe["routed_scale"])),
        kv_u32("mistral5.wide_residual.streams", int(wr["num_residuals"])),
        kv_f32("mistral5.wide_residual.max_forget", float(wr["retention"]["max_forget"])),
        kv_u32("mistral5.mtp.layer_count", int(mtp["n_layers"])),
        kv_u32("mistral5.mtp.depth", int(mtp["depth"])),
        kv_bool("mistral5.mtp.dsa.fp8_kv_cache", bool(mtp["dsa"]["fp8_kv_cache"])),
    ]
    kvs.extend(build_tekken_kvs(tekken_path))
    return kvs


def make_entries(src: SafetensorsDir, p: dict, blocks: list[dict], bf16_dense: bool,
                 claimed: set[str]) -> tuple[list, list[list]]:
    """Build (global_and_mtp_entries, per_block_entries) and record every consumed safetensors key."""
    D = int(p["dim"])
    V = int(p["vocab_size"])
    FF = int(p["hidden_dim"])
    E = int(p["moe"]["num_experts"])
    EL = int(p["moe"]["expert_latent_dim"])
    EFF = int(p["moe"]["expert_hidden_dim"])
    HQ = int(p["n_heads"])
    HKV = int(p["n_kv_heads"])
    HD = int(p["head_dim"])
    IXH = int(p["dsa"]["n_heads"])
    IXD = int(p["dsa"]["head_dim"])
    GQK = int(p["gdp"]["n_qk_heads"]) * int(p["gdp"]["qk_head_dim"])  # 3072
    GV = int(p["gdp"]["n_v_heads"]) * int(p["gdp"]["v_head_dim"])     # 1536
    PH = int(p["gdp"]["num_householder"])                              # 3
    CK = int(p["gdp"]["conv_kernel_size"])                             # 4
    S = int(p["residual"]["wide_residual"]["num_residuals"])           # 3
    dense_qt = BF16 if bf16_dense else MXFP8

    def claim(k: str) -> str:
        if k not in src.meta:
            raise KeyError(f"missing expected safetensors key: {k}")
        claimed.add(k)
        return k

    def bf16_raw(k: str):
        claim(k)
        return lambda k=k: src.read(k)

    def f32_from_bf16(k: str):
        claim(k)
        return lambda k=k: bf16_to_f32(src.read(k)).tobytes()

    def f32_raw(k: str):
        claim(k)
        return lambda k=k: src.read(k)

    def scaled_mat(prefix: str, rows: int, cols: int):
        wk = claim(f"{prefix}.weight")
        sk = claim(f"{prefix}.qscale_weight")
        if bf16_dense:
            return BF16, (lambda wk=wk: src.read(wk))
        return MXFP8, (lambda wk=wk, sk=sk, r=rows, c=cols: quantize_mxfp8(src.read(wk), src.read(sk), r, c))

    def stacked_bf16(keys: list[str]):
        for k in keys:
            claim(k)
        return lambda keys=keys: b"".join(src.read(k) for k in keys)

    def expert_stack(prefix: str, which: str, rows: int, cols: int):
        ws = [claim(f"{prefix}.experts.{e}.{which}.weight") for e in range(E)]
        ss = [claim(f"{prefix}.experts.{e}.{which}.weight_scale") for e in range(E)]

        def build():
            parts = [repack_mxfp4(src.read(wk), src.read(sk), rows, cols) for wk, sk in zip(ws, ss)]
            return b"".join(parts)

        return build

    def add_dsa(out: list, spfx: str, gpfx: str):
        for gn, sn, rows, cols in (("attn_q", "wq", HQ * HD, D), ("attn_k", "wk", HKV * HD, D),
                                   ("attn_v", "wv", HKV * HD, D), ("attn_output", "wo", D, HQ * HD)):
            qt, fn = scaled_mat(f"{spfx}.attention.{sn}", rows, cols)
            out.append((f"{gpfx}.{gn}.weight", (cols, rows), qt, fn))
        out.append((f"{gpfx}.idx_q_norm.weight", (D,), BF16, bf16_raw(f"{spfx}.attention.indexer.q_input_norm.weight")))
        out.append((f"{gpfx}.idx_q_norm.bias", (D,), BF16, bf16_raw(f"{spfx}.attention.indexer.q_input_norm.bias")))
        qt, fn = scaled_mat(f"{spfx}.attention.indexer.wq_b", IXH * IXD, D)
        out.append((f"{gpfx}.idx_q.weight", (D, IXH * IXD), qt, fn))
        out.append((f"{gpfx}.idx_k.weight", (D, IXD), BF16, bf16_raw(f"{spfx}.attention.indexer.wk.weight")))
        out.append((f"{gpfx}.idx_k_norm.weight", (IXD,), BF16, bf16_raw(f"{spfx}.attention.indexer.k_norm.weight")))
        out.append((f"{gpfx}.idx_k_norm.bias", (IXD,), BF16, bf16_raw(f"{spfx}.attention.indexer.k_norm.bias")))
        out.append((f"{gpfx}.idx_w.weight", (D, IXH), BF16, bf16_raw(f"{spfx}.attention.indexer.weights_proj.weight")))

    def add_moe(out: list, spfx: str, gpfx: str, has_wide: bool):
        out.append((f"{gpfx}.ffn_norm.weight", (D,), BF16, bf16_raw(f"{spfx}.ffn_norm.weight")))
        if has_wide:
            out.append((f"{gpfx}.ffn_res_read", (S,), F32, f32_from_bf16(f"{spfx}.ffn_connection.reader.read_logit")))
            out.append((f"{gpfx}.ffn_res_write", (S,), F32, f32_from_bf16(f"{spfx}.ffn_connection.writer.write_logit")))
            out.append((f"{gpfx}.ffn_res_ret", (S,), F32,
                        f32_from_bf16(f"{spfx}.ffn_connection.writer.discount.retention_logit")))
            out.append((f"{gpfx}.sc_moe_res_read", (S,), F32,
                        f32_from_bf16(f"{spfx}.shortcut_moe_reader.read_logit")))
        out.append((f"{gpfx}.sc_moe_norm.weight", (D,), BF16, bf16_raw(f"{spfx}.shortcut_moe_pre_norm.weight")))
        out.append((f"{gpfx}.ffn_gate_inp.weight", (D, E), BF16, bf16_raw(f"{spfx}.gate.weight")))
        out.append((f"{gpfx}.exp_probs_b.bias", (E,), F32, f32_raw(f"{spfx}.router_biases")))
        out.append((f"{gpfx}.ffn_lat_down.weight", (D, EL), BF16, bf16_raw(f"{spfx}.routed_expert_down_proj.weight")))
        out.append((f"{gpfx}.ffn_lat_norm.weight", (EL,), BF16, bf16_raw(f"{spfx}.routed_expert_norm.weight")))
        out.append((f"{gpfx}.ffn_lat_up.weight", (EL, D), BF16, bf16_raw(f"{spfx}.routed_expert_up_proj.weight")))
        out.append((f"{gpfx}.ffn_up_exps.weight", (EL, EFF, E), MXFP4, expert_stack(spfx, "w1", EFF, EL)))
        out.append((f"{gpfx}.ffn_down_exps.weight", (EFF, EL, E), MXFP4, expert_stack(spfx, "w2", EL, EFF)))
        qt1, fn1 = scaled_mat(f"{spfx}.shared_experts.w1", EFF, D)
        qt2, fn2 = scaled_mat(f"{spfx}.shared_experts.w2", D, EFF)
        out.append((f"{gpfx}.ffn_up_shexp.weight", (D, EFF), qt1, fn1))
        out.append((f"{gpfx}.ffn_down_shexp.weight", (EFF, D), qt2, fn2))

    # Global tensors + MTP
    head_entries = [
        ("token_embd.weight", (D, V), BF16, bf16_raw("tok_embeddings.weight")),
        ("output_norm.weight", (D,), BF16, bf16_raw("norm.weight")),
        ("output_res_read", (S,), F32, f32_from_bf16("wide_residual_readout.read_logit")),
        ("output.weight", (D, V), BF16, bf16_raw("output.weight")),
        ("mtp.norm_e.weight", (D,), BF16, bf16_raw("mtp_norm_e.weight")),
        ("mtp.norm_h.weight", (D,), BF16, bf16_raw("mtp_norm_h.weight")),
        ("mtp.output_norm.weight", (D,), BF16, bf16_raw("mtp_norm.weight")),
    ]
    qtl, fnl = scaled_mat("mtp_linear", D, 2 * D)
    head_entries.append(("mtp.linear.weight", (2 * D, D), qtl, fnl))
    head_entries.append(("mtp.blk.0.attn_norm.weight", (D,), BF16, bf16_raw("mtp_layers.0.attention_norm.weight")))
    add_dsa(head_entries, "mtp_layers.0", "mtp.blk.0")
    add_moe(head_entries, "mtp_layers.0", "mtp.blk.0", has_wide=False)

    # 40 decoder blocks
    blk_entries: list[list] = []
    for b in blocks:
        bi = b["idx"]
        ms = b["mixer_sub"]
        spfx = f"layers.{ms}"
        gpfx = f"blk.{bi}"
        ent = [
            (f"{gpfx}.attn_norm.weight", (D,), BF16, bf16_raw(f"{spfx}.attention_norm.weight")),
            (f"{gpfx}.attn_res_read", (S,), F32, f32_from_bf16(f"{spfx}.attention_connection.reader.read_logit")),
            (f"{gpfx}.attn_res_write", (S,), F32, f32_from_bf16(f"{spfx}.attention_connection.writer.write_logit")),
            (f"{gpfx}.attn_res_ret", (S,), F32,
             f32_from_bf16(f"{spfx}.attention_connection.writer.discount.retention_logit")),
        ]
        if b["mixer"] == "M":
            d_conv = GQK + GQK * PH + GV * PH  # 16896
            ent.append((f"{gpfx}.gdp_qkv.weight", (D, d_conv), BF16,
                        stacked_bf16([f"{spfx}.attention.wq.weight", f"{spfx}.attention.wk.weight",
                                      f"{spfx}.attention.wv.weight"])))
            ent.append((f"{gpfx}.gdp_qkv_conv.weight", (CK, d_conv), BF16,
                        stacked_bf16([f"{spfx}.attention.q_conv1d.weight", f"{spfx}.attention.k_conv1d.weight",
                                      f"{spfx}.attention.v_conv1d.weight"])))
            ent.append((f"{gpfx}.gdp_o_gate.weight", (D, GV), BF16, bf16_raw(f"{spfx}.attention.wo_gate.weight")))
            ent.append((f"{gpfx}.gdp_decay.weight", (D, int(p["gdp"]["n_v_heads"])), BF16,
                        bf16_raw(f"{spfx}.attention.w_decay.weight")))
            ent.append((f"{gpfx}.gdp_beta.weight", (D, int(p["gdp"]["n_v_heads"]) * PH), BF16,
                        bf16_raw(f"{spfx}.attention.w_beta.weight")))
            ent.append((f"{gpfx}.gdp_a_log", (int(p["gdp"]["n_v_heads"]),), F32,
                        f32_from_bf16(f"{spfx}.attention.decay.A_log")))
            ent.append((f"{gpfx}.gdp_dt_bias", (int(p["gdp"]["n_v_heads"]),), F32,
                        f32_from_bf16(f"{spfx}.attention.decay.dt_bias")))
            ent.append((f"{gpfx}.gdp_o_norm.weight", (GV,), BF16, bf16_raw(f"{spfx}.attention.o_norm.weight")))
            ent.append((f"{gpfx}.gdp_out.weight", (GV, D), BF16, bf16_raw(f"{spfx}.attention.wo.weight")))
        else:
            add_dsa(ent, spfx, gpfx)

        if b["ffn"] == "-":
            fpfx = f"layers.{b['ffn_sub']}"
            ent.append((f"{gpfx}.ffn_norm.weight", (D,), BF16, bf16_raw(f"{fpfx}.ffn_norm.weight")))
            ent.append((f"{gpfx}.ffn_res_read", (S,), F32, f32_from_bf16(f"{fpfx}.ffn_connection.reader.read_logit")))
            ent.append((f"{gpfx}.ffn_res_write", (S,), F32, f32_from_bf16(f"{fpfx}.ffn_connection.writer.write_logit")))
            ent.append((f"{gpfx}.ffn_res_ret", (S,), F32,
                        f32_from_bf16(f"{fpfx}.ffn_connection.writer.discount.retention_logit")))
            qt1, fn1 = scaled_mat(f"{fpfx}.ffn.ffn.w1", FF, D)
            qt2, fn2 = scaled_mat(f"{fpfx}.ffn.ffn.w2", D, FF)
            ent.append((f"{gpfx}.ffn_up.weight", (D, FF), qt1, fn1))
            ent.append((f"{gpfx}.ffn_down.weight", (FF, D), qt2, fn2))
        elif b["ffn"] == "E":
            add_moe(ent, spfx, gpfx, has_wide=True)
        blk_entries.append(ent)

    _ = dense_qt
    return head_entries, blk_entries


def make_mmproj_entries(src: SafetensorsDir, p: dict, claimed: set[str]) -> tuple[list[bytes], list]:
    """Build Pixtral 30L mmproj GGUF KVs and tensor entries, claiming every vision safetensors key."""
    ve = p["vision_encoder"]
    D = int(ve["hidden_size"])           # 2048
    FF = int(ve["intermediate_size"])    # 6144
    NL = int(ve["num_hidden_layers"])    # 30
    NH = int(ve["num_attention_heads"])  # 16
    HD = D // NH                         # 128
    PS = int(ve["patch_size"])           # 14
    MG = int(ve["spatial_merge_size"])   # 2
    PD = int(p["dim"])                   # 3072
    IMG_BREAK_ID = int(ve["image_break_token_id"])  # 12
    IMG_END_ID = int(ve["image_end_token_id"])      # 13

    def claim(k: str) -> str:
        if k not in src.meta:
            raise KeyError(f"missing vision key: {k}")
        claimed.add(k)
        return k

    def f32_from_bf16(k: str):
        claim(k)
        return lambda k=k: bf16_to_f32(src.read(k)).tobytes()

    def bf16_raw(k: str):
        claim(k)
        return lambda k=k: src.read(k)

    def embed_row(tid: int):
        sh, _, _, off, _ = src.meta["tok_embeddings.weight"]
        row_b = PD * 2
        return lambda tid=tid, sh=sh, off=off, row_b=row_b: os.pread(src.fds[sh], row_b, off + tid * row_b)

    kvs = [
        kv_u32("general.alignment", ALIGN),
        kv_str("general.architecture", "clip"),
        kv_str("general.name", "Mistral-5-Nano-Pixtral-mmproj"),
        kv_bool("clip.has_vision_encoder", True),
        kv_str("clip.projector_type", "pixtral"),
        kv_bool("clip.use_gelu", True),
        kv_u32("clip.vision.embedding_length", D),
        kv_u32("clip.vision.feed_forward_length", FF),
        kv_u32("clip.vision.block_count", NL),
        kv_u32("clip.vision.attention.head_count", NH),
        kv_u32("clip.vision.patch_size", PS),
        kv_u32("clip.vision.image_size", int(ve["max_image_size"])),
        kv_u32("clip.vision.spatial_merge_size", MG),
        kv_u32("clip.vision.projection_dim", PD),
        kv_f32("clip.vision.attention.layer_norm_epsilon", float(p["norm_eps"])),
        kv_f32("clip.vision.rope.freq_base", float(ve["rope_theta"])),
        kv_arr_f32("clip.vision.image_mean", CLIP_MEAN),
        kv_arr_f32("clip.vision.image_std", CLIP_STD),
    ]

    entries = [
        ("v.patch_embd.weight", (PS, PS, 3, D), F32, f32_from_bf16("vision_encoder.patch_conv.weight")),
        ("v.pre_ln.weight", (D,), F32, f32_from_bf16("vision_encoder.ln_pre.weight")),
    ]
    for i in range(NL):
        sp = f"vision_encoder.transformer.layers.{i}"
        gp = f"v.blk.{i}"
        qk_keys = (claim(f"{sp}.attention.wq.weight"), claim(f"{sp}.attention.wk.weight"),
                   claim(f"{sp}.attention.wv.weight"))

        def qkv_pack(ks=qk_keys):
            return (permute_pixtral_qk_neox(src.read(ks[0]), NH, HD, D)
                    + permute_pixtral_qk_neox(src.read(ks[1]), NH, HD, D)
                    + src.read(ks[2]))

        entries.extend([
            (f"{gp}.ln1.weight", (D,), F32, f32_from_bf16(f"{sp}.attention_norm.weight")),
            (f"{gp}.attn_qkv.weight", (D, 3 * D), BF16, qkv_pack),
            (f"{gp}.attn_out.weight", (D, D), BF16, bf16_raw(f"{sp}.attention.wo.weight")),
            (f"{gp}.ln2.weight", (D,), F32, f32_from_bf16(f"{sp}.ffn_norm.weight")),
            (f"{gp}.ffn_gate.weight", (D, FF), BF16, bf16_raw(f"{sp}.feed_forward.w1.weight")),
            (f"{gp}.ffn_up.weight", (D, FF), BF16, bf16_raw(f"{sp}.feed_forward.w3.weight")),
            (f"{gp}.ffn_down.weight", (FF, D), BF16, bf16_raw(f"{sp}.feed_forward.w2.weight")),
        ])
    pm_key = claim("patch_merger.merging_layer.weight")
    entries.extend([
        ("v.post_ln.weight", (D,), F32, f32_from_bf16("pre_mm_projector_norm.weight")),
        ("mm.patch_merger.weight", (4 * D, D), BF16,
         lambda k=pm_key: permute_patch_merger(src.read(k), D, D)),
        ("mm.0.weight", (D, PD), BF16, bf16_raw("vision_language_adapter.w_in.weight")),
        ("mm.2.weight", (PD, PD), BF16, bf16_raw("vision_language_adapter.w_out.weight")),
        ("v.token_embd.img_break", (PD,), BF16, embed_row(IMG_BREAK_ID)),
        ("v.token_embd.img_end", (PD,), BF16, embed_row(IMG_END_ID)),
    ])
    return kvs, entries


def export_mmproj(src: SafetensorsDir, p: dict, out_path: str, claimed: set[str]) -> None:
    """Export standalone Pixtral 30L mmproj GGUF (F32 norms/patch_embd, BF16 linear weights + img_break)."""
    kvs, entries = make_mmproj_entries(src, p, claimed)
    t0 = time.time()
    write_gguf_file(out_path, kvs, entries)
    sz = os.path.getsize(out_path)
    print(f"  wrote {out_path} ({sz / (1 << 30):.2f} GiB, {len(entries)} tensors, {time.time() - t0:.1f}s)")


def _read_gguf_shard_index(path: str) -> tuple[int, list[tuple[str, tuple[int, ...], int, int, int]]]:
    """Read alignment and [(name, dims, qtype, file_offset, nbytes)] from one GGUF v3 shard."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        if ver != 3:
            raise ValueError(f"{path}: unsupported GGUF version {ver}")

        def rstr() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8")

        def skip_val(vt: int) -> object:
            if vt in (0, 1, 7):
                return f.read(1)[0]
            if vt in (2, 3):
                return struct.unpack("<H", f.read(2))[0]
            if vt in (4, 5, 6):
                return struct.unpack("<I", f.read(4))[0]
            if vt in (10, 11, 12):
                return struct.unpack("<Q", f.read(8))[0]
            if vt == 8:
                return rstr()
            if vt == 9:
                it, cnt = struct.unpack("<IQ", f.read(12))
                fixed = {0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8}
                if it in fixed:
                    f.seek(fixed[it] * cnt, os.SEEK_CUR)
                else:
                    for _ in range(cnt):
                        skip_val(it)
                return None
            raise ValueError(f"{path}: unknown GGUF kv type {vt}")

        align = 32
        for _ in range(nkv):
            k = rstr()
            vt = struct.unpack("<I", f.read(4))[0]
            v = skip_val(vt)
            if k == "general.alignment" and isinstance(v, int) and v > 0:
                align = v
        raw_t = []
        for _ in range(nt):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            qt, off = struct.unpack("<IQ", f.read(12))
            raw_t.append((name, dims, qt, off))
        pos = f.tell()
        base = (pos + align - 1) // align * align
        out = [(name, dims, qt, base + off, qtype_nbytes(qt, dims)) for name, dims, qt, off in raw_t]
        return align, out


def export_overlay_q8_entries(all_entries: list, out_path: str) -> None:
    """Write standalone Q8_0 overlay GGUF from an ordered list of (name, dims, qtype, producer)."""
    ov_entries = []
    for name, dims, qt, prod in all_entries:
        if not is_q8_overlay_tensor(name):
            continue
        if len(dims) != 2 or qt != BF16:
            raise ValueError(f"{name}: expected 2D BF16 for Q8_0 overlay, got dims={dims} qtype={qt}")
        cols, rows = dims
        ov_entries.append((name, dims, Q8_0, lambda p=prod, r=rows, c=cols: quantize_q8_0(p(), r, c)))
    if not ov_entries:
        raise ValueError("no matching BF16 tensors found for Q8_0 overlay")
    kvs = [
        kv_u32("general.alignment", ALIGN),
        kv_str("osmos.overlay", "Mistral-5-Nano Q8_0 dense/GDP/latent/lm_head overlay"),
    ]
    t0 = time.time()
    write_gguf_file(out_path, kvs, ov_entries)
    sz = os.path.getsize(out_path)
    print(f"  wrote {out_path} ({sz / (1 << 30):.2f} GiB, {len(ov_entries)} Q8_0 tensors, {time.time() - t0:.1f}s)",
          flush=True)


def export_overlay_q8_from_gguf(first_shard: str, out_path: str) -> None:
    """Build Q8_0 overlay GGUF directly from an existing sharded (or single-file) lossless m5 GGUF."""
    if "-00001-of-" in first_shard:
        pat = first_shard.replace("-00001-of-", "-*-of-")
        shards = sorted(glob.glob(pat))
    else:
        shards = [first_shard]
    if not shards:
        raise FileNotFoundError(f"no GGUF shards matched {first_shard}")
    entries = []
    for sh in shards:
        _, ts = _read_gguf_shard_index(sh)
        for name, dims, qt, off, nb in ts:
            if not is_q8_overlay_tensor(name):
                continue
            def _read(p=sh, o=off, n=nb):
                with open(p, "rb") as f:
                    f.seek(o)
                    b = f.read(n)
                if len(b) != n:
                    raise IOError(f"{p}: short read ({len(b)} != {n})")
                return b
            entries.append((name, dims, qt, _read))
    export_overlay_q8_entries(entries, out_path)


def check_conversions(src: SafetensorsDir) -> None:
    """Self-verify MXFP4 repack, MXFP8 quantization, Pixtral RoPE permutation, and patch_merger permutation."""
    e2m1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
    # 1. MXFP4 lossless repack check on layers.5.experts.0.w1 (4096 x 768)
    wraw = src.read("layers.5.experts.0.w1.weight")
    sraw = src.read("layers.5.experts.0.w1.weight_scale")
    packed = repack_mxfp4(wraw, sraw, 4096, 768)
    # Decode checkpoint native (adjacent nibbles)
    w = np.frombuffer(wraw, np.uint8).reshape(4096, 384)
    sc = np.frombuffer(sraw, np.uint8).reshape(4096, 24)
    sc_f = (sc.astype(np.uint32) << 23).view(np.float32)
    ref = np.empty((4096, 768), np.float32)
    ref[:, 0::2] = e2m1[w & 0x0F]
    ref[:, 1::2] = e2m1[w >> 4]
    ref = (ref.reshape(4096, 24, 32) * sc_f[:, :, None]).reshape(4096, 768)
    # Decode GGML MXFP4 (split-half nibbles + doubled E2M1 * 2^(e-128))
    pk = np.frombuffer(packed, np.uint8).reshape(4096, 24, 17)
    ge = pk[:, :, 0].astype(np.int32)
    gqs = pk[:, :, 1:]
    got = np.empty((4096, 24, 32), np.float32)
    got[:, :, :16] = e2m1[gqs & 0x0F] * 2.0
    got[:, :, 16:] = e2m1[gqs >> 4] * 2.0
    got = (got * np.exp2((ge - 128).astype(np.float32))[:, :, None]).reshape(4096, 768)
    assert np.array_equal(ref, got), "MXFP4 repack bit mismatch!"

    # 2. MXFP8 quantization check on layers.5.attention.wq (4096 x 3072)
    wq = src.read("layers.5.attention.wq.weight")
    qs = src.read("layers.5.attention.wq.qscale_weight")
    m8 = quantize_mxfp8(wq, qs, 4096, 3072)
    m8_arr = np.frombuffer(m8, np.uint8).reshape(4096, 96, 33)
    s_got = (m8_arr[:, :, 0].astype(np.uint32) << 23).view(np.float32)
    w_deq = (e4m3fn_to_f32(m8_arr[:, :, 1:]) * s_got[:, :, None]).reshape(4096, 3072)
    w_ref = bf16_to_f32(wq).reshape(4096, 3072)
    rel = float(np.linalg.norm(w_deq - w_ref) / np.linalg.norm(w_ref))
    assert rel < 0.03, f"MXFP8 quantization rel error too large: {rel}"

    # 3. Pixtral RoPE permutation algebra check on vision layer 0
    vq = src.read("vision_encoder.transformer.layers.0.attention.wq.weight")
    vk = src.read("vision_encoder.transformer.layers.0.attention.wk.weight")
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 2048)).astype(np.float32)
    r_pos, c_pos = np.array([0, 1, 2, 3], np.float32), np.array([1, 0, 3, 2], np.float32)
    freqs = 1.0 / (10000.0 ** (2.0 * np.arange(64, dtype=np.float32) / 128.0))
    fh, fw = freqs[0::2], freqs[1::2]
    # Native adjacent rotation
    qn = (x @ bf16_to_f32(vq).reshape(2048, 2048).T).reshape(4, 16, 128)
    kn = (x @ bf16_to_f32(vk).reshape(2048, 2048).T).reshape(4, 16, 128)
    ang_n = np.concatenate([r_pos[:, None] * fh[None, :], c_pos[:, None] * fw[None, :]], axis=1)
    cn, sn = np.cos(ang_n)[:, None, :], np.sin(ang_n)[:, None, :]
    qnr = np.empty_like(qn)
    knr = np.empty_like(kn)
    qnr[:, :, 0::2] = qn[:, :, 0::2] * cn - qn[:, :, 1::2] * sn
    qnr[:, :, 1::2] = qn[:, :, 0::2] * sn + qn[:, :, 1::2] * cn
    knr[:, :, 0::2] = kn[:, :, 0::2] * cn - kn[:, :, 1::2] * sn
    knr[:, :, 1::2] = kn[:, :, 0::2] * sn + kn[:, :, 1::2] * cn
    dots_n = np.einsum("thd,shd->hts", qnr, knr)
    # NeoX half-split permuted rotation
    qp = (x @ bf16_to_f32(permute_pixtral_qk_neox(vq, 16, 128, 2048)).reshape(2048, 2048).T).reshape(4, 16, 128)
    kp = (x @ bf16_to_f32(permute_pixtral_qk_neox(vk, 16, 128, 2048)).reshape(2048, 2048).T).reshape(4, 16, 128)
    qpr = np.concatenate([qp[:, :, :64] * cn - qp[:, :, 64:] * sn,
                          qp[:, :, :64] * sn + qp[:, :, 64:] * cn], axis=-1)
    kpr = np.concatenate([kp[:, :, :64] * cn - kp[:, :, 64:] * sn,
                          kp[:, :, :64] * sn + kp[:, :, 64:] * cn], axis=-1)
    dots_p = np.einsum("thd,shd->hts", qpr, kpr)
    max_diff = float(np.max(np.abs(dots_n - dots_p)))
    assert max_diff < 1e-4, f"Pixtral RoPE permutation mismatch: {max_diff}"

    # 4. PatchMerger column permutation check
    pm = src.read("patch_merger.merging_layer.weight")
    feat = rng.standard_normal((4, 2048)).astype(np.float32)  # 4 patches in 2x2 block
    y_ch = feat.T.reshape(8192) @ bf16_to_f32(pm).reshape(2048, 8192).T
    y_pt = feat.reshape(8192) @ bf16_to_f32(permute_patch_merger(pm, 2048, 2048)).reshape(2048, 8192).T
    pm_diff = float(np.max(np.abs(y_ch - y_pt)))
    assert pm_diff < 1e-4, f"PatchMerger permutation mismatch: {pm_diff}"
    print(f"  --check ok: MXFP4 bit-exact, MXFP8 rel_l2={rel:.5f}, Pixtral RoPE diff={max_diff:.2e}, PatchMerger diff={pm_diff:.2e}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Mistral 5 (NemoChonk-Nano-95B) safetensors to sharded GGUF v3")
    ap.add_argument("--src", default="", help="Checkpoint directory with params.json, tekken.json, consolidated-*.safetensors")
    ap.add_argument("--from-gguf", default="", help="Existing lossless m5 GGUF (first shard) to build --overlay-q8 from")
    ap.add_argument("--out", default="", help="Output prefix: <out>-0000k-of-0000N.gguf")
    ap.add_argument("--mmproj-out", default="", help="Optional standalone Pixtral mmproj GGUF output path")
    ap.add_argument("--overlay-q8", default="", help="Optional standalone Q8_0 dense/GDP/latent/lm_head overlay GGUF output path")
    ap.add_argument("--bf16-dense", action="store_true", help="Keep the 104 qscale_weight layers in BF16 instead of MXFP8")
    ap.add_argument("--split-gb", type=float, default=16.0, help="Target shard size in GiB (default: 16)")
    ap.add_argument("--check", action="store_true", help="Run mathematical self-checks on live checkpoint weights")
    args = ap.parse_args()

    if args.from_gguf:
        if not args.overlay_q8:
            ap.error("--from-gguf requires --overlay-q8")
        if args.src or args.out or args.mmproj_out:
            ap.error("--from-gguf cannot be combined with --src, --out, or --mmproj-out")
        export_overlay_q8_from_gguf(args.from_gguf, args.overlay_q8)
        return
    if not args.src:
        ap.error("--src is required (unless using --from-gguf with --overlay-q8)")

    with open(os.path.join(args.src, "params.json"), encoding="utf-8") as f:
        p = json.load(f)
    blocks = parse_blocks(p["hybrid_layer_pattern"])
    src = SafetensorsDir(args.src)
    try:
        if args.check:
            check_conversions(src)
        claimed: set[str] = set()
        head_entries, blk_entries = make_entries(src, p, blocks, args.bf16_dense, claimed)

        if args.mmproj_out:
            export_mmproj(src, p, args.mmproj_out, claimed)
        elif args.check:
            _, mm_entries = make_mmproj_entries(src, p, claimed)
            mm_bytes = sum(qtype_nbytes(qt, dims) for _, dims, qt, _ in mm_entries)
            print(f"  --check mmproj: {len(mm_entries)} tensors ({mm_bytes / (1 << 30):.2f} GiB)")
        else:
            # Mark vision keys as intentionally skipped for completeness check
            for k in src.meta:
                if k.startswith(("vision_", "patch_merger.", "pre_mm_projector_norm.")):
                    claimed.add(k)

        missing = set(src.meta) - claimed
        if missing:
            raise RuntimeError(f"Unclaimed safetensors keys ({len(missing)}): {sorted(missing)[:10]}")
        if args.overlay_q8:
            all_entries = list(head_entries) + [e for b in blk_entries for e in b]
            export_overlay_q8_entries(all_entries, args.overlay_q8)
        if args.check:
            n_llm = len(head_entries) + sum(len(b) for b in blk_entries)
            llm_bytes = (sum(qtype_nbytes(qt, dims) for _, dims, qt, _ in head_entries)
                         + sum(qtype_nbytes(qt, dims) for b in blk_entries for _, dims, qt, _ in b))
            print(f"  --check completeness: all {len(claimed)}/{len(src.meta)} safetensors keys claimed "
                  f"({n_llm} LLM tensors, {llm_bytes / (1 << 30):.2f} GiB)")
            if not args.out and not args.mmproj_out and not args.overlay_q8:
                return

        if not args.out:
            return

        # Partition head_entries + 40 blocks into balanced shards <= split_bytes
        split_bytes = int(args.split_gb * (1 << 30))
        shards: list[list] = [list(head_entries)]
        cur_bytes = sum(qtype_nbytes(qt, dims) for _, dims, qt, _ in head_entries)
        for ent in blk_entries:
            eb = sum(qtype_nbytes(qt, dims) for _, dims, qt, _ in ent)
            if cur_bytes + eb > split_bytes and len(shards[-1]) > 0:
                shards.append([])
                cur_bytes = 0
            shards[-1].extend(ent)
            cur_bytes += eb

        n_shards = len(shards)
        total_tensors = sum(len(s) for s in shards)
        base_kvs = build_model_kvs(p, blocks, os.path.join(args.src, "tekken.json"))
        print(f"Converting {args.src} -> {n_shards} shards ({total_tensors} tensors, "
              f"dense={'BF16' if args.bf16_dense else 'MXFP8'})...")
        for si, ent in enumerate(shards):
            path = f"{args.out}-{si + 1:05d}-of-{n_shards:05d}.gguf"
            if os.path.exists(path):
                print(f"  skip existing {path}")
                continue
            kvs = list(base_kvs) if si == 0 else [
                kv_u32("general.alignment", ALIGN),
                kv_str("general.architecture", "mistral5"),
                kv_str("general.name", "Mistral-5-Nano-NemoChonk-95B"),
            ]
            kvs.extend([
                kv_u16("split.no", si),
                kv_u16("split.count", n_shards),
                kv_i32("split.tensors.count", total_tensors),
            ])
            t0 = time.time()
            write_gguf_file(path, kvs, ent)
            sz = os.path.getsize(path)
            print(f"  shard {si + 1}/{n_shards}: {path} ({sz / (1 << 30):.2f} GiB, {len(ent)} tensors, {time.time() - t0:.1f}s)",
                  flush=True)
    finally:
        src.close()


if __name__ == "__main__":
    main()
