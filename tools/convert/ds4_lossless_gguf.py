#!/usr/bin/env python3
"""tools/convert/ds4_lossless_gguf.py - standalone bit-exact lossless DeepSeek-V4.1-Flash GGUF converter.

    python3 tools/convert/ds4_lossless_gguf.py <base-first-shard.gguf> <out-dir> \\
        [--repo deepseek-ai/DeepSeek-V4.1-Flash-1214] [--headers headers.json] \\
        [--local safetensors-dir] [--expert-shards 8] [--only 1,2,...]

Produces a standalone, 100% bit-exact lossless GGUF split (1 dense/metadata shard + N expert shards;
no Engram shard - pair with the lossless MXFP8 Engram via --engram):
  - Routed experts (40 x 384): native MXFP4 (E2M1 nibbles + E8M0/32 scale, zero rounding).
  - FP8 dense matrices (attn, shared experts, engram_kv, indexer.wq_b): native F8_E4M3 + 32x32 E8M0
    repacked bit-for-bit into MXFP8 (33 bytes / 32 values, repeating each 32x32 tile's E8M0 scale byte).
  - token_embd.weight & output.weight: native BF16 as stored.
  - Metadata (tokenizer, Engram tables/multipliers, architecture) and already-lossless F32/BF16 small
    tensors (norms, router, HC, compressor, indexer.k/proj, engram_gate, sinks) copied from base GGUF,
    refusing any unreplaced quantized tensor.
"""
import argparse
import concurrent.futures
import glob
import json
import os
import re
import struct
import subprocess
import sys
import time
import urllib.request

import numpy as np

DEFAULT_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
LAYERS, EXPERTS, DIM, FF = 40, 384, 5120, 2304
F32, BF16, MXFP4, MXFP8 = 0, 30, 39, 43
BLOCK, MXFP4_BYTES, MXFP8_BYTES = 32, 17, 33
ALIGN = 4096
CHUNK, STREAMS = 64 << 20, 16

FP8_DENSE_MAP = {
    "attn_kv.weight": "attn.wkv",
    "attn_q_a.weight": "attn.wq_a",
    "attn_q_b.weight": "attn.wq_b",
    "attn_output_a.weight": "attn.wo_a",
    "attn_output_b.weight": "attn.wo_b",
    "ffn_gate_shexp.weight": "ffn.shared_experts.w1",
    "ffn_down_shexp.weight": "ffn.shared_experts.w2",
    "ffn_up_shexp.weight": "ffn.shared_experts.w3",
    "engram_kv.weight": "engram.wkv",
    "indexer.attn_q_b.weight": "attn.indexer.wq_b",
}
EXP_KINDS = (("gate", "w1", DIM, FF), ("up", "w3", DIM, FF), ("down", "w2", FF, DIM))

GGUF_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
DROP_KVS = {"general.alignment", "general.name", "general.file_type",
            "split.no", "split.count", "split.tensors.count"}


def gguf_str(text: str) -> bytes:
    b = text.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def hf_token() -> str:
    t = os.environ.get("HF_TOKEN")
    if t:
        return t.strip()
    try:  # (the repo is public: no token, no login - its requests go without one)
        out = subprocess.run(["hf", "auth", "token"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""
    return out.splitlines()[-1].strip() if out else ""


def local_headers(local_dir: str) -> dict | None:
    """--local's own headers (its index and each shard's first bytes), or None when it has no index"""
    index = os.path.join(local_dir, "model.safetensors.index.json")
    if not os.path.exists(index):
        return None
    with open(index, encoding="utf-8") as f:
        shards = sorted(set(json.load(f)["weight_map"].values()))
    hs = {}
    for shard in shards:
        with open(os.path.join(local_dir, shard), "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        h["__base__"] = 8 + n
        hs[shard] = h
    return hs


def save_headers(path: str, hs: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".part", "w", encoding="utf-8") as f:
        json.dump(hs, f)
    os.replace(path + ".part", path)


def load_headers(path: str, repo: str, tok: str, local_dir: str | None = None) -> dict:
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    hs = local_headers(local_dir) if local_dir else None
    if hs is not None:  # (--local: no network)
        save_headers(path, hs)
        return hs
    url = f"https://huggingface.co/{repo}/resolve/main/"

    def get(name: str, a=None, b=None) -> bytes:
        hdr = {"User-Agent": "osmos-lossless"}
        if tok:
            hdr["Authorization"] = f"Bearer {tok}"
        if a is not None:
            hdr["Range"] = f"bytes={a}-{b}"
        return urllib.request.urlopen(urllib.request.Request(url + name, headers=hdr), timeout=120).read()

    shards = sorted(set(json.loads(get("model.safetensors.index.json"))["weight_map"].values()))

    def one(shard: str):
        n = struct.unpack("<Q", get(shard, 0, 7))[0]
        h = json.loads(get(shard, 8, 8 + n - 1))
        h["__base__"] = 8 + n
        return shard, h

    with concurrent.futures.ThreadPoolExecutor(12) as ex:
        hs = dict(ex.map(one, shards))
    save_headers(path, hs)
    return hs


def fetch_range(repo: str, shard: str, a: int, b: int, tok: str, local_dir: str | None) -> bytes:
    if local_dir:
        p = os.path.join(local_dir, shard)
        if os.path.exists(p):
            with open(p, "rb") as f:
                f.seek(a)
                data = f.read(b - a)
            if len(data) != b - a:
                raise IOError(f"{p}: short read {len(data)} of {b - a}")
            return data
    url = f"https://huggingface.co/{repo}/resolve/main/{shard}"
    hdr = {"Range": f"bytes={a}-{b - 1}", "User-Agent": "osmos-lossless"}
    if tok:
        hdr["Authorization"] = f"Bearer {tok}"
    for attempt in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=120) as r:
                data = r.read()
            if len(data) == b - a:
                return data
            raise IOError(f"{shard} [{a}:{b}]: got {len(data)} of {b - a} bytes")
        except Exception as e:  # noqa: BLE001
            if attempt == 7:
                raise
            time.sleep(min(60, 2 ** attempt))
            print(f"  retry {shard} {a}: {e}", file=sys.stderr, flush=True)
    raise AssertionError("unreachable")


def fetch_tensors(repo: str, hs: dict, names: list[str], tok: str, local_dir: str | None) -> dict[str, bytes]:
    where = {}
    for shard, h in hs.items():
        base = h["__base__"]
        for k, v in h.items():
            if not k.startswith("__"):
                where[k] = (shard, base + v["data_offsets"][0], base + v["data_offsets"][1])
    want = []
    for k in names:
        if k not in where:
            raise KeyError(f"missing safetensor {k}")
        shard, a, b = where[k]
        want.append((shard, a, b, k))
    want.sort()
    spans = []
    for shard, a, b, _ in want:
        if spans and spans[-1][0] == shard and spans[-1][2] == a:
            spans[-1][2] = b
        else:
            spans.append([shard, a, b])
    jobs = [(s, x, min(x + CHUNK, b)) for s, a, b in spans for x in range(a, b, CHUNK)]
    with concurrent.futures.ThreadPoolExecutor(STREAMS) as ex:
        parts = dict(zip(jobs, ex.map(lambda j: fetch_range(repo, j[0], j[1], j[2], tok, local_dir), jobs)))
    out = {}
    for shard, a, b, k in want:
        buf = bytearray()
        for (s, x, y), data in ((j, parts[j]) for j in jobs if j[0] == shard and j[1] < b and j[2] > a):
            buf += data[max(a, x) - x:min(b, y) - x]
        if len(buf) != b - a:
            raise IOError(f"{k}: assembled {len(buf)} of {b - a} bytes")
        out[k] = bytes(buf)
    return out


def repack_mxfp4(weight: bytes, scale: bytes, rows: int, cols: int) -> bytes:
    """Bit-exact repack of DeepSeek E2M1 [rows, cols/2] + E8M0 [rows, cols/32] -> GGUF MXFP4 (17 B / 32 vals)."""
    if cols % BLOCK != 0:
        raise ValueError(f"MXFP4 cols {cols} not divisible by {BLOCK}")
    if len(weight) != rows * cols // 2 or len(scale) != rows * (cols // BLOCK):
        raise ValueError(f"MXFP4 byte mismatch for {rows}x{cols}: w={len(weight)} s={len(scale)}")
    w = np.frombuffer(weight, np.uint8).reshape(rows, cols // 2)
    e = np.frombuffer(scale, np.uint8).reshape(rows, cols // BLOCK)
    codes = np.empty((rows, cols), np.uint8)
    codes[:, 0::2], codes[:, 1::2] = w & 0x0F, w >> 4
    codes = codes.reshape(rows, cols // BLOCK, BLOCK)
    qs = codes[:, :, :16] | (codes[:, :, 16:] << 4)
    return np.concatenate([e[:, :, None], qs], axis=2).tobytes()


def repack_mxfp8(weight: bytes, scale: bytes, rows: int, cols: int) -> bytes:
    """Bit-exact repack of DeepSeek F8_E4M3 [rows, cols] + 32x32 F8_E8M0 [rows/32, cols/32] -> GGUF MXFP8 (33 B / 32)."""
    if rows % BLOCK != 0 or cols % BLOCK != 0:
        raise ValueError(f"MXFP8 shape {rows}x{cols} not divisible by {BLOCK}")
    if len(weight) != rows * cols or len(scale) != (rows // BLOCK) * (cols // BLOCK):
        raise ValueError(f"MXFP8 byte mismatch for {rows}x{cols}: w={len(weight)} s={len(scale)}")
    w = np.frombuffer(weight, np.uint8).reshape(rows, cols // BLOCK, BLOCK)
    s2 = np.frombuffer(scale, np.uint8).reshape(rows // BLOCK, cols // BLOCK)
    e = np.repeat(s2, BLOCK, axis=0)  # [rows, cols/32]: exact same E8M0 scale for all 32 rows in the tile
    return np.concatenate([e[:, :, None], w], axis=2).tobytes()


def read_gguf_shard(path: str):
    """Parse one GGUF shard's raw KV entries (name, raw_bytes), alignment, and tensor directory."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not GGUF")
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        if ver != 3:
            raise ValueError(f"{path}: unsupported GGUF version {ver}")

        def read_str_raw():
            nb = struct.unpack("<Q", f.read(8))[0]
            b = f.read(nb)
            return b.decode("utf-8"), struct.pack("<Q", nb) + b

        def skip_val(vt: int):
            if vt == 8:
                nb = struct.unpack("<Q", f.read(8))[0]
                f.seek(nb, 1)
            elif vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et in GGUF_SCALAR_SIZES:
                    f.seek(cnt * GGUF_SCALAR_SIZES[et], 1)
                else:
                    for _ in range(cnt):
                        skip_val(et)
            else:
                f.seek(GGUF_SCALAR_SIZES[vt], 1)

        kvs = []
        align = 32
        for _ in range(nkv):
            p0 = f.tell()
            key, _ = read_str_raw()
            vt = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and vt == 4:
                align = struct.unpack("<I", f.read(4))[0]
            else:
                skip_val(vt)
            p1 = f.tell()
            f.seek(p0)
            kvs.append((key, f.read(p1 - p0)))

        tensors = []
        for _ in range(nt):
            name, _ = read_str_raw()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ty, off = struct.unpack("<IQ", f.read(12))
            tensors.append((name, dims, ty, off))

        data_base = (f.tell() + align - 1) // align * align
        return kvs, tensors, data_base


def read_base_model(first_shard: str):
    """Read shard 1 KV metadata and all non-expert tensors across existing base model shards."""
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", first_shard)
    if not m or int(m.group(1)) != 1:
        raise ValueError(f"{first_shard}: expected first shard -00001-of-NNNNN.gguf")
    count = int(m.group(2))
    prefix = first_shard[:m.start()]
    shards = []
    for i in range(1, count + 1):
        p = f"{prefix}-{i:05d}-of-{count:05d}.gguf"
        if os.path.exists(p):
            shards.append(p)
        elif i < count:
            raise FileNotFoundError(f"missing base shard {p}")
    kvs, _, _ = read_gguf_shard(shards[0])
    tensors = {}
    for p in shards:
        _, ts, data_base = read_gguf_shard(p)
        for name, dims, ty, off in ts:
            if name == "per_layer_token_embd.weight":
                continue
            tensors[name] = (p, dims, ty, data_base + off)
    return kvs, tensors


def safetensor_for_dense(gguf_name: str):
    """Map a GGUF dense tensor name -> (safetensor_prefix_or_key, target_qtype), or None if kept from base."""
    if gguf_name == "token_embd.weight":
        return "embed.weight", BF16
    if gguf_name == "output.weight":
        return "head.weight", BF16
    m = re.match(r"^blk\.(\d+)\.(.+)$", gguf_name)
    if m and m.group(2) in FP8_DENSE_MAP:
        return f"layers.{m.group(1)}.{FP8_DENSE_MAP[m.group(2)]}", MXFP8
    return None


def dense_nbytes(dims: tuple[int, ...], ty: int) -> int:
    n = 1
    for d in dims:
        n *= d
    if ty == F32:
        return n * 4
    if ty == BF16:
        return n * 2
    if ty == MXFP8:
        if dims[0] % BLOCK != 0:
            raise ValueError(f"MXFP8 dim0 {dims[0]} not divisible by {BLOCK}")
        return n // BLOCK * MXFP8_BYTES
    raise ValueError(f"unexpected dense lossless type {ty}")


def build_header(kv_raw: list[bytes], tensor_specs: list[tuple[str, tuple[int, ...], int, int]]) -> bytes:
    """Build a 4 KiB-aligned GGUF v3 header from raw KV entries and (name, dims, qtype, nbytes)."""
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensor_specs), len(kv_raw)))
    for kv in kv_raw:
        out += kv
    off = 0
    for name, dims, ty, nb in tensor_specs:
        out += gguf_str(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        out += struct.pack("<IQ", ty, off)
        off += (nb + ALIGN - 1) // ALIGN * ALIGN
    out += b"\0" * ((-len(out)) % ALIGN)
    return bytes(out)


def split_kvs(no: int, count: int, total_tensors: int, name: str) -> list[bytes]:
    return [
        gguf_str("general.alignment") + struct.pack("<II", 4, ALIGN),
        gguf_str("general.name") + struct.pack("<I", 8) + gguf_str(name),
        gguf_str("split.no") + struct.pack("<IH", 2, no),
        gguf_str("split.count") + struct.pack("<IH", 2, count),
        gguf_str("split.tensors.count") + struct.pack("<Ii", 5, total_tensors),
    ]


def write_dense_shard(out_path: str, kvs: list[tuple[str, bytes]], base_tensors: dict, hs: dict,
                      repo: str, tok: str, local_dir: str | None, count: int, total_tensors: int, model_name: str):
    meta = {}
    for h in hs.values():
        for k, v in h.items():
            if not k.startswith("__"):
                meta[k] = v

    plan = []
    fetch_keys = []
    for name in sorted(base_tensors):
        if "exps.weight" in name:
            continue
        src_path, dims, base_ty, abs_off = base_tensors[name]
        rep = safetensor_for_dense(name)
        if rep is None:
            if base_ty not in (F32, BF16):
                raise ValueError(f"{name}: unreplaced quantized tensor (type {base_ty}) in base GGUF")
            nb = dense_nbytes(dims, base_ty)
            plan.append((name, dims, base_ty, nb, ("base", src_path, abs_off)))
        else:
            st_key, target_ty = rep
            if target_ty == BF16:
                mv = meta[st_key]
                rows, cols = mv["shape"]
                if mv["dtype"] != "BF16" or dims != (cols, rows):
                    raise ValueError(f"{name}: expected BF16 {(cols, rows)}, got {mv}")
                nb = dense_nbytes(dims, BF16)
                fetch_keys.append(st_key)
                plan.append((name, dims, BF16, nb, ("bf16", st_key, rows, cols)))
            else:
                wk, sk = st_key + ".weight", st_key + ".scale"
                mw, ms = meta[wk], meta[sk]
                rows, cols = mw["shape"]
                if mw["dtype"] != "F8_E4M3" or ms["dtype"] != "F8_E8M0" or dims != (cols, rows):
                    raise ValueError(f"{name}: FP8 mismatch {mw} / {ms} vs {dims}")
                if tuple(ms["shape"]) != (rows // BLOCK, cols // BLOCK):
                    raise ValueError(f"{name}: unexpected scale shape {ms['shape']} for {(rows, cols)}")
                nb = dense_nbytes(dims, MXFP8)
                fetch_keys.extend((wk, sk))
                plan.append((name, dims, MXFP8, nb, ("mxfp8", wk, sk, rows, cols)))

    t0 = time.time()
    print(f"shard 1 of {count}: fetching {len(fetch_keys)} dense safetensors...", flush=True)
    fetched = fetch_tensors(repo, hs, fetch_keys, tok, local_dir)

    kept_kvs = [raw for k, raw in kvs if k not in DROP_KVS] + split_kvs(0, count, total_tensors, model_name)
    specs = [(name, dims, ty, nb) for name, dims, ty, nb, _ in plan]
    hdr = build_header(kept_kvs, specs)
    part = out_path + ".part"
    with open(part, "wb") as out:
        out.write(hdr)
        for name, dims, ty, nb, how in plan:
            kind = how[0]
            if kind == "base":
                _, src_path, abs_off = how
                with open(src_path, "rb") as sf:
                    sf.seek(abs_off)
                    data = sf.read(nb)
            elif kind == "bf16":
                data = fetched[how[1]]
            else:
                _, wk, sk, rows, cols = how
                data = repack_mxfp8(fetched[wk], fetched[sk], rows, cols)
            if len(data) != nb:
                raise IOError(f"{name}: wrote {len(data)} of {nb} bytes")
            out.write(data)
            out.write(b"\0" * ((-nb) % ALIGN))
    os.replace(part, out_path)
    sz = os.path.getsize(out_path)
    n_mx8 = sum(1 for _, _, ty, _, _ in plan if ty == MXFP8)
    n_bf = sum(1 for _, _, ty, _, _ in plan if ty == BF16)
    n_f32 = sum(1 for _, _, ty, _, _ in plan if ty == F32)
    print(f"shard 1 of {count}: {len(plan)} tensors ({n_mx8} MXFP8, {n_bf} BF16, {n_f32} F32), "
          f"{sz / 1e9:.2f} GB in {time.time() - t0:.1f} s -> {out_path}", flush=True)


def write_expert_shard(out_path: str, shard_idx: int, layers: range, hs: dict, repo: str, tok: str,
                       local_dir: str | None, count: int, total_tensors: int, model_name: str):
    specs = []
    for l in layers:
        for name, _, cols, rows in EXP_KINDS:
            nb = rows * cols // BLOCK * MXFP4_BYTES * EXPERTS
            specs.append((f"blk.{l}.ffn_{name}_exps.weight", (cols, rows, EXPERTS), MXFP4, nb))
    hdr = build_header(split_kvs(shard_idx, count, total_tensors, model_name), specs)
    t0 = time.time()
    part = out_path + ".part"
    with open(part, "wb") as out:
        out.write(hdr)
        for l in layers:
            tl = time.time()
            keys = []
            for _, theirs, _, _ in EXP_KINDS:
                for e in range(EXPERTS):
                    p = f"layers.{l}.ffn.experts.{e}.{theirs}"
                    keys.extend((p + ".weight", p + ".scale"))
            raw = fetch_tensors(repo, hs, keys, tok, local_dir)
            for name, theirs, cols, rows in EXP_KINDS:
                wrote = 0
                for e in range(EXPERTS):
                    p = f"layers.{l}.ffn.experts.{e}.{theirs}"
                    buf = repack_mxfp4(raw[p + ".weight"], raw[p + ".scale"], rows, cols)
                    out.write(buf)
                    wrote += len(buf)
                out.write(b"\0" * ((-wrote) % ALIGN))
            del raw
            print(f"  layer {l:2d}: {time.time() - tl:.1f} s", flush=True)
    os.replace(part, out_path)
    print(f"shard {shard_idx + 1} of {count}: layers {layers.start}-{layers.stop - 1}, "
          f"{os.path.getsize(out_path) / 1e9:.2f} GB in {time.time() - t0:.1f} s -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Convert DeepSeek-V4.1-Flash safetensors to bit-exact lossless GGUF.")
    ap.add_argument("base_first", help="existing DeepSeek-V4.1-Flash first GGUF shard (for tokenizer/metadata/F32)")
    ap.add_argument("out_dir", help="output directory for standalone lossless GGUF shards")
    ap.add_argument("--repo", default=DEFAULT_REPO, help=f"HF repo id (default: {DEFAULT_REPO})")
    ap.add_argument("--headers", help="cached safetensors headers JSON (default: <out_dir>/headers.json)")
    ap.add_argument("--local", help="optional local safetensors directory")
    ap.add_argument("--expert-shards", type=int, default=8, help="number of expert shards (default: 8 -> 9 total)")
    ap.add_argument("--prefix", default="DeepSeek-V4.1-Flash-1214-Lossless-MXFP4-MXFP8", help="output shard filename prefix")
    ap.add_argument("--only", help="comma-separated 1-based shard numbers to build (e.g. 1 or 2,3)")
    a = ap.parse_args()

    if LAYERS % a.expert_shards != 0:
        raise SystemExit(f"--expert-shards {a.expert_shards} must divide {LAYERS}")
    only = {int(x) for x in a.only.split(",")} if a.only else None
    os.makedirs(a.out_dir, exist_ok=True)
    count = 1 + a.expert_shards
    per = LAYERS // a.expert_shards

    kvs, base_tensors = read_base_model(a.base_first)
    n_dense = sum(1 for k in base_tensors if "exps.weight" not in k)
    total_tensors = n_dense + LAYERS * len(EXP_KINDS)
    tok = hf_token()
    hs = load_headers(a.headers or os.path.join(a.out_dir, "headers.json"), a.repo, tok, a.local)

    p1 = os.path.join(a.out_dir, f"{a.prefix}-00001-of-{count:05d}.gguf")
    if (not only or 1 in only) and not os.path.exists(p1):
        write_dense_shard(p1, kvs, base_tensors, hs, a.repo, tok, a.local, count, total_tensors, a.prefix)

    for k in range(a.expert_shards):
        snum = k + 2
        pk = os.path.join(a.out_dir, f"{a.prefix}-{snum:05d}-of-{count:05d}.gguf")
        if (only and snum not in only) or os.path.exists(pk):
            continue
        write_expert_shard(pk, snum - 1, range(k * per, (k + 1) * per), hs, a.repo, tok, a.local,
                           count, total_tensors, a.prefix)


if __name__ == "__main__":
    main()
