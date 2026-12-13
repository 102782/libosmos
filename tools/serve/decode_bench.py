#!/usr/bin/env python3
"""tools/serve/decode_bench.py - deterministic multi-lane decode scaling and bit-exactness check on osmos-serve.

    python3 tools/serve/decode_bench.py (--config <pack dir|osmos.json> | --model <first shard>) \\
        [--dspark <drafter|inline>] [--picks <file>] --prompts <token dir> \\
        [--streams 1,2,4,8] [--modes plain,drafted] [--prompt-len 2048] [--decode 128] \\
        [--json out.json] [--against base.json]

Every stream receives its own slice of calib16k.txt (offset i * --stride, length --prompt-len) sent in deterministic
order 0..n-1 via a single atomic flush, and generates up to --decode greedy tokens concurrently. Reports both steady
S-stream decode [t0, min(last_t)] and full post-prefill clean decode [t0, max(last_t)], scaling vs the first stream
count, and verifies every stream hashes identically across all stream counts, modes, and --against.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drive import (  # noqa: E402
    Multi,
    hash_tokens,
    install_signal_cleanup,
    load_pack_config,
    pack_serve_args,
    with_drafter,
    read_ids,
)


def run_one(exe, args, env, prompts, decode, spec):
    n = len(prompts)
    results, errors = {}, []
    with Multi(exe, args, env) as eng:
        ts = eng.send_many([(i + 1, prompts[i], decode, spec) for i in range(n)])
        for i in range(n):
            rid = i + 1
            try:
                r = eng.wait(rid)
                if "err" in r or not r["tokens"]:
                    raise RuntimeError(f"stream {i}: {r.get('err', 'no tokens')}")
                times = list(r["times"])
                results[i] = {
                    "stream": i,
                    "tokens": len(r["tokens"]),
                    "hash": f"{hash_tokens(r['tokens']):016x}",
                    "first": times[0] - ts,
                    "times": times,
                    "accepted": r.get("accepted", 0),
                    "drafted": r.get("drafted", 0),
                }
            except Exception as e:  # noqa: BLE001
                errors.append(str(e))

    if errors or len(results) != n:
        return {"streams": n, "errors": errors, "turns": [], "steady": 0.0, "clean": 0.0, "dur": 0.0,
                "steady_dur": 0.0, "accept": None}

    t0 = max(r["times"][0] for r in results.values())
    t_min = min(r["times"][-1] for r in results.values())
    t_max = max(r["times"][-1] for r in results.values())
    dur = t_max - t0
    steady_dur = max(0.0, t_min - t0)
    clean_toks = sum(sum(1 for t in r["times"] if t > t0) for r in results.values())
    steady_toks = sum(sum(1 for t in r["times"] if t0 < t <= t_min) for r in results.values()) if steady_dur > 0 else 0
    tot_toks = sum(r["tokens"] for r in results.values())
    acc = sum(r["accepted"] for r in results.values())
    dr = sum(r["drafted"] for r in results.values())
    turns = [{k: v for k, v in results[i].items() if k != "times"} for i in range(n)]
    return {
        "streams": n,
        "errors": [],
        "turns": turns,
        "tokens": tot_toks,
        "clean_tokens": clean_toks,
        "steady_tokens": steady_toks,
        "dur": dur,
        "steady_dur": steady_dur,
        "clean": clean_toks / dur if dur > 0 else 0.0,
        "steady": steady_toks / steady_dur if steady_dur > 0 else 0.0,
        "accepted": acc,
        "drafted": dr,
        "accept": acc / dr if dr else None,
    }


def main():
    install_signal_cleanup()
    ap = argparse.ArgumentParser(description="Deterministic multi-lane decode scaling and bit-exactness benchmark.")
    ap.add_argument("--exe", default="bin/osmos-serve")
    ap.add_argument("--config", help="pack dir or osmos.json (populates model/drafter/engram/picks/flags)")
    ap.add_argument("--model", help="first GGUF shard (required without --config)")
    ap.add_argument("--engram", help="external Engram table GGUF")
    ap.add_argument("--stream-ngram", action="store_true", help="stream Engram table from SSD")
    ap.add_argument("--dspark", "--drafter", dest="dspark", help="drafter path or 'inline' (enables drafted mode)")
    ap.add_argument("--picks")
    ap.add_argument("--prompts", default=os.path.expanduser("~/bench/osmos-prompts"))
    ap.add_argument("--streams", default="1,2,4,8")
    ap.add_argument("--modes", help="plain,drafted (default: plain, and drafted when a drafter is configured)")
    ap.add_argument("--prompt-len", type=int, default=2048)
    ap.add_argument("--stride", type=int, default=512)
    ap.add_argument("--decode", type=int, default=128)
    ap.add_argument("--budget", default="auto")
    ap.add_argument("--max-tokens", default="4096")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--osmos-flag", action="append", default=[])
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--json", help="write results and hashes here")
    ap.add_argument("--against", help="earlier --json: verify every stream hash matches")
    a = ap.parse_args()

    cfg = {}
    if a.config:
        cfg, _ = load_pack_config(a.config)
    if a.model:
        cfg["model"] = a.model
    if a.engram:
        cfg["engram"] = a.engram
    if a.stream_ngram:
        cfg["stream_ngram"] = True
    if a.dspark:
        cfg = with_drafter(cfg, a.dspark)
    if a.picks:
        cfg["picks"] = a.picks
    if not cfg.get("model"):
        ap.error("--model or --config is required")
    has_drafter = bool(cfg.get("drafter"))

    counts = [int(x) for x in a.streams.split(",")]
    modes = a.modes.split(",") if a.modes else ["plain"] + (["drafted"] if has_drafter else [])
    bad = [m for m in modes if m not in ("plain", "drafted")]
    if bad or not modes:
        print(f"--modes: plain and/or drafted, not {a.modes!r}", file=sys.stderr)
        return 2
    if "drafted" in modes and not has_drafter:
        print("--modes drafted needs --dspark / --drafter (or a pack config with drafter)", file=sys.stderr)
        return 2
    ids = read_ids(os.path.join(a.prompts, "calib16k.txt"))
    if not ids or a.prompt_len <= 0:
        print("prompts file is empty or --prompt-len <= 0", file=sys.stderr)
        return 2
    max_n = max(counts)
    prompts = []
    for i in range(max_n):
        off = (i * a.stride) % len(ids)
        prompts.append([ids[(off + k) % len(ids)] for k in range(a.prompt_len)])

    env = dict(os.environ)
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v

    print(f"streams {a.streams}, modes {','.join(modes)}: prompt_len {a.prompt_len}, decode {a.decode}, "
          f"budget {a.budget}, ctx {a.ctx}", flush=True)
    runs, ok = [], True
    for mode in modes:
        for n in counts:
            args = (pack_serve_args(cfg, include_drafter=(mode == "drafted"))
                    + ["--budget", a.budget, "--max-tokens", a.max_tokens, "--max-context", str(a.ctx),
                       "--parallel", str(n), "--no-slots"]
                    + a.osmos_flag)
            res = run_one(a.exe, args, env, prompts[:n], a.decode, 1 if mode == "drafted" else 0)
            res["mode"] = mode
            runs.append(res)
            ok &= not res["errors"] and len(res["turns"]) == n
            acc_s = f"  acc={res['accepted']}/{res['drafted']} ({100 * res['accept']:.1f}%)" if res["accept"] is not None else ""
            print(f"  {mode:7s} S={n}: steady {res['steady']:6.1f} tok/s  clean {res['clean']:6.1f} tok/s  "
                  f"({res.get('steady_tokens', 0)}/{res.get('clean_tokens', 0)}/{res.get('tokens', 0)} tok "
                  f"in {res['steady_dur']:.2f}s/{res['dur']:.2f}s){acc_s}", flush=True)
            for e in res["errors"]:
                print(f"    ERR {e}", flush=True)

    seen, diff = {}, []
    for res in runs:
        for t in res["turns"]:
            key = str(t["stream"])
            if seen.setdefault(key, (t["hash"], res["mode"], res["streams"]))[0] != t["hash"]:
                h, m, c = seen[key]
                diff.append(f"stream {key}: {t['hash']} at {res['mode']} S={res['streams']}, {h} at {m} S={c}")
    if a.against:
        with open(a.against, encoding="utf-8") as f:
            old = json.load(f).get("hashes", {})
        for key in sorted(set(seen) | set(old)):
            if key not in old:
                diff.append(f"stream {key}: missing in {a.against}")
            elif key not in seen:
                diff.append(f"stream {key}: missing in current run")
            elif old[key] != seen[key][0]:
                diff.append(f"stream {key}: {seen[key][0]}, {old[key]} in {a.against}")
    if not seen:
        diff.append("no stream answered: nothing was checked")
    for d in diff:
        print(f"  DIFFERENT {d}", flush=True)

    for metric, label in (("steady", "steady S-stream decode tok/s [t0, min(last_t)]"),
                          ("clean", "clean post-prefill decode tok/s [t0, max(last_t)]")):
        print(f"\nscaling ({label}; x first stream count):")
        for mode in modes:
            base = next((r[metric] for r in runs if r["mode"] == mode and r["streams"] == counts[0]), 0.0)
            print(f"  {mode:8s} " + "  ".join(
                f"{r['streams']}: {r[metric]:6.1f} ({r[metric] / base if base else 0.0:.2f}x)"
                for r in runs if r["mode"] == mode))

    if a.json and seen:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"hashes": {k: v[0] for k, v in seen.items()}, "runs": runs}, f, indent=1)
    ok &= not diff
    print("\nevery stream answered, every answer bit-exact" if ok else "\nFAILED: error or hash diff above", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
