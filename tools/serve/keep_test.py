#!/usr/bin/env python3
"""tools/serve/keep_test.py - --keep (0.26.0: a pruned build, DeepSeek's) through osmos-serve.

  --keep 0 | -3 | 2.5 | x | auto | 2^32  refused before any model is read: a whole count of experts a layer
  --keep 288 without --picks             refused before any model is read: the experts ranked by nothing
  --keep 288 (a DeepSeek pack's picks)    ready; its NOTE says 288 a layer kept; a GEN answers
  --keep 385 | 5                          refused before a build is sized: the model's 6 to 384 a layer

    python3 tools/serve/keep_test.py [--config <osmos.json> | --model <first shard> --picks <file>]
        [--exe bin/osmos-serve]

without --model/--config the CLI refusals alone. exit 0: every check passed; 1: a check failed; 2: bad arguments.
"""
import argparse
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drive import (  # noqa: E402
    Checker,
    Engine,
    drop_flag,
    install_signal_cleanup,
    load_pack_config,
    override_flag,
    pack_serve_args,
)


def refused(exe, args, *substrings):
    """a start that never reads a model: its exit and its stderr"""
    p = subprocess.run([exe, *args], capture_output=True, text=True, timeout=60)
    ok = p.returncode != 0 and all(s in p.stderr for s in substrings)
    return ok, p.stderr.strip().splitlines()[-1:] if p.stderr else []


def kept(notes):
    m = [re.search(r"keep: (\d+) of (\d+) experts a layer", n) for n in notes]
    m = [x for x in m if x]
    return (int(m[-1].group(1)), int(m[-1].group(2))) if m else None


def main():
    install_signal_cleanup()
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="bin/osmos-serve")
    ap.add_argument("--config", help="osmos.json (or pack dir) supplying DeepSeek model & picks")
    ap.add_argument("--model")
    ap.add_argument("--picks")
    ap.add_argument("--osmos-flag", action="append", default=[], help="extra osmos-serve flag (repeatable)")
    a = ap.parse_args()

    chk = Checker("keep_test")
    for v in ["0", "-3", "2.5", "x", "auto", "4294967296"]:
        ok, last = refused(a.exe, ["--model", "/nonexistent.gguf", "--keep", v], "--keep", "whole count")
        chk.check(f"--keep {v} refused before a model is read {last}", ok)
    ok, last = refused(a.exe, ["--model", "/nonexistent.gguf", "--keep", "288"], "--keep requires --picks")
    chk.check(f"--keep without --picks refused before a model is read {last}", ok)

    model_args = []
    if a.config:
        cfg, _ = load_pack_config(a.config)
        model_args = drop_flag(pack_serve_args(cfg, include_drafter=False), "--keep")
    if a.model:
        model_args = override_flag(model_args, "--model", a.model)
    if a.picks:
        model_args = override_flag(model_args, "--picks", a.picks)

    if "--model" not in model_args:
        return chk.exit_code("ok")
    if "--picks" not in model_args:
        print("keep_test: --picks is required when --model is given", file=sys.stderr)
        return 2

    base = model_args + ["--max-context", "8192", "--no-slots", "--no-fit-hint"] + a.osmos_flag
    with Engine(a.exe, base + ["--keep", "288"]) as e:
        k = kept(e.notes)
        chk.check(f"--keep 288: ready, its NOTE {k}", k is not None and k[0] == 288 and k[1] > 288)
        r = e.gen([0] + list(range(1000, 1064)), 8)
        chk.check(f"--keep 288: a GEN answers ({len(r.get('tokens', []))} tokens)",
                  "err" not in r and len(r["tokens"]) == 8)
    for v in ["385", "5"]:  # the model's bounds (its facts): refused before any build is sized
        ok, last = refused(a.exe, base + ["--keep", v], "a layer keeps 6 to 384")
        chk.check(f"--keep {v} refused before sizing, the model's bounds said {last}",
                  ok and bool(last) and "does not fit" not in last[0])
    return chk.exit_code("ok")


if __name__ == "__main__":
    sys.exit(main())
