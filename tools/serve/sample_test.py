#!/usr/bin/env python3
"""tools/serve/sample_test.py - sampling (0.14.0: GEN temp= top_p= seed=) on a real model: a token at position t is
drawn from its row with the uniform of (seed, t) alone, a draft accepted only where it is the token the row draws -
so a drafted answer is the plain one, token for token, at any seed (osmos-serve's one guarantee, kept sampled).

  drafted    a sampled answer plain and drafted the same (temperature 1, top_p 1 and 0.9; top_p 0.95 with top_k 20),
             the drafts mostly taken
  parallel   --parallel 2, one plain and one drafted at once: the one conversation's tokens
  seeds      the same seed the same tokens again; another seed other tokens; temp=0 the greedy answer exactly
  refused    a temperature or top_p out of range: ERR

    python3 tools/serve/sample_test.py (--config <osmos.json> | --model <first shard> --drafter <drafter>)
        --ids <ids file> [--exe bin/osmos-serve] [-- <more osmos-serve args>]

exit 0: every check passed; 1: a check failed; 2: the engine did not start or bad arguments.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drive import (  # noqa: E402
    Checker,
    Engine,
    Multi,
    install_signal_cleanup,
    load_pack_config,
    override_flag,
    pack_serve_args,
    read_ids,
)

PROMPT = 400
ANSWER = 160


def keys(temp, top_p, seed, top_k=0, min_p=0):
    return (
        f" temp={temp} top_p={top_p} seed={seed}"
        + (f" top_k={top_k}" if top_k else "")
        + (f" min_p={min_p}" if min_p else "")
    )


def main():
    install_signal_cleanup()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="osmos.json (or pack dir) supplying model/drafter/flags")
    ap.add_argument("--model")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--dspark", "--drafter", dest="dspark")
    ap.add_argument("--exe", default="bin/osmos-serve")
    ap.add_argument("--osmos-flag", action="append", default=[], help="extra osmos-serve flag (repeatable)")
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    rest = a.rest[1:] if a.rest[:1] == ["--"] else a.rest

    model_args = []
    if a.config:
        cfg, _ = load_pack_config(a.config)
        model_args = pack_serve_args(cfg, include_drafter=True)
    if a.model:
        model_args = override_flag(model_args, "--model", a.model)
    if a.dspark:
        model_args = override_flag(model_args, "--dspark", a.dspark)
    if "--model" not in model_args or "--dspark" not in model_args:
        print("sample_test: both model and drafter (--model/--drafter or --config) are required", file=sys.stderr)
        return 2

    chk = Checker("sample_test")
    base = model_args + ["--max-context", "8192", "--no-slots", "--no-fit-hint"] + a.osmos_flag + rest
    prompt = read_ids(a.ids)[:PROMPT]
    env = dict(os.environ)

    with Engine(a.exe, base, env=env) as e:
        r_greedy = e.gen(prompt, ANSWER, spec=0)
        chk.check("greedy baseline answered cleanly", "err" not in r_greedy and len(r_greedy["tokens"]) > 0)
        greedy = r_greedy["tokens"]
        for top_p, top_k, min_p in ((1, 0, 0), (0.9, 0, 0), (0.95, 20, 0), (1, 0, 0.005)):
            k = keys(1.0, top_p, 1017, top_k, min_p)
            plain = e.gen(prompt, ANSWER, spec=0, extra=k)
            drafted = e.gen(prompt, ANSWER, spec=1, extra=k)
            for r in (plain, drafted):
                if "err" in r:
                    print(f"  {r['err']}", flush=True)
            acc, dr = drafted.get("accepted", 0), drafted.get("drafted", 0)
            what = (
                f"temperature 1, top_p {top_p}"
                + (f", top_k {top_k}" if top_k else "")
                + (f", min_p {min_p}" if min_p else "")
            )
            chk.check(f"{what}: drafted == plain ({len(plain['tokens'])} tokens; drafts {acc} of {dr} taken)",
                      "err" not in plain and "err" not in drafted and
                      plain["tokens"] == drafted["tokens"] and len(plain["tokens"]) > 0)
            chk.check(f"{what}: the drafts mostly right under sampling (> 25%)", bool(dr) and acc / dr > 0.25)
            chk.check(f"{what}: not the greedy answer", plain["tokens"] != greedy)
        k = keys(1.0, 1, 1017)
        again = e.gen(prompt, ANSWER, spec=1, extra=k)["tokens"]
        first = e.gen(prompt, ANSWER, spec=0, extra=k)["tokens"]
        other = e.gen(prompt, ANSWER, spec=0, extra=keys(1.0, 1, 1018))["tokens"]
        chk.check("the same seed: the same tokens again", again == first)
        chk.check("another seed: other tokens", other != first)
        chk.check("temp=0: the greedy answer exactly",
                  e.gen(prompt, ANSWER, spec=1, extra=keys(0, 1, 5))["tokens"] == greedy)
        chk.check("temp=1 top_k=1: the greedy answer (the one most likely token kept: top_k reaches the draw)",
                  e.gen(prompt, ANSWER, spec=1, extra=keys(1.0, 1, 5, 1))["tokens"] == greedy)
        chk.check("temp=1 min_p=1: the greedy answer (min_p=1 keeps only max-probability tokens)",
                  e.gen(prompt, ANSWER, spec=1, extra=keys(1.0, 1, 5, 0, 1))["tokens"] == greedy)
        for bad in (keys(-1, 1, 1), keys(1, 0, 1), keys(1, 1.5, 1), keys(1, 1, 1, 0, -0.1), keys(1, 1, 1, 0, 1.5)):
            chk.check(f"refused:{bad}", "err" in e.gen(prompt, 4, spec=0, extra=bad))

    with Multi(a.exe, base + ["--parallel", "2"], env=env) as m:
        m.send_many([(1, prompt, ANSWER, 0, k), (2, prompt, ANSWER, 1, k)])
        r1, r2 = m.wait(1), m.wait(2)
    chk.check("--parallel 2, plain and drafted at once: the one conversation's tokens",
              "err" not in r1 and "err" not in r2 and r1["tokens"] == first and r2["tokens"] == first)

    return chk.exit_code()


if __name__ == "__main__":
    sys.exit(main())
