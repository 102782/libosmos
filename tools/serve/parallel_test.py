#!/usr/bin/env python3
"""tools/serve/parallel_test.py - several conversations at once (`--parallel N`; maya #587's parallel_test.py, ported):
each answers the bits it answers alone, a STOP ends one alone, a conversation stays in its lane, a short question is
answered while a long prompt is read.

    python3 tools/serve/parallel_test.py (--config <osmos.json> | --model <first shard>) [--picks <file>]
        [--drafter <path|inline>] [--exe bin/osmos-serve] [--lanes 4]

  alone     the reference: four prompts (real text, different from their second token), one at a time, --parallel 1
  together  --parallel <lanes>: the four sent at once - each answer's token hash the one it got alone
  drafted   (--dspark/--drafter) the four at once all drafting, then two drafting and two greedy: each answer the greedy
            one alone (a verify's accepted tokens are greedy's), the drafts cut to keep a round a decode step
  stop      --parallel 2: two at once, the first STOPped after a few tokens: its DONE `cancel`, fewer tokens; the
            other's answer whole and its own
  slots     --parallel 2, slots kept: A and B at once, then A's next turn - it reuses A from its lane
  reading   --parallel 2: a long prompt, then a short one: the short one read in one piece ahead of the long one's
            next and answering between its pieces - tokens of it before the long read's last piece
exit 0: every check passed; 1: a check failed; 2: the engine did not start or bad arguments.
"""
import argparse
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drive import (  # noqa: E402
    Checker,
    Multi,
    hash_tokens,
    install_signal_cleanup,
    load_pack_config,
    override_flag,
    pack_serve_args,
    read_ids,
)

NEW = 48


def main():
    install_signal_cleanup()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="osmos.json (or pack dir) supplying model/drafter/flags")
    ap.add_argument("--model")
    ap.add_argument("--picks")
    ap.add_argument("--dspark", "--drafter", dest="dspark")
    ap.add_argument("--exe", default="bin/osmos-serve")
    ap.add_argument("--prompts", default=os.path.expanduser("~/bench/osmos-prompts"))
    ap.add_argument("--budget", default="auto")
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--osmos-flag", action="append", default=[], help="extra osmos-serve flag (repeatable)")
    a = ap.parse_args()

    model_args = []
    has_drafter = bool(a.dspark)
    if a.config:
        cfg, _ = load_pack_config(a.config)
        model_args = pack_serve_args(cfg, include_drafter=True)
        has_drafter = has_drafter or bool(cfg.get("drafter"))
    if a.model:
        model_args = override_flag(model_args, "--model", a.model)
    if a.picks:
        model_args = override_flag(model_args, "--picks", a.picks)
    if a.dspark:
        model_args = override_flag(model_args, "--dspark", a.dspark)
    if "--model" not in model_args:
        print("parallel_test: --model or --config with 'model' is required", file=sys.stderr)
        return 2

    chk = Checker("parallel_test")
    calib, gpl = read_ids(f"{a.prompts}/calib16k.txt"), read_ids(f"{a.prompts}/p8192.txt")
    prompts = [calib[0:1500], gpl[0:1200], calib[4000:5800], calib[9000:9900]]
    base = model_args + ["--budget", a.budget, "--max-tokens", "2048", "--max-context", "65536",
                         "--no-fit-hint"] + a.osmos_flag
    env = dict(os.environ)

    with tempfile.TemporaryDirectory(prefix="osmos-par-") as tmp:
        off = ["--no-slots", "--slot-dir", f"{tmp}/none"]

        print("alone: four prompts one at a time, --parallel 1", flush=True)
        with Multi(a.exe, base + ["--parallel", "1"] + off, env) as e:
            alone = []
            for i, p in enumerate(prompts):
                e.send(i, p, NEW)
                alone.append(e.wait(i))
        ref = [hash_tokens(r["tokens"]) for r in alone]
        print("        " + ", ".join(f"{len(p)} tok {h:016x}" for p, h in zip(prompts, ref)), flush=True)

        print(f"together: the four at once, --parallel {a.lanes}", flush=True)
        with Multi(a.exe, base + ["--parallel", str(a.lanes)] + off, env) as e:
            t0 = time.monotonic()
            e.send_many([(i, p, NEW, 0) for i, p in enumerate(prompts)])
            got = [e.wait(i) for i in range(len(prompts))]
            wall = time.monotonic() - t0
        same = ["err" not in r and hash_tokens(r["tokens"]) == h for r, h in zip(got, ref)]
        chk.check(f"together: every answer the one it got alone ({sum(same)} of {len(same)}; all in {wall:.1f} s "
                  f"against {sum(r['s'] for r in alone):.1f} one at a time)", all(same))

        if has_drafter:
            for name, specs in (("all drafting", [1, 1, 1, 1]), ("two drafting, two greedy", [1, 0, 1, 0])):
                print(f"drafted, {name}: the four at once, --parallel {a.lanes}", flush=True)
                with Multi(a.exe, base + ["--parallel", str(a.lanes)] + off, env) as e:
                    t0 = time.monotonic()
                    e.send_many([(i, p, NEW, specs[i]) for i, p in enumerate(prompts)])
                    got = [e.wait(i) for i in range(len(prompts))]
                    wall = time.monotonic() - t0
                same = ["err" not in r and hash_tokens(r["tokens"]) == h for r, h in zip(got, ref)]
                acc = sum(r.get("accepted", 0) for r in got if "done" in r)
                dr = sum(r.get("drafted", 0) for r in got if "done" in r)
                chk.check(f"drafted, {name}: every answer the greedy one alone ({sum(same)} of {len(same)}; {acc} of "
                          f"{dr} drafts accepted; all in {wall:.1f} s)", all(same))

        print("stop: two at once, the first stopped after a few tokens, --parallel 2", flush=True)
        with Multi(a.exe, base + ["--parallel", "2"] + off, env) as e:
            e.send_many([(0, prompts[0], NEW, 0), (1, prompts[1], NEW, 0)])
            e.wait(0, until=lambda r: len(r["tokens"]) >= 5 or "done" in r or "err" in r)
            e.stop(0)
            r0, r1 = e.wait(0), e.wait(1)
        chk.check(f"stop: the stopped one `{r0.get('finish')}` after {len(r0['tokens'])} tokens",
                  r0.get("finish") == "cancel" and len(r0["tokens"]) < NEW)
        chk.check("stop: the other's answer whole, its own",
                  "err" not in r1 and hash_tokens(r1["tokens"]) == ref[1])

        print("slots: A and B at once, then A's next turn, --parallel 2, slots kept", flush=True)
        with Multi(a.exe, base + ["--parallel", "2", "--slot-dir", f"{tmp}/s"], env) as e:
            e.send_many([(0, prompts[0], NEW, 0), (1, prompts[1], NEW, 0)])
            ra, rb = e.wait(0), e.wait(1)
            turn = prompts[0] + ra["tokens"] + gpl[3000:3040]
            e.send(2, turn, NEW)
            rt = e.wait(2)
            apart = any(n.startswith("NOTE reads apart") for n in e.notes)
        held = len(prompts[0]) - 1 if apart else len(prompts[0]) + len(ra["tokens"]) - 1
        chk.check(f"slots: A's next turn reuses A from its lane ({rt.get('reused')} of {held})",
                  "err" not in rt and rt.get("reused") == held)

        print("reading: a long prompt, then a short one, --parallel 2", flush=True)
        long_p = calib + gpl  # ~24K tokens of text
        with Multi(a.exe, base + ["--parallel", "2"] + off, env) as e:
            e.send(0, long_p, 8)
            e.wait(0, until=lambda r: len(r["pp"]) >= 1 or "done" in r or "err" in r)
            e.send(1, prompts[3], 16)
            rs = e.wait(1)
            rl = e.wait(0)
            with e.cv:
                pp_times = [t for t, kind, rid in e.log if kind == "PP" and rid == 0]
                read_end = max(pp_times) if pp_times else 0.0
                early = sum(1 for t, kind, rid in e.log if kind == "T" and rid == 1 and t < read_end)
        chk.check(f"reading: the short one answered while the long one ({len(long_p)} tok, {len(rl['pp'])} pieces) "
                  f"was read - {early} of its 16 tokens before the read's last piece",
                  bool(pp_times) and early >= 1)
        chk.check("reading: the short one's answer its own",
                  "err" not in rs and hash_tokens(rs["tokens"]) == hash_tokens(alone[3]["tokens"][:16]))

    return chk.exit_code()


if __name__ == "__main__":
    sys.exit(main())
