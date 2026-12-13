#!/usr/bin/env python3
"""tools/serve/answer_test.py - the answer rule (--answer-after; osmos/text/answer.h) on a real model: a turn that
closed its reasoning does not end before its answer has begun (Qwen3.8 at small talk, 2026-11-08: </think>, then
the end of turn, every one of rig's retries the same).

the failure made on purpose - a close token C, and the token the model says after it (E) made an end (--eos E):

  first  C the prompt's last (</think>): the rule at the pick after the prompt
  mid    C a token of the free answer, a few in: the rule at a decode step's pick - a plain step's, a drafted
         round's verify, a --parallel round's

each: bare (--eos E alone) ends the turn at E; with --answer-after C it goes on, E never there, and every path -
one conversation plain and drafted, --parallel 2 plain and drafted at once - the same tokens.

    python3 tools/serve/answer_test.py (--config <osmos.json> | --model <first shard>) --ids <ids file>
        [--drafter <drafter>] [--exe bin/osmos-serve]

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

PROMPT = 200   # real text's first tokens
ANSWER = 16    # the free answer: room for C a few tokens in, then the rule's tokens past it
FIRST_C = 3    # C's earliest place in the free answer: past the prompt's pick, inside decode steps


def pick(r):
    return r["tokens"], r.get("finish", r.get("err"))


def paths(exe, base, prompt, has_drafter):
    """the answer of every path under the args: [(name, tokens, finish)]"""
    out = []
    with Engine(exe, base) as e:
        out.append(("plain", *pick(e.gen(prompt, ANSWER, spec=0))))
        if has_drafter:
            out.append(("drafted", *pick(e.gen(prompt, ANSWER, spec=1))))
    with Multi(exe, base + ["--parallel", "2"]) as m:
        items = [(1, prompt, ANSWER, 0)]
        if has_drafter:
            items.append((2, prompt, ANSWER, 1))
        m.send_many(items)
        out.append(("parallel plain", *pick(m.wait(1))))
        if has_drafter:
            out.append(("parallel drafted", *pick(m.wait(2))))
    return out


def scenario(chk, name, exe, base, prompt, c, e, before, has_drafter):
    """C's place: `before` the free answer's tokens up to and with C; E the token after"""
    print(f"[answer_test] {name}: C {c}, E {e}, {len(before)} tokens before E", flush=True)
    for p, toks, fin in paths(exe, base + ["--eos", str(e)], prompt, has_drafter):
        chk.check(f"{name} bare {p}: ends at E ({len(toks)} tokens, {fin})", toks == before + [e] and fin == "stop")
    got = paths(exe, base + ["--eos", str(e), "--answer-after", f"#{c}"], prompt, has_drafter)
    ref = got[0][1]
    # the answer begins past C - E not its next token; past that a word, the turn may end at E as any turn may
    chk.check(f"{name} rule: goes on past C ({len(ref)} tokens), E not after it",
              len(ref) > len(before) and ref[:len(before)] == before and ref[len(before)] != e)
    for p, toks, _fin in got[1:]:
        chk.check(f"{name} rule {p}: the plain answer's tokens", toks == ref)


def main():
    install_signal_cleanup()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="osmos.json (or pack dir) supplying model/drafter/flags")
    ap.add_argument("--model")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--dspark", "--drafter", dest="dspark")
    ap.add_argument("--exe", default="bin/osmos-serve")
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
    if a.dspark:
        model_args = override_flag(model_args, "--dspark", a.dspark)
    if "--model" not in model_args:
        print("answer_test: --model or --config with 'model' is required", file=sys.stderr)
        return 2

    chk = Checker("answer_test")
    base = model_args + ["--max-context", "4096", "--no-slots", "--no-fit-hint"] + a.osmos_flag

    with Engine(a.exe, base + ["--answer-after", "</think>"]) as probe:
        end = next((int(n.split()[-1]) for n in probe.notes if n.startswith("NOTE answer-after")), None)
        if end is None:
            print("osmos-serve printed no 'NOTE answer-after <id>'", file=sys.stderr)
            return 2
        text = read_ids(a.ids)[:PROMPT]
        closed = text + [end]
        r_first = probe.gen(closed, 1)
        r_free = probe.gen(text, ANSWER)
    if "err" in r_first or not r_first["tokens"] or "err" in r_free or len(r_free["tokens"]) < FIRST_C + 3:
        print(f"answer_test: probe failed (first={r_first}, free={r_free})", file=sys.stderr)
        return 2
    first = r_first["tokens"][0]
    free = r_free["tokens"]

    scenario(chk, "first", a.exe, base, closed, end, first, [], has_drafter)
    # mid: C at j (>= FIRST_C), E = free[j + 1] not said before it - bare's answer then ends exactly there; C not
    # the prompt's last token, so the rule has nothing to do before it
    j = next((j for j in range(FIRST_C, len(free) - 2) if free[j + 1] not in free[:j + 1] and free[j] != text[-1]),
             None)
    if j is None:
        print("no place for C in the free answer", file=sys.stderr)
        return 2
    scenario(chk, "mid", a.exe, base, text, free[j], free[j + 1], free[:j + 1], has_drafter)
    return chk.exit_code("ok")


if __name__ == "__main__":
    sys.exit(main())
