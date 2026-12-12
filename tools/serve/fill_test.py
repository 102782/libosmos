#!/usr/bin/env python3
"""tools/serve/fill_test.py - --fill on a real streaming MoE model: the RAM osmos-serve keeps free, through the engine
to the sizing (osmos/run/fit.h's fit_room) and the saved conversations' room.

NOTE: --fill auto-sizing applies to streaming MoE families (models where osmos_facts().streams is true, e.g. DS4/Q4X).

  --fill 4     ready; its sizing NOTE and its slots NOTE each keep 4.00 GiB free, and the budget 3 GiB or more past
               the default's (8 GiB kept free: one more start, the default's NOTE 8.00)
  --fill 1000  more than any machine can keep free: refused, loud - not started, why and the levers said (0.16.0:
               the ledger never takes the RAM --fill keeps; before, it started on the smallest build anyway)

    python3 tools/serve/fill_test.py (--config <osmos.json> | --model <first shard>) [--picks <file>]
        [--exe bin/osmos-serve]

exit 0: every check passed; 1: a check failed; 2: the engine did not start or bad arguments.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drive import (  # noqa: E402
    Checker,
    Engine,
    install_signal_cleanup,
    load_pack_config,
    override_flag,
    pack_serve_args,
)


def start(exe, base_args, slot_dir, fill):
    """a start with --fill (None: the default): its budget and its NOTE lines"""
    args = base_args + ["--max-context", "65536", "--no-guess", "--no-fit-hint", "--slot-dir", slot_dir]
    if fill is not None:
        args += ["--fill", str(fill)]
    with Engine(exe, args) as e:
        notes = list(e.notes)
    sized = [n for n in notes if "the budget sized to this GPU" in n]
    budget = float(re.search(r"GPU: ([\d.]+) GiB", sized[-1]).group(1)) if sized else None
    return budget, notes


def main():
    install_signal_cleanup()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="osmos.json (or pack dir) supplying model/picks/flags")
    ap.add_argument("--model")
    ap.add_argument("--picks")
    ap.add_argument("--exe", default=os.path.join(os.path.dirname(__file__), "..", "..", "bin", "osmos-serve"))
    ap.add_argument("--osmos-flag", action="append", default=[], help="extra osmos-serve flag (repeatable)")
    a = ap.parse_args()

    model_args = []
    if a.config:
        cfg, _ = load_pack_config(a.config)
        model_args = pack_serve_args(cfg, include_drafter=False)
    if a.model:
        model_args = override_flag(model_args, "--model", a.model)
    if a.picks:
        model_args = override_flag(model_args, "--picks", a.picks)
    if "--model" not in model_args:
        print("fill_test: --model or --config with 'model' is required", file=sys.stderr)
        return 2
    base_args = model_args + a.osmos_flag

    chk = Checker("fill_test")
    print("[fill_test] start", flush=True)

    with tempfile.TemporaryDirectory(prefix="osmos-fill-") as tmp:
        b8, n8 = start(a.exe, base_args, f"{tmp}/slots8", None)
        b4, n4 = start(a.exe, base_args, f"{tmp}/slots4", 4)
        print(f"  budgets: {b8} GiB (8 kept free), {b4} GiB (--fill 4)", flush=True)
        chk.check("the default keeps 8.00 GiB free", any("8.00 GiB of RAM kept free" in n for n in n8))
        chk.check("--fill 4 keeps 4.00 GiB free in its sizing", any("4.00 GiB of RAM kept free" in n for n in n4))
        chk.check("--fill 4's slots keep 4 free", any(n.startswith("NOTE slots:") and "4 kept free" in n for n in n4))
        # 4 GiB more room: the budget up by it, but for the sizing's steps (~0.93 GiB on this box: fit.h)
        chk.check("--fill 4's budget 3 GiB or more past the default's",
                  b4 is not None and b8 is not None and b4 >= b8 + 3)

        args = base_args + ["--max-context", "65536", "--no-guess", "--no-fit-hint",
                            "--slot-dir", f"{tmp}/slots1000", "--fill", "1000", "--serve"]
        r = subprocess.run([a.exe, *args], input="QUIT\n", capture_output=True, text=True, timeout=1800)
        said = r.stdout + r.stderr
        print(f"  --fill 1000: exit {r.returncode}", flush=True)
        chk.check("--fill 1000: not started", r.returncode != 0 and "READY" not in r.stdout)
        chk.check("--fill 1000: the build ledger's refusal, the RAM kept named",
                  "refused by the ledger" in said and "1000.0 GiB kept" in said)
        chk.check("--fill 1000: the levers said", "a smaller --fill" in said and "--max-context)" in said)

    return chk.exit_code("ok")


if __name__ == "__main__":
    sys.exit(main())
