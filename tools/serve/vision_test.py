#!/usr/bin/env python3
"""tools/serve/vision_test.py - images through osmos-serve (DESIGN.md, "image input"): IMG gives each image (its rows the
image source's: --vision-rows, an encoder's rows kept by each image's hash - or --mmproj, the native encoder, osmos-serve
--vision), GEN's img= places them. over the oracle's cases (oracle/qwen_vision_dump.cpp's ids.txt, images.txt) and the
rows directory oracle/vision_rows.py makes (with --mmproj each image's placeholders as many as its IMG's grid says:
the encoder's size, not the oracle's):

  pieces    each case read whole (--max-tokens 4096) and in pieces of 64 (its images cut): the same greedy tokens
  prefix    a case again after the others (its conversation set aside: a slot, kept by its keys) and again at once
            (held): its prompt reused but its last token, the same tokens; then the same text with another image of the
            same grid (its own hash): reused no further than the image's first row - then the first again, its tokens
  lanes     --parallel 4: two image cases and two text prompts at once - each the tokens it has alone
  identity  (--mmproj) a conversation kept by one encoder (its projector, its --vision-tokens) found again by a restart
            with the same, never by one with another token cap: a slot's image rows its source's
  refusals  an image named but not given, an IMG of an image the source has no rows of (the encoder: bytes not their
            hash's), a GEN whose image rows are not one placeholder, IMG without its rid on a --parallel engine (the
            encoder: a file not an image) - each an ERR, the engine going on

    python3 tools/serve/vision_test.py (--config <osmos.json> | --model <first shard> (--rows <dir> | --mmproj <gguf>))
        --cases <oracle model dir> --images <the cases' images dir> [--exe bin/osmos-serve] [--max-new 24]

exit 0: every check passed; 1: a check failed; 2: the engine did not start or bad arguments.
"""
import argparse
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drive import (  # noqa: E402
    Checker,
    Engine,
    Multi,
    fnv_bytes,
    hash_tokens,
    install_signal_cleanup,
    load_pack_config,
    override_flag,
    pack_serve_args,
    read_ids,
)


def read_file_hash(path):
    with open(path, "rb") as f:
        return fnv_bytes(f.read())


def case(d, images):
    """a case's prompt: its ids, its images' (at, rows, png path, hash) - the png the case file names"""
    ids = read_ids(os.path.join(d, "ids.txt"))
    with open(os.path.join(images, os.path.basename(d) + ".case"), encoding="utf-8") as f:
        names = [line.split()[1] for line in f if line.startswith("image ")]
    imgs = []
    with open(os.path.join(d, "images.txt"), encoding="utf-8") as f:
        for k, line in enumerate(f):
            at, n = (int(x) for x in line.split()[:2])
            png = os.path.join(images, os.path.basename(names[k]))
            imgs.append((at, n, png, read_file_hash(png)))
    return ids, imgs


def give(e, imgs):
    """IMG each image (one engine, no rid): its answer's grid rows"""
    rows = []
    for _at, _n, png, h in imgs:
        f = e.img(h, png).split()
        rows.append(int(f[2]) * int(f[3]) * int(f[4]) if len(f) >= 5 and f[:2] == ["IMG", h] else -1)
    return rows


def regrid(cases, rows):
    """each case's prompt with each image's placeholders as many as rows[png] (its IMG's grid: the encoder's)"""
    out = {}
    for n, (ids, imgs) in cases.items():
        new, at2, last = [], [], 0
        for at, k, png, h in imgs:
            new += ids[last:at]
            at2.append((len(new), rows[png], png, h))
            new += [ids[at]] * rows[png]
            last = at + k
        out[n] = (new + ids[last:], at2)
    return out


def ask(e, ids, imgs, max_new):
    extra = " img=" + ",".join(f"{at}:{h}" for at, _, _, h in imgs) if imgs else ""
    return e.gen(ids, max_new, 0, extra)


def identity(chk, exe, base_model_args, mmproj, extra):
    """a slot's identity its image source's: the same encoder finds a kept conversation again, another token cap none"""
    with tempfile.TemporaryDirectory(prefix="osmos-vision-identity-") as d:
        base = base_model_args + ["--max-context", "4096", "--slot-dir", d, "--slot-min", "16", "--no-fit-hint"] + extra

        def kept(flags):
            with Engine(exe, base + flags) as e:
                m = [re.search(r"slots: (\d+) conversations kept", n) for n in e.notes]
            m = [x for x in m if x]
            return int(m[-1].group(1)) if m else -1

        with Engine(exe, base + ["--vision", mmproj]) as e:
            r = e.gen([0] + list(range(1000, 1063)), 4)
        chk.check(f"identity: a text conversation kept by an encoder's engine ({len(r.get('tokens', []))} tokens)",
                  "err" not in r)
        same, other = kept(["--vision", mmproj]), kept(["--vision", mmproj, "--vision-tokens", "512"])
        chk.check(f"identity: the same encoder finds it again ({same} kept)", same >= 1)
        chk.check(f"identity: another token cap finds none ({other} kept)", other == 0)
        again = kept(["--vision", mmproj])
        chk.check(f"identity: ... and leaves it for the first ({again} kept)", again >= 1)


def main():
    install_signal_cleanup()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="osmos.json (or pack dir) supplying model/vision/flags")
    ap.add_argument("--model")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--rows")
    src.add_argument("--mmproj", help="the native encoder's projector (osmos-serve --vision)")
    ap.add_argument("--cases", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--exe", default="bin/osmos-serve")
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--other", help="another image of the first case's grid (its rows in --rows): the prefix's miss")
    ap.add_argument("--extra", default="", help="space-separated extra osmos-serve flags (legacy)")
    ap.add_argument("--osmos-flag", action="append", default=[], help="extra osmos-serve flag (repeatable)")
    a = ap.parse_args()

    model_args = []
    mmproj, rows_dir = a.mmproj, a.rows
    if a.config:
        cfg, _ = load_pack_config(a.config)
        model_args = pack_serve_args(cfg, include_drafter=False)
        vis = cfg.get("vision") if isinstance(cfg.get("vision"), dict) else {}
        if not mmproj and not rows_dir:
            mmproj = vis.get("mmproj")
            rows_dir = vis.get("rows") if not mmproj else None
    if a.model:
        model_args = override_flag(model_args, "--model", a.model)
    if "--model" not in model_args:
        print("vision_test: --model or --config with 'model' is required", file=sys.stderr)
        return 2
    if not mmproj and not rows_dir:
        print("vision_test: --rows, --mmproj, or --config with vision.mmproj/rows is required", file=sys.stderr)
        return 2

    extra = a.extra.split() + a.osmos_flag
    chk = Checker("vision_test")
    names = sorted(n for n in os.listdir(a.cases) if os.path.exists(os.path.join(a.cases, n, "images.txt")))
    cases = {n: case(os.path.join(a.cases, n), a.images) for n in names}
    cases = {n: c for n, c in cases.items() if c[1]}
    if not cases:
        print("vision_test: no image cases found", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="osmos-vision-slots-") as slots:
        base = model_args + ["--max-context", "16384", "--slot-dir", slots, "--slot-min", "16", "--no-fit-hint"] + \
            (["--vision-rows", rows_dir] if rows_dir else ["--vision", mmproj]) + extra
        if mmproj:
            print("identity: a slot's image source", flush=True)
            identity(chk, a.exe, model_args, mmproj, extra)
            # the encoder's grids: each image given once, its placeholders as many as its rows
            with Engine(a.exe, base) as e:
                grid = {}
                for _n, (_ids, imgs) in cases.items():
                    for (_at, _k, png, _h), r in zip(imgs, give(e, imgs)):
                        grid[png] = r
            chk.check(f"the encoder's grids: {sorted(set(grid.values()))} rows", all(r > 0 for r in grid.values()))
            cases = regrid(cases, grid)

        alone = {}
        picks, texts, text_alone = [], [], []
        print("pieces: each case whole, then in pieces of 64 (its images cut)", flush=True)
        for step in ("4096", "64"):
            with Engine(a.exe, base + ["--max-tokens", step]) as e:
                for n, (ids, imgs) in cases.items():
                    rows = give(e, imgs)
                    chk.check(f"{n} (step {step}): each IMG its grid's rows ({rows})",
                              rows == [r for _, r, _, _ in imgs])
                    r = ask(e, ids, imgs, a.max_new)
                    if "err" in r:
                        chk.check(f"{n} (step {step}): {r['err']}", False)
                        continue
                    if step == "4096":
                        alone[n] = r["tokens"]
                        print(f"    {n}: {len(r['tokens'])} tokens, hash {hash_tokens(r['tokens']):016x}", flush=True)
                    else:
                        chk.check(f"{n}: read in pieces of 64, the tokens read whole", r["tokens"] == alone.get(n))
                if step == "4096":
                    print("prefix: a case again, another image of its grid, the first again", flush=True)
                    n0 = names[0] if names[0] in cases else next(iter(cases))
                    ids, imgs = cases[n0]
                    for how in ("its slot", "held"):
                        give(e, imgs)
                        r = ask(e, ids, imgs, a.max_new)
                        chk.check(f"{n0} again ({how}): reused {r.get('reused')} of {len(ids)} (all but its last), "
                                  f"the same tokens",
                                  r.get("reused") == len(ids) - 1 and r.get("tokens") == alone.get(n0))
                    if a.other:
                        at, rows, _, _ = imgs[0]
                        other = [(at, rows, a.other, read_file_hash(a.other))] + imgs[1:]
                        give(e, other)
                        r = ask(e, ids, other, a.max_new)
                        chk.check(f"{n0} with another image of its grid: reused {r.get('reused')}, no further than "
                                  f"the image's first row ({at})",
                                  "err" not in r and r.get("reused", 1 << 30) <= at)
                        give(e, imgs)
                        r = ask(e, ids, imgs, a.max_new)
                        chk.check(f"{n0} once more: its own tokens", r.get("tokens") == alone.get(n0))
                    print("refusals", flush=True)
                    ids, imgs = cases[n0]
                    r = ask(e, ids, imgs, a.max_new)  # (no IMG first)
                    chk.check(f"an image named but not given: ERR ({r.get('err', '')[:60]})", "err" in r)
                    f = e.img("00000000deadbeef", imgs[0][2])
                    chk.check(f"an image the source has no rows of: ERR ({f[:60]})", f.startswith("ERR"))
                    if mmproj:
                        txt = os.path.join(a.images, n0 + ".case")
                        f = e.img(read_file_hash(txt), txt)
                        chk.check(f"a file not an image: ERR ({f[:70]})", f.startswith("ERR"))
                    give(e, imgs)
                    bad = list(ids)
                    bad[imgs[0][0] + 1] = bad[imgs[0][0] - 1]
                    r = ask(e, bad, imgs, a.max_new)
                    chk.check(f"an image's rows not one placeholder: ERR ({r.get('err', '')[:60]})", "err" in r)
                    r = ask(e, ids[:imgs[0][0]] + [ids[-1]], [], 4)
                    chk.check("the engine goes on: a text prompt answered", "err" not in r and bool(r.get("tokens")))
                    picks = list(cases.items())[:2]  # (the lanes' text prompts alone: one engine at a time on the GPU)
                    texts = [ids[:imgs[0][0]] + [ids[-1]] for _, (ids, imgs) in picks]
                    text_alone = [ask(e, t, [], a.max_new)["tokens"] for t in texts]

        print("lanes: --parallel 4, two image cases and two text prompts at once", flush=True)
        with Multi(a.exe, base + ["--max-tokens", "4096", "--parallel", "4"]) as m:
            for rid, (_n, (_ids, imgs)) in enumerate(picks, start=1):
                for _at, _rows, png, h in imgs:
                    m.send_img(rid, h, png)
                    m.wait_img(rid, h)
            # no rid on a --parallel engine: refused cleanly, engine keeps going
            m.send_img(None, picks[0][1][1][0][3], picks[0][1][1][0][2])
            uerrs = m.wait_unframed_err(1)
            chk.check(f"IMG without rid on --parallel engine: ERR ({uerrs[0][:70]})",
                      uerrs[0].startswith("ERR") and "rid" in uerrs[0])
            for rid, (_n, (ids, imgs)) in enumerate(picks, start=1):
                m.send(rid, ids, a.max_new, 0, " img=" + ",".join(f"{at}:{h}" for at, _, _, h in imgs))
            for k, t in enumerate(texts):
                m.send(10 + k, t, a.max_new)
            for rid, (n, _) in enumerate(picks, start=1):
                r = m.wait(rid)
                chk.check(f"{n} beside three others: its tokens alone", r.get("tokens") == alone.get(n))
            for k in range(len(texts)):
                r = m.wait(10 + k)
                chk.check(f"text {k} beside three others: its tokens alone", r.get("tokens") == text_alone[k])

    return chk.exit_code("all passed")


if __name__ == "__main__":
    sys.exit(main())
