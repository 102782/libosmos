#!/usr/bin/env python3
"""WIN-13.6(WP5): ストリーミング TTFT とトークン間隔の p50/p99（L-1/L-2 の前後比較用、AC#3）。
先生の PowerShell で（gufo を閉じてから。A/B 一括は wp5-ttft-ab.sh）:
  & "C:\\Program Files\\Git\\bin\\bash.exe" -lc "cd ~/ghq/github.com/102782/libosmos && bash tools/win/wp5-ttft.sh"
起動済みサーバへ打つだけも可: BASE_URL=http://127.0.0.1:8091/v1 python3 tools/win/wp5-ttft.py
"""
import http.client, json, os, statistics, subprocess, sys, time, urllib.parse

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
PORT = os.environ.get("PORT", "8092")
CFG = os.environ.get("CFG", "C:/models/osmos/muse-glimmer-1.5/osmos.json")
MODEL = os.environ.get("MODEL", "osmos-muse-glimmer-1.5")
CTX, TOKS, ROUNDS = os.environ.get("CTX", "32768"), int(os.environ.get("TOKS", "64")), int(os.environ.get("ROUNDS", "10"))
BASE = os.environ.get("BASE_URL", f"http://127.0.0.1:{PORT}/v1")


def post_stream(path, body):
    """returns (ttft_s, [chunk gap times s]) reading SSE line by line; counts deltas with content."""
    u = urllib.parse.urlparse(path)
    conn = http.client.HTTPConnection(u.netloc, timeout=300)
    conn.request("POST", u.path, json.dumps(body), {"Content-Type": "application/json"})
    r = conn.getresponse()
    assert r.status == 200, r.status
    t0 = time.perf_counter()
    stamps = []
    while True:
        line = r.readline()
        if not line:
            break
        if not line.startswith(b"data: ") or line.rstrip() == b"data: [DONE]":
            continue
        if json.loads(line[6:]).get("choices", [{}])[0].get("delta", {}).get("content"):
            stamps.append(time.perf_counter())
    conn.close()
    return stamps[0] - t0, [b - a for a, b in zip(stamps, stamps[1:])], len(stamps)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def main():
    proc = None
    if not os.environ.get("BASE_URL"):
        proc = subprocess.Popen([os.path.join(ROOT, "bin", "osmos-api.exe"), "--config", CFG,
                                 "--engine", os.path.join(ROOT, "bin", "osmos-serve.exe"),
                                 "--port", PORT, "--ctx", CTX])
        for _ in range(300):
            time.sleep(2)
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).status == 200:
                    break
            except Exception:
                if proc.poll() is not None:
                    sys.exit(f"server died rc={proc.returncode}")
        else:
            sys.exit("TIMEOUT waiting health")
    body = {"model": MODEL, "messages": [{"role": "user", "content": "Write a Python function that merges two sorted lists."}],
            "max_tokens": 8, "temperature": 0}
    post_stream(BASE + "/chat/completions", body)  # warmup
    ttfts, gaps_all = [], []
    for r in range(ROUNDS):
        body["max_tokens"] = TOKS
        ttft, gaps, n = post_stream(BASE + "/chat/completions", body)
        ttfts.append(ttft)
        gaps_all += gaps
        print(f"round {r+1}: ttft={ttft*1000:.1f}ms chunks={n} gap_p50={pct(gaps,0.5)*1000:.1f}ms gap_p99={pct(gaps,0.99)*1000:.1f}ms", flush=True)
    print(f"SUMMARY: ttft_p50={pct(ttfts,0.5)*1000:.1f}ms ttft_p99={pct(ttfts,0.99)*1000:.1f}ms "
          f"gap_p50={pct(gaps_all,0.5)*1000:.2f}ms gap_p99={pct(gaps_all,0.99)*1000:.2f}ms "
          f"gap_mean={statistics.mean(gaps_all)*1000:.2f}ms n={len(gaps_all)}")
    if proc:
        proc.terminate()


if __name__ == "__main__":
    import urllib.request  # noqa: E402 (main 内でしか使わない)
    main()
