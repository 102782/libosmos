"""a manifest file fetched at its pinned commit (the `hf` CLI: huggingface_hub's) into <models>/.hf/<repo>/ - or a
release asset (osmos's own GitHub release) into <models>/.releases/<tag>/ - then checked: its bytes and SHA-256 the
manifest's before anything uses it. a file there already and right is not fetched again; a wrong one is refused, never
used. a file past HF_CLI_MAX (the hub's 50 GB a file without Xet, which the CLI then refuses - and Xet's own
download holds what it fetched in memory: a 105 GB shard, a 128 GB box) is fetched over HTTPS at the same pinned
revision, resumed from its .part where a run stopped (0.11.0: Hy4-flash's Q4_K_M shards, 105 and 63 GB). one
installer at a time fetches a file: the others wait on its .lock, then find it there and right (two packs sharing a
file installed at once - every DeepSeek pack's Engram - fetch it once, never write one .part twice)."""
import fcntl
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request

import userfiles


class FetchError(Exception):
    pass


RELEASES = "https://github.com/mrsirg97-rgb/libosmos/releases/download"  # osmos's own: the NPU's kernels (0.7.0)
HUB = "https://huggingface.co"
HF_CLI_MAX = 256 << 20      # files > 256 MiB use parallel HTTPS Range directly (avoids hf/Xet stalls & RAM bloat)
PIECE = 1 << 24
PARALLEL_CHUNK = 8 << 20    # 8 MiB per HTTP Range chunk
PARALLEL_MIN = 32 << 20     # use parallel Range streams when remaining bytes >= 32 MiB
PARALLEL_WORKERS = 16       # concurrent Range connections (saturates per-stream CDN caps)
PARALLEL_INFLIGHT = 24      # bounded sliding window (<= 192 MiB buffered while writing sequentially)
PARALLEL_RETRIES = 6
CDN_TTL = 900.0             # refresh redirected signed CDN URLs every 15 min


def cache(models, entry):
    if "release" in entry:
        return os.path.join(models, ".releases", entry["release"])
    return os.path.join(models, ".hf", entry["repo"].replace("/", "--"))


def on_disk(models, entry):
    """the bytes of entry a run already holds in the cache: its whole file (by size - the fetch checks its SHA), else
    a stopped download's .part - the disk check's (0.11.2: a re-run asked for the whole pack again)"""
    p = os.path.join(cache(models, entry), entry["path"])
    if os.path.exists(p) and os.path.getsize(p) == entry["bytes"]:
        return entry["bytes"]
    part = p + ".part"
    n = os.path.getsize(part) if os.path.exists(part) else 0
    return n if n <= entry["bytes"] else 0


def _asset(entry, d, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    url = f"{RELEASES}/{entry['release']}/{entry['path']}"
    print(f"  fetching {url} ({entry['bytes'] / 1e6:.1f} MB)", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(p + ".part", "wb") as f:
            shutil.copyfileobj(r, f)
    except OSError as x:
        raise FetchError(f"{entry['path']}: the download failed ({x})")
    os.replace(p + ".part", p)


def _direct_serial(entry, url, part, have, opener):
    """single-stream HTTPS fetch/resume (used for small files or servers that ignore Range)"""
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    try:
        with (opener or urllib.request.urlopen)(req, timeout=60) as r, open(part, "ab" if have else "wb") as f:
            if have and getattr(r, "status", 206) != 206:   # (the server sent the whole file: start again)
                f.truncate(0)
            while True:
                b = r.read(PIECE)
                if not b:
                    break
                f.write(b)
    except OSError as x:
        raise FetchError(f"{entry['path']}: the download failed ({x}) - run again to resume it")


def _read_exact(r, want):
    buf = bytearray()
    while len(buf) < want:
        b = r.read(min(1 << 20, want - len(buf)))
        if not b:
            break
        buf.extend(b)
    return bytes(buf)


def _direct_parallel(entry, url, part, have, opener):
    """bounded sliding-window parallel HTTP Range fetch with strictly sequential append to .part (zero sparse holes on
    interrupt, bounded RAM, automatic signed-URL refresh, clean fallback when a server ignores Range)"""
    total = entry["bytes"]
    open_fn = opener or urllib.request.urlopen
    first_end = min(have + PARALLEL_CHUNK, total) - 1
    first_want = first_end - have + 1
    # Probe first chunk: verifies 206 Range support and captures any CDN redirect URL
    try:
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-{first_end}"})
        with open_fn(req, timeout=60) as r:
            status = getattr(r, "status", 206)
            if status != 206:
                # Server ignored Range and is streaming the whole file from offset 0
                with open(part, "wb") as f:
                    while True:
                        b = r.read(PIECE)
                        if not b:
                            break
                        f.write(b)
                return
            first_data = _read_exact(r, first_want)
            cdn_init = r.geturl() if hasattr(r, "geturl") else url
    except OSError as x:
        raise FetchError(f"{entry['path']}: the download failed ({x}) - run again to resume it")
    if len(first_data) != first_want:
        raise FetchError(f"{entry['path']}: short read on first chunk ({len(first_data)} of {first_want}) - run again to resume it")

    with open(part, "ab" if have else "wb") as f:
        f.write(first_data)
        written = have + first_want
        if written >= total:
            return

        # Build remaining chunk descriptors [(idx, start, end)]
        chunks = []
        off = written
        while off < total:
            end = min(off + PARALLEL_CHUNK, total) - 1
            chunks.append((len(chunks), off, end))
            off = end + 1

        cdn_lock = threading.Lock()
        cdn_state = [cdn_init or url, time.monotonic()]

        def get_url(force=False):
            with cdn_lock:
                now = time.monotonic()
                if not force and now - cdn_state[1] < CDN_TTL:
                    return cdn_state[0]
                if opener is not None:
                    cdn_state[0], cdn_state[1] = url, now
                    return url
                rq = urllib.request.Request(url, method="HEAD")
                with open_fn(rq, timeout=30) as r:
                    cdn_state[0] = r.geturl() if hasattr(r, "geturl") else url
                    cdn_state[1] = time.monotonic()
                    return cdn_state[0]

        cond = threading.Condition()
        ready = {}
        next_dispatch = [0]
        next_write = [0]
        stop = [False]
        first_err = [None]
        window = max(PARALLEL_WORKERS, PARALLEL_INFLIGHT)

        def worker():
            while True:
                with cond:
                    while not stop[0] and (next_dispatch[0] - next_write[0] >= window):
                        cond.wait()
                    if stop[0] or next_dispatch[0] >= len(chunks):
                        return
                    idx, start, end = chunks[next_dispatch[0]]
                    next_dispatch[0] += 1
                want = end - start + 1
                data = None
                err = None
                for attempt in range(PARALLEL_RETRIES):
                    if stop[0]:
                        return
                    try:
                        u = get_url(force=(attempt >= 2))
                        rq = urllib.request.Request(u, headers={"Range": f"bytes={start}-{end}"})
                        with open_fn(rq, timeout=60) as r:
                            st = getattr(r, "status", 206)
                            if st != 206:
                                raise OSError(f"HTTP {st} (expected 206)")
                            got = _read_exact(r, want)
                        if len(got) != want:
                            raise OSError(f"short read ({len(got)} of {want})")
                        data = got
                        break
                    except Exception as x:
                        err = x
                        if attempt + 1 < PARALLEL_RETRIES and not stop[0]:
                            # Skip real sleeps when running with a mock opener in unit tests
                            if opener is None:
                                time.sleep(min(2 * (attempt + 1), 15))
                with cond:
                    if data is None:
                        if first_err[0] is None:
                            first_err[0] = err
                        stop[0] = True
                    else:
                        ready[idx] = data
                    cond.notify_all()

        n_workers = min(PARALLEL_WORKERS, len(chunks))
        threads = [threading.Thread(target=worker, daemon=True) for _ in range(n_workers)]
        for th in threads:
            th.start()

        t0 = time.monotonic()
        done_new = first_want
        last_log = t0
        try:
            while next_write[0] < len(chunks):
                with cond:
                    while next_write[0] not in ready and not stop[0]:
                        cond.wait()
                    if next_write[0] not in ready:
                        break
                    data = ready.pop(next_write[0])
                    next_write[0] += 1
                    cond.notify_all()
                f.write(data)
                written += len(data)
                done_new += len(data)
                now = time.monotonic()
                if opener is None and (now - last_log >= 15.0 or next_write[0] == len(chunks)):
                    dt = max(now - t0, 1e-6)
                    rate = done_new / dt
                    eta_m = (total - written) / max(rate, 1.0) / 60.0
                    print(f"    {written / 1e9:6.2f} / {total / 1e9:.2f} GB ({written / total * 100:5.1f}%)  "
                          f"{rate / 1e6:5.1f} MB/s  ETA {eta_m:5.1f} min", flush=True)
                    last_log = now
        except BaseException:
            with cond:
                stop[0] = True
                cond.notify_all()
            raise
        finally:
            with cond:
                stop[0] = True
                cond.notify_all()
            for th in threads:
                th.join()

        if first_err[0] is not None:
            raise FetchError(f"{entry['path']}: the download failed ({first_err[0]}) - run again to resume it")


def _direct(entry, d, p, opener=None):
    """the file over HTTPS at its revision into p, a run's .part resumed (parallel Range streams for large files)"""
    os.makedirs(os.path.dirname(p), exist_ok=True)  # (its own folder: a path under one, as DeepSeek's engram/)
    url = f"{HUB}/{entry['repo']}/resolve/{entry['revision']}/{entry['path']}"
    part = p + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have > entry["bytes"]:
        os.remove(part)
        have = 0
    left = f", from {have / 1e9:.1f} GB" if have else ""
    print(f"  fetching {entry['repo']}/{entry['path']} ({entry['bytes'] / 1e9:.1f} GB) at {entry['revision'][:12]}{left}",
          flush=True)
    if have < entry["bytes"]:
        if entry["bytes"] - have >= PARALLEL_MIN:
            _direct_parallel(entry, url, part, have, opener)
        else:
            _direct_serial(entry, url, part, have, opener)
    got = os.path.getsize(part)
    if got != entry["bytes"]:
        raise FetchError(f"{entry['path']}: {got} bytes of {entry['bytes']} - run again to resume it")
    os.replace(part, p)


def fetcher(models, opener=None):
    """fetch(entry) -> the checked file's path (opener: urllib's, or a test's)"""
    exe = shutil.which("hf")

    def fetch(entry):
        d = cache(models, entry)
        p = os.path.join(d, entry["path"])
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p + ".lock", "a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f"  waiting: another installer is fetching {entry['path']}", flush=True)
                fcntl.flock(lock, fcntl.LOCK_EX)
            return locked(entry, d, p)

    def locked(entry, d, p):
        if not (os.path.exists(p) and userfiles.matches(p, entry)) and "release" in entry:
            _asset(entry, d, p)
            if not userfiles.matches(p, entry):
                raise FetchError(f"{entry['path']}: its bytes or SHA-256 are not the manifest's - not used")
        elif not (os.path.exists(p) and userfiles.matches(p, entry)) and entry["bytes"] > HF_CLI_MAX:
            _direct(entry, d, p, opener)
            if not userfiles.matches(p, entry):
                os.remove(p)
                raise FetchError(f"{entry['path']}: its bytes or SHA-256 are not the manifest's - not used")
        elif not (os.path.exists(p) and userfiles.matches(p, entry)):
            if not exe:
                raise FetchError("the `hf` CLI is needed to download: pip install -U huggingface_hub")
            print(f"  fetching {entry['repo']}/{entry['path']} ({entry['bytes'] / 1e9:.1f} GB) at "
                  f"{entry['revision'][:12]}", flush=True)
            r = subprocess.run([exe, "download", entry["repo"], entry["path"], "--revision", entry["revision"],
                                "--local-dir", d])
            if r.returncode != 0 or not os.path.exists(p):
                raise FetchError(f"{entry['path']}: the download failed")
            if not userfiles.matches(p, entry):
                raise FetchError(f"{entry['path']}: its bytes or SHA-256 are not the manifest's - not used")
        return p

    return fetch
