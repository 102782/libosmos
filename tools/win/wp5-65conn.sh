#!/usr/bin/env bash
# WIN-13.6 AC#2 standalone: hold 65 sockets open, then GET /health.
# Old code (registry 64) -> the 66th socket is unregistered -> CRT read fails -> this probe FAILs.
set -u
cd "$(dirname "$0")/../.."
. tools/win/env.sh >/dev/null 2>&1 || true
SCR=C:/Users/rocke/AppData/Local/hermes/cache/scratch/wp5synth
SCRP=/c/Users/rocke/AppData/Local/hermes/cache/scratch/wp5synth
mkdir -p "$SCRP"
WIN=$(pwd -W 2>/dev/null || pwd)
PY=python3

"$PY" - "$SCR" <<'PYEOF'
import os, sys
sys.path.insert(0, "tests/api")
import synth_gguf
d = sys.argv[1]
p = synth_gguf.ensure_ds4_shard1(d)
cfg = os.path.join(d, "osmos.json")
with open(cfg, "w") as f:
    f.write('{"pack":"test","model":"%s","max_context":4096,"no_guess":true}' % p.replace("\\", "/"))
print("CFG=" + cfg)
PYEOF

PF="$SCR/portfile"
rm -f "$PF"
cl -nologo -O2 -std:c17 -W3 -utf-8 -FIport.h -Isrc/port -Iinclude tools/win/stub_engine.c build/port/port_win.o ws2_32.lib -Fe:build/stub_engine.exe > "$SCRP/stub-build.log" 2>&1 || { echo "stub build FAIL"; tail -5 "$SCRP/stub-build.log"; exit 1; }
bin/osmos-api.exe --config "$SCR/osmos.json" --host 127.0.0.1 --port 0 --port-file "$PF" \
  --engine build/stub_engine.exe > "$SCRP/api.stderr.log" 2>&1 &
APIPID=$!
port=""
for _ in $(seq 1 60); do
  port=$(cat "$PF" 2>/dev/null) && [ -n "$port" ] && break
  sleep 1
done
[ -z "$port" ] && { echo "NO PORT (api died)"; tail -3 "$SCRP/api.stderr.log"; kill $APIPID 2>/dev/null; exit 1; }

echo "port=$port"
"$PY" - "$port" <<'PYEOF'
import socket, sys, time
port = int(sys.argv[1])
conns = []
for i in range(120):
    try:
        conns = [socket.create_connection(("127.0.0.1", port), timeout=2) for _ in range(65)]
        break
    except (ConnectionRefusedError, TimeoutError):
        time.sleep(0.5)
print("opened 65", flush=True)
time.sleep(0.5)
c = socket.create_connection(("127.0.0.1", port), timeout=15)
c.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
data = c.recv(200)
for x in conns:
    x.close()
print("66th /health ->", data.split(b"\r\n")[0].decode(errors="replace") or "EMPTY (dead)")
sys.exit(0 if data.startswith(b"HTTP/1.1 200") else 1)
PYEOF
RC=$?
echo "probe=$RC (0=PASS)"
kill $APIPID 2>/dev/null
wait 2>/dev/null
exit $RC
