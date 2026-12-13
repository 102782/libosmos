# libosmos

**A unified-memory local AI inference engine, currently shipping for AMD Strix Halo.**

Run frontier-class models locally on a single 128 GB machine — from a **768B DeepSeek-V4.1-Flash** and **220B Hy4-flash** to **177B Qwen3.8**, **Qwen4-35B-A3B**, **Inkling-2**, **MiniCPM5-15B**, and **osmos1.7b** — at **256K–1M context**, even with multiple coding agents running at once.

C, HIP, and a little C++. **No Python at runtime.**

### Why `libosmos`?

- **Built for big unified memory + NVMe:** dense layers and hot experts stay in GPU memory while cold experts stream straight from SSD over `O_DIRECT` without stalling active generation.
- **Run multiple coding agents at full 512K–1M context:** every model family shares one **unified paged GPU KV cache** (`512`-token pages allocated on demand) instead of reserving `N × max_context` up front — keeping big models resident and ending multi-agent OOMs.
- **Bit-exact determinism everywhere:** the same prompt gives the **exact same output tokens, bit for bit** — across 1 to 16 concurrent streams, plain or speculatively drafted (MTP, DSpark, DFly2, DFlash2), at any memory budget, GPU or AVX-512 CPU lane.
- **Made for agent harnesses out of the box:** ships an OpenAI-compatible server (`osmos-api`) with native chat/tool-call parsing, vision input, automatic prefix reuse (in-place + RAM/SSD conversation slots), speculative drafters, built-in loop detection (`osmos.loop`), and Prometheus `/metrics`.
- **One-command setup:** an installer script compiles the engine, downloads SHA-256-verified model packs, writes optimal sampling/KV/drafter defaults, and starts serving.

---

## Quick start: zero to coding in 3 steps

### Step 1 — One-time Linux setup (Strix Halo 128 GB)

By default, Linux caps GPU-accessible memory (TTM) well below 128 GB. Unlock ~113 GiB for models once:

```sh
echo 'options ttm pages_limit=29637704' | sudo tee /etc/modprobe.d/ttm.conf
# Reboot once so the kernel applies the new limit
```

Clone the repo and run the built-in health check (checks ROCm, GPU memory limit, `O_DIRECT`, power profile, and disk):

```sh
git clone --recursive https://github.com/mrsirg97-rgb/libosmos.git
cd libosmos
python3 tools/install/osmos_install.py --doctor
```

> **Cooling tip:** keep your Strix Halo raised in open air. On a warm desk, sustained runs can thermal-throttle the GPU down to ~925 MHz (halving throughput); in open air it holds ~2.6 GHz.

### Step 2 — Pick a model and start serving

Every command below builds `libosmos`, downloads the pinned pack (SHA-256 verified), configures its measured defaults (KV format, speculative drafter, sampling), and launches `osmos-api` on `http://127.0.0.1:8091`:

| Want to… | Pick this pack | Size / Context | One-command install & serve |
| --- | --- | --- | --- |
| **Best overall coding agent** | `osmos-evo-inkling` (Inkling-2-Small) | 158 GB · 512K | `python3 tools/install/osmos_install.py osmos-evo-inkling --serve` |
| **Fastest big all-resident model** | `qwen38-ud-iq3_xxs` (Qwen3.8 177B) | 87 GB · 512K | `python3 tools/install/osmos_install.py qwen38-ud-iq3_xxs --serve` |
| **Lossless 1M-context daily driver (35B MoE)** | `qwen4-35b-a3b-fp8` (Qwen4-35B-A3B FP8) | 81 GB (41 GB BF16 Engram on SSD) · 1M | `python3 tools/install/osmos_install.py qwen4-35b-a3b-fp8 --serve` |
| **Fast 1M-context daily driver (35B MoE Q4)** | `qwen4-35b-a3b-q4` (Qwen4-35B-A3B Q4) | 65 GB (41 GB BF16 Engram on SSD) · 1M | `python3 tools/install/osmos_install.py qwen4-35b-a3b-q4 --serve` |
| **Fastest 35B MoE, 1M context (GSQ-RCO)** | `qwen4-35b-a3b-gsq-iq3xxs` (Qwen4-35B-A3B GSQ) | 56.5 GB (15.5 GB + 41 GB BF16 Engram on SSD) · 1M | `python3 tools/install/osmos_install.py qwen4-35b-a3b-gsq-iq3xxs --serve` |
| **Top 1M-context coding & math** | `hy4-flash` (Hy4-flash 220B) | 157 GB · 1M | `python3 tools/install/osmos_install.py hy4-flash --serve` |
| **Biggest brain (768B)** | `osmos-evo-1017` (DeepSeek-V4.1) | 350 GB · 1M | `python3 tools/install/osmos_install.py osmos-evo-1017 --serve` |
| **Snappy everyday / 8-agent beast** | `inkling-2-mini` (Inkling-2 26B) | 20 GB · 1M | `python3 tools/install/osmos_install.py inkling-2-mini --serve` |
| **Compact agentic MoE, 512K** | `minicpm5` (MiniCPM5-15B-A2.5B) | 17 GB · 512K | `python3 tools/install/osmos_install.py minicpm5 --serve` |
| **Ultra-fast tiny helper** | `osmos1.7b` (LFM3-1.7B) | 1.9 GB · 256K | `python3 tools/install/osmos_install.py osmos1.7b --serve` |

<details>
<summary>All 20 packs, overlays, and installer flags</summary>

| Pack | Files | Context | Pick it for |
| --- | --- | --- | --- |
| `osmos-evo-1017` | 147 GB (UD-IQ1_M + 34 GB delta + 23 GB patch) + 203 GB Engram | 1M | **default DeepSeek**: halfway from IQ1_M to IQ2_XXS quality, faster than either |
| `osmos-evo-1017-fast` | evo's files (nothing more to fetch) | 1M | evo **pruned at load** (`keep: 271` of 384): wholly resident on 128 GB — prefill +10–20%, 4×8 agents in 40% less wall time |
| `ud-iq1_s` / `ud-iq1_m` / `ud-iq2_xxs` | 122 / 140 / 165 GB + 203 GB Engram | 1M | stock unsloth DeepSeek quants (speed → closest to BF16) |
| `qwen38-ud-iq3_xxs` | 84 GB + 3 GB MTP head | 512K | Qwen3.8, 100% resident in GPU memory (`qwen38-ud-q4_k_xl`: 111 GB, SSD n-gram) |
| `qwen4-35b-a3b-fp8` | 39.8 GB (lossless `FP8_128` + BF16, inline MTP) + 41.0 GB BF16 Engram (SSD) | 1M | **lossless-weights Qwen4** (`rig`: `qwen4`): Wiki10K PPL 6.3784, 57.8 GiB resident @ 1M; supports `--dflash2`, `--liberated`, `--vision`, `--recur` |
| `qwen4-35b-a3b-q4` | 23.7 GB (`UD-Q4_K_M`, inline MTP) + 41.0 GB BF16 Engram (SSD) | 1M | fast Qwen4 (`rig`: `qwen4-s`, alias `qwen4-35b-a3b`): ~37 GiB resident @ 1M; supports `--dflash2`, `--vision`, `--recur` |
| `qwen4-35b-a3b-gsq-iq3xxs` | 15.5 GB (`GSQ-RCO-IQ3_XXS`, inline MTP) + 41.0 GB BF16 Engram (SSD) | 1M | **fastest 35B MoE** (`rig`: `qwen4-gsq`): ~3.25 bpw, ~29 GiB resident @ 1M (79 GiB free); supports `--dflash2`, `--vision`, `--recur` |
| `osmos-evo-inkling` | 158 GB (UD-IQ1_S + 55.5 GB delta) + 1.3 GB drafter | 512K | Inkling-2-Small (IQ2_S/IQ3_XXS down, Q5_K attn/head, Q8 KV) |
| `hy4-flash` | 92 GB (~79 GiB resident) + 63 GB Engram + 1.7 GB DFly2 | 1M | Tencent Hy4-flash 220B (~11B active), AngelSlim Q3_K |
| `osmos-evo-hy4` | 156 GB (AngelSlim Q3_K + 83.9 GB delta) + 1.7 GB DFly2 | 1M | Hy4-flash closer to release (KL −24%): Q6_K dense/head, IQ4_XS experts |
| `inkling-2-mini` | 19.6 GB (all resident) + 0.4 GB drafter | 1M | Inkling-2-Mini as released: fast prompts, 1M context, huge headroom |
| `inkling-2-mini-liberated` | 19.6 GB (all resident) + 0.4 GB drafter | 1M | liberated Inkling-2-Mini (`s3bo2a10`), native NVFP4 / MXFP8 weights, 1M context |
| `inkling-2-mini-liberated-s` | 12.15 GB (14.1 GiB resident) + 0.4 GB drafter | 1M | liberated Inkling-2-Mini (`s3bo2a10`) `Q2_0-hybrid`: faster & leaner |
| `minicpm5` | 16.0 GB (`Q8_0`, all resident) + 0.86 GB DSpark | 512K | MiniCPM5-15B-A2.5B (`Q8_0` + DSpark): fast multi-stream agent model |
| `osmos1.7b` | 1.85 GB + 0.8 MB LSA maps | 256K | small fast agent model (LFM3-1.7B, sparse long context) |
| `gsq-rco-coder` | 72.1 GB (192 experts, all resident) + 203 GB MXFP8 Engram (shared) + DSpark | 1M | ISTA-DASLab DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder (`rig` effort `low`) |
| `gsq-rco-coder-uncensored` | 72.1 GB (192 experts, all resident) + 203 GB MXFP8 Engram (shared) + DSpark | 1M | Uncensored DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder (shares MXFP8 Engram) |

Useful installer flags:
- `--have <dir>`: reuse local GGUFs you already downloaded (matched by SHA-256).
- `--dflash2`: install and wire Qwen4-35B-A3B's DFlash2 block drafter (`Q8_0` GGUF, `hc_mixed` taps) in place of the inline MTP head on any Qwen4 pack (opt-in; inline MTP stays the default). Composes with `--recur` and `--vision`.
- `--recur [<ckpt>] [--recur-passes T] [--recur-prompt-split]`: install and wire a recurrent-depth ("looped") adapter (`R5-A`, `titus`/`xupremix`/`loop4hc`/`alesha`) alongside compatible drafters (DSpark / MTP / DFlash2).
- `--vision`: install and wire the pack's pinned BF16 vision projector (all Qwen4-35B-A3B packs and Qwen3.8-Flash-Next) for native GPU multimodal `image_url` input.
- `--abliterated` / `--liberated`: overlay liberation or abliteration weights without modifying stock shards (Qwen4-35B-A3B-FP8 `kl2` 1.61 GiB BF16 overlay; DeepSeek & Qwen3.8 overlays).
- `--npu`: enable optional XDNA 2 NPU prompt acceleration beside the GPU (`osmos-evo-1017`, `qwen38-ud-iq3_xxs`, `osmos1.7b`, `gsq-rco-coder`).
- `--rig`: register the pack in [rig](https://github.com/mrsirg97-rgb/rig) under `~/.local/share/osmos/<version>` (manage upgrades with `--upgrade`, `--rollback`, `--versions`, `--prune`).

</details>

### Step 3 — Plug into your favorite harness

`osmos-api` exposes a standard OpenAI-compatible API on **`http://127.0.0.1:8091/v1`** (`POST /v1/chat/completions`, `GET`/`HEAD /v1/models`, `GET`/`HEAD /v1/models/<id>`, `GET`/`HEAD /health`, `GET`/`HEAD /metrics`).

- **Base URL:** `http://127.0.0.1:8091/v1`
- **API Key:** `local` *(no auth needed on localhost; set `--api-key <key>` or `OSMOS_API_KEY` when binding non-loopback)*
- **Model ID:** `osmos-<pack>` *(or query `GET /v1/models`, which also reports `quantization`, `osmos.*` metadata, vision capabilities, and active `recur` adapter before weights finish loading)*

Works out of the box with **OpenCode**, **Cline**, **Roo Code**, **Aider**, **Continue**, **Open WebUI**, **[rig](https://github.com/mrsirg97-rgb/rig)**, or any OpenAI SDK:

```sh
curl http://127.0.0.1:8091/v1/models

curl http://127.0.0.1:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"osmos-inkling-2-mini","messages":[{"role":"user","content":"Write a Python fibonacci function."}]}'
```

**Everyday tuning tips:**
- **Browser UIs / LAN access:** pass `--allow-origin http://localhost:3000` for browser UIs; pass `--host 0.0.0.0 --api-key <secret>` (or `OSMOS_API_KEY`) for remote Bearer-authenticated access (`localhost`, `::1`, `::` also supported).
- **Multiple agents at once:** set `"parallel": 4` (or `8`/`16`) in `osmos.json`. All lanes share one dynamic GPU KV pool (override with `--kv-tokens 1m` / `"kv_gb"` and `--ctx 512k` / `1m`).
- **Gateway compatibility & validation:** set `"served_name"` to alias the model ID, `"ignore_fields"` (or `["*"]`) to ignore extra SDK fields, and run `./bin/osmos-api --config <pack dir> --check` to dry-run config/GGUF/tokenizer validation without loading weights.

<details>
<summary><code>osmos-api</code> CLI flags &amp; <code>osmos.json</code> reference</summary>

| CLI Flag | Description |
| --- | --- |
| `--config <dir\|osmos.json>` | Pack directory (auto-resolves `osmos.json`) or JSON config path |
| `--host <addr\|localhost>` | Bind address: `127.0.0.1` (default), `localhost`, IPv4, or IPv6 (`::1`, `::`) |
| `--port <0..65535>` | TCP port (default `8091`; `0` binds an OS-assigned free port) |
| `--port-file <path>` | Atomically write the bound port number to `<path>` (pairs with `--port 0`) |
| `--engine <path>` | Override path to `osmos-serve` binary (default: beside `osmos-api`) |
| `--ctx <N\|Nk\|Nm>` | Override `max_context` (`4096`..`1048576`, e.g. `64k`, `512k`, `1m`) |
| `--kv-tokens <N\|Nk\|Nm\|auto>` / `--kv-gb <GiB>` | Override shared GPU KV cache pool size |
| `--max-body-mb <1..128>` | Override HTTP request body cap in MiB (default `32`) |
| `--api-key <key>` | Require `Authorization: Bearer <key>` on API/metrics endpoints (also reads `OSMOS_API_KEY`) |
| `--allow-origin <origin>` | Allow CORS origin (`http(s)://host[:port]`, repeatable up to 16) |
| `--keepalive-ms <100..600000>` | SSE `: keep-alive` comment interval in ms (default `15000`) |
| `--check` | Validate `osmos.json`, GGUF header, dialect, tokenizer, vision, and engine binary, then exit |
| `--tokenize --model <gguf>` | Tokenize stdin to comma-separated token IDs on stdout |

Key `osmos.json` fields (relative paths resolve beside `osmos.json`; duplicate keys are refused):
- **Required:** `pack` (string), `model` (first GGUF shard path), `max_context` (integer or `"Nk"`/`"Nm"` string).
- **Serving & API:** `served_name`, `parallel` (`1..64`), `max_tokens` (prefill step), `max_body_mb` (`1..128`), `ignore_fields` (`[names...]` or `["*"]`), `fill_orphans`, `preserve_thinking`, `temperature`, `top_p`, `top_k`.
- **Memory & KV:** `budget_gib`, `drafted_budget_gib` (falls back to `budget_gib`), `fill_gib`, `kv_tokens` (int or `"Nk"`/`"Nm"`), `kv_gb`, `kv_q8`, `slots` (`keep`, `dir`, `cap`, `gb`, `ram_gb`, `min`, `days`).
- **Model add-ons:** `drafter` (path or `"inline"`), `drafter_feature` (`"mean"` | `"hc_mixed"`), `draft_depth`, `engram`, `overlay`, `picks`, `keep` (requires `picks`), `lsa`, `rope_stages`, `int8`, `no_guess`, `stream_ngram`, `npu`, `npu_share`, `recur` (`path`, `passes` `1..8`, `cd`, `cd_ref`, `prompt_split`), `vision` (`mmproj` or `rows`, `tokens`, `max_images`, `max_bytes`, `max_pixels`, `fetch_urls: false`).

</details>

---

## Benchmarks (`osmos 0.29.1`)

Measured on one **AMD Strix Halo** (Ryzen AI MAX+ 395, Radeon 8060S / `gfx1151`, 128 GB LPDDR5X, 2 TB PCIe 4.0 NVMe, `performance` profile). Every multi-stream and single-stream benchmark hashes every output token: **0 hash diffs** across 1–16 concurrent streams, plain vs drafted (inline MTP, DSpark, DFly2, and `--dflash2`), and across releases.

### 1. Multi-Stream Decode Scaling (`1` vs `4` vs `8` Concurrent Streams)

Aggregate post-prefill decode throughput at shipped defaults (`tools/serve/decode_bench.py`, 2K prompt / 128 decode, bit-exact across every stream count and mode):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/multi_stream_scaling-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/multi_stream_scaling-light.png">
  <img alt="Multi-Stream Decode Scaling: 1 vs 4 vs 8 Concurrent Streams" src="docs/charts/multi_stream_scaling-light.png">
</picture>

<details>
<summary>Full pure-decode, 4×8 concurrent coding agents, SSD-slot throughput, and unified paged KV tables</summary>

#### Pure decode scaling (`tools/serve/decode_bench.py`)

| Pack | Context | Plain: 1 / 2 / 4 / 8 streams | Drafted: 1 / 2 / 4 / 8 streams |
| --- | ---: | ---: | ---: |
| `osmos1.7b` (no drafter) | 32K | 106.7 / 207.6 / 378.8 / **606.8 tok/s (5.69×)** | — |
| `qwen4-35b-a3b-gsq-iq3xxs` | 32K | 55.6 / 97.9 / 160.6 / **238.6 tok/s (4.29×)** | 146.2 / 176.8 / 275.4 / **357.0 tok/s (2.44×)** |
| `qwen4-35b-a3b-q4` | 32K | 48.0 / 79.9 / 129.2 / **194.8 tok/s (4.05×)** | 100.2 / 148.4 / 219.7 / **290.2 tok/s (2.90×)** |
| `minicpm5` | 32K | 68.6 / 103.7 / 148.3 / **198.7 tok/s (2.90×)** | 97.9 / 131.0 / 192.5 / **253.8 tok/s (2.59×)** |
| `qwen4-35b-a3b-fp8` | 32K | 29.9 / 52.2 / 86.1 / **137.2 tok/s (4.58×)** | 63.5 / 98.7 / 153.4 / **214.4 tok/s (3.38×)** |
| `qwen38-ud-iq3_xxs` | 32K (512K S=4) | 31.0 / 52.5 / 67.8 (**79.8**) / **101.1 tok/s (3.26×)** | 48.0 / 75.1 / 90.7 (**101.8**) / **120.4 tok/s (2.51×)** |
| `inkling-2-mini` | **1M** | 29.2 / 42.3 / 59.0 / **82.4 tok/s (2.82×)** | 35.3 / 51.4 / 72.7 / **97.0 tok/s (2.75×)** |
| `gsq-rco-coder` | 32K | 21.4 / 35.1 / 52.5 / **71.1 tok/s (3.32×)** | 31.4 / 48.5 / 64.8 / **78.3 tok/s (2.49×)** |
| `osmos-evo-1017` | 32K | 16.8 / 28.7 / 44.6 / **61.5 tok/s (3.66×)** | 25.6 / 40.2 / 48.1 / **65.8 tok/s (2.57×)** |
| `hy4-flash` | **1M** | 17.6 / 19.4 / 37.9 / **48.7 tok/s (2.77×)** | 15.2 / 28.2 / 44.7 / **54.3 tok/s (3.59×)** |
| `osmos-evo-inkling` | **512K q8/q8** | 10.8 / 20.8 / **28.2** / 27.4 tok/s | 13.6 / 20.1 / **28.9** / 24.7 tok/s |

Values are `clean` aggregate decode (tokens/s after the last stream finishes prefill). `steady` (active-overlap) peak throughput reaches **614.8** (`osmos1.7b`), **384.4** (`qwen4-gsq`), **305.8** (`qwen4-q4`), **276.7** (`minicpm5`), **137.6** (`qwen38` 512K `S=4`), and **135.9 tok/s** (`inkling-2-mini` 1M `S=8`).

#### 4 concurrent coding agents × 8 turns (`tools/serve/agent_bench.py`, 98,757 prompt tokens, 32/32 turns answered, 28/28 in-place)

| Metric | `osmos1.7b` | `qwen4-gsq` | `qwen4-q4` | `minicpm5` | `qwen4-fp8` | `inkling-2-mini` | `qwen38` | `gsq-rco-coder` | `hy4-flash` | `osmos-evo-1017` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wall time (32 turns) | **56.5 s** | **95.4 s** | **98.9 s** | **99.5 s** | **106.6 s** | **144.5 s** | **149.2 s** | **294.4 s** | **321.9 s** | **399.5 s** |
| First token, p50 / p95 | **0.27 / 3.26 s** | **0.85 / 11.47 s** | **0.88 / 11.19 s** | **0.66 / 9.23 s** | **0.79 / 11.27 s** | **1.26 / 16.00 s** | **1.79 / 20.14 s** | **3.95 / 48.03 s** | **2.99 / 47.56 s** | **7.63 / 51.04 s** |
| Turn done, p50 / p95 | **4.11 / 7.24 s** | **6.98 / 18.97 s** | **8.54 / 19.06 s** | **7.86 / 20.41 s** | **8.94 / 20.15 s** | **9.53 / 28.98 s** | **10.75 / 34.42 s** | **27.82 / 64.53 s** | **31.70 / 74.16 s** | **39.02 / 84.03 s** |

#### Multi-conversation throughput with SSD slot swaps (`tools/serve/throughput_bench.py`)

| Pack | Drafted clean decode: 1 / 2 / 4 / 8 streams | Plain clean decode: 1 / 2 / 4 / 8 streams | S=8 wall |
| --- | ---: | ---: | ---: |
| `osmos1.7b` (256K) | — | 105.1 / 201.0 / 359.3 / **561.1 tok/s** | **37.1 s** |
| `qwen4-35b-a3b-gsq-iq3xxs` | **156.4** / 215.5 / 277.6 / **362.1 tok/s** | 55.9 / 96.8 / 140.6 / **190.1 tok/s** | **94.7 s** |
| `qwen4-35b-a3b-q4` | **153.3** / 197.6 / 239.2 / **283.8 tok/s** | 48.4 / 79.8 / 112.6 / **153.9 tok/s** | **101.3 s** |
| `qwen4-35b-a3b-fp8` | **107.2** / 135.8 / 188.3 / **235.5 tok/s** | 29.9 / 51.7 / 75.2 / **105.6 tok/s** | **114.4 s** |
| `minicpm5` | **119.2** / 140.3 / 185.3 / **215.5 tok/s** | 66.8 / 98.1 / 126.2 / **160.7 tok/s** | **91.1 s** |
| `qwen38-ud-iq3_xxs` | **70.9** / 92.4 / 109.5 / **120.0 tok/s** | 31.1 / 45.7 / 61.1 / **88.3 tok/s** | **165.2 s** |
| `inkling-2-mini` | 37.4 / 44.9 / 69.5 / **81.5 tok/s** | 28.9 / 36.2 / 53.8 / **65.8 tok/s** | **174.0 s** |
| `gsq-rco-coder` | **45.1** / 59.8 / 70.8 / **78.0 tok/s** | 21.4 / 34.1 / 44.8 / **57.0 tok/s** | **342.9 s** |
| `osmos-evo-1017` | 32.1 / 44.7 / 50.4 / **60.6 tok/s** | 17.9 / 28.2 / 37.0 / **46.9 tok/s** | **446.8 s** |
| `hy4-flash` | 29.6 / 40.4 / 47.2 / **54.6 tok/s** | 18.6 / 24.9 / 31.7 / **41.1 tok/s** | **311.8 s** |
| `osmos-evo-inkling` (1/2/4) | 22.7 / 26.8 / **32.5 tok/s** | 16.3 / 21.6 / **26.7 tok/s** | **256.6 s** (S=4) |

#### Unified paged KV cache impact at full 512K–1M context (vs static per-lane KV)

| Pack @ Shipped Full Context | Static per-lane KV | Unified paged KV (`512`-tok pages) | Impact |
| --- | --- | --- | --- |
| **`qwen38-ud-iq3_xxs`** @ 512K, `P=4` | 30.9 GiB KV (forced SSD stream) · 53.4 tok/s · 33.4 s wall | **7.7 GiB KV (100% resident)** · **84.1 tok/s** · **12.5 s wall** | **+57.5% decode · 2.67× faster agents** |
| **`osmos-evo-inkling`** @ 512K `q8`, `P=4` | 42.0 GiB KV · 10.3 tok/s · 145.2 s wall | **10.5 GiB KV (+31.5 GiB experts)** · **27.3 tok/s** · **69.8 s wall** | **2.65× decode · 2.08× faster agents** |
| **`inkling-2-mini`** @ 1M `q8`, `S=8` | ~168 GiB KV (**OOM**) | **~21 GiB shared pool** · **97.9 tok/s drafted** | **Unlocked (0 diffs)** |
| **`hy4-flash`** @ 1M, `P=4` / `S=8` | ~47 / ~94 GiB KV (**OOM**) | **10.9 GiB shared pool** · **44.2 / 52.1 tok/s** | **Unlocked (12.8 GiB free RAM)** |

</details>

### 2. Qwen4 DFlash2 Block Drafter (`--dflash2`, `S=1..16` & Looped `T=3`)

Opt-in parallel block drafting (`osmos_install.py <qwen4 pack> --dflash2`, inline MTP stays the default) beats inline MTP across `S=1..16` on Qwen-tokenized decode (**+4.4% to +18.1%**) and on looped `T=3` (**+6.5% to +9.4%**), scales up to **16 concurrent lanes in a single draft pass** (**0.57 ms/agent** at `L=16`, **5–6× faster** than baseline), saves **1.15–1.55 GiB** VRAM vs inline MTP, and remains **0-ULP bit-exact** (`drafted == plain == MTP`):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/dflash2_scaling-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/dflash2_scaling-light.png">
  <img alt="Qwen4 DFlash2 vs Inline MTP Multi-Stream Decode Speedup and 16-Lane Draft Scaling" src="docs/charts/dflash2_scaling-light.png">
</picture>

<details>
<summary>Full DFlash2 vs inline MTP tables (S=1..16, Looped T=3, draft-round latency, and session replay)</summary>

| Pack | Mode | `S=1` | `S=2` (steady / clean) | `S=4` (steady / clean) | `S=8` | `S=16` (`ctx=49152`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen4-35b-a3b-gsq-iq3xxs` | Inline MTP | `85.3` | `152.7 / 138.6` | `157.6 / 165.1` | `241.7` | `290.6` |
| `qwen4-35b-a3b-gsq-iq3xxs` | **DFlash2 (`--dflash2`)** | **89.2 (+4.6%)** | **171.7 / 147.2 (+6.2%)** | **263.3 / 172.3 (+4.4%)** | **253.0 (+4.7%)** | **310.0 (+6.7%)** |
| `qwen4-35b-a3b-q4` | Inline MTP | `79.6` | `137.0 / 125.8` | `126.9 / 141.4` | `201.3` | — |
| `qwen4-35b-a3b-q4` | **DFlash2 (`--dflash2`)** | **94.0 (+18.1%)** | **161.1 / 144.6 (+14.9%)** | **161.1 / 155.3 (+9.8%)** | **218.5 (+8.5%)** | — |
| `qwen4-35b-a3b-fp8` | Inline MTP | `46.7` | `76.8 / 76.6` | `101.7 / 92.8` | `142.5` | `178.8` |
| `qwen4-35b-a3b-fp8` | **DFlash2 (`--dflash2`)** | **51.5 (+10.3%)** | `75.3 / 74.6` | `115.1 / 91.8` | **148.4 (+4.1%)** | **194.1 (+8.6%)** |
| `qwen4-gsq` + Titus (`T=3`) | Inline MTP (`--recur`) | `59.5` | — | `96.6 / 97.4` | — | — |
| `qwen4-gsq` + Titus (`T=3`) | **DFlash2 (`--dflash2 --recur`)** | **65.1 (+9.4%)** | — | **149.1 / 103.7 (+6.5%)** | — | — |

- **`oseq_draft_all` (`nctx=2048`):** `qwen4-gsq` `L=1/2/4/8/16` **2.51 / 2.67 / 3.34 / 4.78 / 9.12 ms** (`0.570 ms/lane` at `L=16`, **5.1–5.4×** faster); `qwen4-fp8` **3.53 / 3.73 / 4.23 / 5.70 / 9.06 ms** (`0.566 ms/lane` at `L=16`, **4.8–6.0×** faster).
- **`session_bench.py --fast` (`8/8` exact vs MTP):** `qwen4-gsq` **96.0 tok/s** (`12.2 s`, `22.4 GiB`), `qwen4-q4` **77.4 tok/s** (`13.3 s`, `22.4 GiB`), `qwen4-fp8` **53.5 tok/s** (`17.2 s`, `24.5 GiB`) — saving **1.15–1.55 GiB** VRAM vs inline MTP; inline MTP stays default where repetitive bash tool-call syntax yields higher acceptance.

</details>

### 3. Prompt Processing & Decode Speed Across Context Depth (`4K → 1M`)

Single-stream prompt prefill (`0 → D`) and plain decode throughput across context depths (sparse/hybrid architectures — LSA, DeltaNet+QSA, sparse MLA — stay nearly flat through 128K–1M; plain prefill/decode is 0-ULP identical with `--dflash2`):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/depth_scaling-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/depth_scaling-light.png">
  <img alt="Context-Depth Scaling: Prompt Processing and Plain Decode Speed from 4K to 1M" src="docs/charts/depth_scaling-light.png">
</picture>

<details>
<summary>Full context-depth sweep tables (4K / 16K / 32K / 64K / 128K + 256K–1M endpoints)</summary>

#### Full-prompt prefill throughput (`0 → D`, tok/s)

| Pack | 4K | 16K | 32K | 64K | 128K | 250K–1M measured endpoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `osmos1.7b` (256K, LSA) | **8,548** | **7,375** | **7,074** | **6,692** | **6,202** | **5,857** @ 250K |
| `minicpm5` (512K, dense) | **4,363** | **3,347** | **2,511** | **1,668** | **992** | **537** @ 256K |
| `qwen4-35b-a3b-q4` (1M, DeltaNet+QSA) | **2,065** | **2,038** | **2,061** | **2,017** | **1,947** | **1,818** @ 256K |
| `qwen4-35b-a3b-fp8` (1M, lossless FP8) | **2,051** | **2,044** | **2,034** | **2,002** | **1,935** | **1,804** @ 256K |
| `qwen4-35b-a3b-gsq-iq3xxs` (1M, GSQ-RCO) | **2,045** | **2,029** | **2,013** | **1,979** | **1,913** | **1,767** @ 256K |
| `inkling-2-mini` (1M, `q8`) | **1,506** | **1,506** | **1,436** | **1,295** | **1,085** | **809** @ 256K · **523** @ 512K |
| `qwen38-ud-iq3_xxs` (512K) | **1,190** | **1,183** | **1,176** | **1,158** | **1,119** | **639** @ 508K |
| `gsq-rco-coder` (1M, 192e resident) | 259\* | **557** | **682** | **740** | **697** | — |
| `hy4-flash` (1M, sparse MLA) | **658** | **643** | **646** | **635** | **613** | **407** @ 1,014K |
| `osmos-evo-1017` (1M, 768B) | 191\* | **426** | **557** | **615** | **602** | **285** @ 1,013K |
| `osmos-evo-inkling` (512K, `q8`) | **388** | **393** | **384** | **365** | **318** | **267** @ 256K |

\*Cold-start 4K on `osmos-evo-1017` and `gsq-rco-coder` includes initial SSD Engram/expert warmup.

#### Single-stream plain decode throughput across depth (tok/s)

| Pack | KV / Attention | 4K | 16K | 32K | 64K | 128K | 250K–256K | 4K → 128K |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `osmos1.7b` | Q4\_0 + LSA | **105.6** | **102.3** | **101.8** | **100.9** | **99.1** | **96.9** | **−6.2%** |
| `minicpm5` | Dense gated GQA (Q8) | **67.9** | **62.8** | **57.9** | **49.4** | **37.5** | **26.4** | −44.8% |
| `qwen4-35b-a3b-gsq-iq3xxs` | DeltaNet + QSA (Q8) | **54.5** | **54.4** | **54.4** | **53.4** | **50.8** | **46.9** | **−6.8%** |
| `qwen4-35b-a3b-q4` | DeltaNet + QSA (Q8) | **47.4** | **47.2** | **47.0** | **46.5** | **44.7** | **42.0** | **−5.7%** |
| `qwen38-ud-iq3_xxs` | DeltaNet + QSA (Q8) | **31.0** | **30.8** | **30.6** | **30.2** | **29.3** | — | **−5.6%** |
| `qwen4-35b-a3b-fp8` | DeltaNet + QSA (Q8) | **29.8** | **29.3** | **29.4** | **29.2** | **28.4** | **27.2** | **−4.9%** |
| `inkling-2-mini` | Dense hybrid (Q8) | **28.9** | **27.6** | **26.2** | **23.7** | **19.8** | — | −31.5% |
| `osmos-evo-inkling` | Dense hybrid (Q8) | **22.6** | **22.1** | **21.2** | **19.7** | **17.2** | — | −23.9% |
| `gsq-rco-coder` | FP8/FP4 sparse MLA | **21.3** | **21.1** | **21.1** | **20.7** | **20.6** | — | **−3.2%** |
| `osmos-evo-1017` | FP8/FP4 sparse MLA | **20.3** | **20.0** | **19.8** | **19.7** | **19.5** | — | **−3.6%** |
| `hy4-flash` | Q8 sparse MLA | **18.6** | **18.5** | **18.2** | **18.2** | **17.9** | — | **−3.5%** |

</details>

### 4. Real-World Coding Session Speed (Single Stream)

Replaying a real multi-turn coding session step-by-step through `osmos-api` (`tools/serve/session_bench.py --fast`, 100% `drafted == plain == --dflash2` bit-exact, 0 loops; diamond markers show opt-in `--dflash2` on the three Qwen4 packs):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/session_speed-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/session_speed-light.png">
  <img alt="Single-Stream Coding Session Decode Speed" src="docs/charts/session_speed-light.png">
</picture>

<details>
<summary>Detailed single-stream session replay table (drafted vs plain vs --dflash2, wall time, GPU memory)</summary>

| Pack | Shipped mode | Median decode (drafted / plain) | Wall (`--fast`) | GPU Memory (flat) | Baseline check |
| --- | --- | ---: | ---: | ---: | --- |
| `qwen4-35b-a3b-gsq-iq3xxs` | T=1.0, 1M, inline MTP *(or `--dflash2`)* | **134.5** / 55.3 (`150.6` greedy · **96.0** `--dflash2`) | **13.4 s** (`12.2 s` DF2) | **23.5 GiB** (**22.4** DF2) | 8/8 `drafted == plain == DF2` |
| `qwen4-35b-a3b-q4` | T=1.0, 1M, inline MTP *(or `--dflash2`)* | **122.7** / 48.3 (`122.0` greedy · **77.4** `--dflash2`) | **12.3 s** (`13.3 s` DF2) | **23.6 GiB** (**22.4** DF2) | 8/8 `drafted == plain == DF2` |
| `osmos1.7b` | T=0.1, top\_k=50 | **103.8** tok/s (`104.5` greedy) | **7.5 s** | **5.5 GiB** | 8/8 exact (`session-180`) |
| `inkling-2-mini` | T=1.0, kv\_q8 | **81.5** / 28.6 plain (`87.3` greedy) tok/s | **28.4 s** (`22.9 s` greedy) | **28.0 GiB** | 8/8 exact (`session-180`) |
| `qwen4-35b-a3b-fp8` | T=1.0, 1M, lossless FP8, MTP *(or `--dflash2`)* | **79.9** / 30.1 (`85.1` greedy · **53.5** `--dflash2`) | **15.9 s** (`17.2 s` DF2) | **26.0 GiB** (**24.5** DF2) | 8/8 `drafted == plain == DF2` |
| `minicpm5` | T=1.0, 512K `Q8_0` | **76.1** / 64.8 plain tok/s | **14.2 s** | **12.0 GiB** | 8/8 `drafted == plain` |
| `qwen38-ud-iq3_xxs` | greedy, 512K, MTP | **72.8** / 31.2 plain tok/s | **24.2 s** | **49.6 GiB** | 8/8 `drafted == plain` |
| `gsq-rco-coder` | T=1.0, 1M, 192e resident, DSpark | **49.9** / 21.6 plain (`52.6` greedy) tok/s | **52.3 s** (`47.4 s` greedy) | **16.6 GiB** *(77.1 total)* | 8/8 `drafted == plain` |
| `osmos-evo-1017` | T=1.0, 1M | **41.6** sampled / **42.5** greedy tok/s | **72.1 / 72.7 s** | **17.3 GiB** | 8/8 exact (`session-180`) |
| `hy4-flash` | greedy, 1M | **36.0** / 19.1 plain tok/s | **37.2 s** | **22.7 GiB** | 8/8 exact (`session-180`) |
| `osmos-evo-inkling` | T=1.0, 512K kv\_q8 | **36.0** / 16.7 plain tok/s | **86.8 s** | **21.4 GiB** | 8/8 `drafted == plain` |

</details>

### 5. Quality & Optional Add-Ons (`--recur`, `--vision`, `--keep`, `--npu`)

Evaluated end-to-end through `osmos-api` at shipped defaults (**0 HTTP/engine/tool-parse errors across 2,232 items**; 0-ULP identical across plain, inline MTP, and `--dflash2`):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/quality_eval-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/quality_eval-light.png">
  <img alt="Coding, Math, and Tool-Calling Quality at Shipped Defaults" src="docs/charts/quality_eval-light.png">
</picture>

<details>
<summary>Task eval (HumanEval / GSM8K / Agent-Tool-20), 256K–1M multi-needle recall, and XDNA 2 NPU</summary>

#### Objective task evaluation (shipped defaults, `ctx=16384`, `max_tokens=4096`)

| Pack | Parallel / Effort | HumanEval-164 | GSM8K-100 | Agent-Tool-20 | Agg. tok/s (HE / GSM) |
| --- | --- | ---: | ---: | ---: | ---: |
| `osmos-evo-inkling` | P=4 / `high` | **154/164 (93.9%)** | **97/100 (97.0%)** | **19/20 (95.0%)** | 34.2 / 35.6 |
| `qwen4-35b-a3b-q4` | P=8 / `high` | **154/164 (93.9%)**\* | **99/100 (99.0%)** | — | 181.1 / 194.3 |
| `qwen4-35b-a3b-fp8` | P=8 / `high` | **153/164 (93.3%)**\* | **99/100 (99.0%)** | — | 134.1 / 141.6 |
| `hy4-flash` | P=4 / `high` | **153/164 (93.3%)**\* | **98/100 (98.0%)** | **19/20 (95.0%)** | 49.7 / 48.9 |
| `inkling-2-mini` | P=8 / `high` | **151/164 (92.1%)** | **96/100 (96.0%)** | **16/20 (80.0%)** | 148.9 / 140.7 |
| `osmos-evo-1017` | P=4 / `max` | **149/164 (90.9%)**\* | **99/100 (99.0%)** | **17/20 (85.0%)** | 47.6 / 45.2 |
| `qwen38-ud-iq3_xxs` | P=4 / `xhigh` | **148/164 (90.2%)**\* | **97/100 (97.0%)** | **17/20 (85.0%)** | 110.9 / 104.3 |
| `osmos1.7b` | P=8 / `high` | **110/164 (67.1%)** | **94/100 (94.0%)** | **14/20 (70.0%)** | **508.2 / 481.0** |

\*Remaining misses hit the `max_tokens=4096` reasoning cap (100% of finished solutions passed on `hy4-flash`, `osmos-evo-1017`, and `qwen38-ud-iq3_xxs`; `154/158` on `qwen4-q4` and `153/158` on `qwen4-fp8`). On WikiText-2 10K (`q4x_kld`), lossless `qwen4-35b-a3b-fp8` measures **6.3784 PPL** vs `6.3847` on `qwen4-35b-a3b-q4`.

#### Max-context multi-needle recall (10 planted codes + 1 unplanted negative control)

| Pack | Shipped context | Planted | Unplanted | Sustained decode at max depth | Min free RAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hy4-flash` | **1M** (1,014K doc) | **10/10** | **1/1** | 21.45 tok/s | 10.0 GiB |
| `inkling-2-mini` | **1M** (1,014K doc) | **10/10** | **1/1** | 10.68 tok/s | 75.9 GiB |
| `qwen4-35b-a3b-q4` | **1M** (1,036K doc) | **10/10** | **1/1** | 37.81 tok/s | 66.5 GiB |
| `osmos-evo-1017` | **1M** (1,013K doc) | 7/10\*\* | **1/1** | 20.80 tok/s | 7.2 GiB |
| `qwen38-ud-iq3_xxs` | **512K** (508K doc) | **10/10** | **1/1** | 36.45 tok/s | 19.8 GiB |
| `osmos-evo-inkling` | **512K** (511K doc) | **10/10** | **1/1** | 12.61 tok/s | 8.2 GiB |
| `osmos1.7b` | **256K** (250K doc) | **9/10** | **1/1** | **83.70 tok/s** | 113.9 GiB |
| `minicpm5` | **512K** (128K doc) | **10/10** | **1/1** | 37.36 tok/s | 64.7 GiB |

\*\*Teacher-forced recall at 1.04M is **11/11** (`0.955–0.998` prob, `0.0000` unplanted); `effort=max` hits 10/10 at 14.6K & 59.8K.

#### Optional XDNA 2 NPU prompt acceleration (`--npu`, 8K prompt, strictly deterministic)

| Pack | Partition | GPU-only 8K | GPU + XDNA 2 NPU | Determinism |
| --- | --- | ---: | ---: | --- |
| `osmos-evo-1017` | static Bresenham `share=0.08` | 630 tok/s | **646 tok/s (+2.5%)** | identical greedy tokens; `"NPU2"` |
| `qwen38-ud-iq3_xxs` | static Bresenham `share=0.06` | 938 tok/s | **947 tok/s (+1.0%)** | 0 differing bits across splits & `S=2` |
| `osmos1.7b` | static dense `Q8_0` cols `[0, 1024)` | 7,038 tok/s | **7,118 tok/s** (peak **7,164**) | `KL 0.000122`, 0 diffs across splits & `S=2` |

</details>

<details>
<summary>Optional add-on benchmarks: recurrent-depth adapters (<code>--recur</code>), vision (<code>--vision</code>), and load-time expert pruning (<code>--keep</code>)</summary>

#### Recurrent-depth ("looped") adapters (`--recur`, `decode_bench`, 2K/128, 0 hash diffs across `S=1..4` & `drafted == plain`)

| Pack + Adapter | Install flag | Plain `S=1 / S=4` | Drafted `S=1 / S=4` | Draft Acc (`S=1 / S=4`) |
| --- | --- | ---: | ---: | ---: |
| `qwen4-gsq` + Titus (`alesha-v3`, `T=3`) | `--recur titus --dflash2` | `31.3 / 73.8` | **65.1 / 103.7 tok/s** *(MTP: 59.5 / 97.4)* | `65.2% / 74.3%` |
| `qwen4-35b-a3b-q4` + Titus (`alesha-v3`, `T=3`) | `--recur titus` | `25.7 / 68.4` | **40.5 / 101.3 tok/s** | `85.7% / 89.2%` |
| `qwen4-35b-a3b-q4` + Loop4-HC v3.0 Uniform (`T=3`) | `--recur loop4hc` | `26.9 / 57.2` | **39.8 / 75.8 tok/s** | `81.7% / 80.6%` |
| `qwen4-35b-a3b-q4` + Loop4-HC v3.0 Prompt-Split (`T=3`) | `--recur loop4hc --recur-prompt-split` | `26.5 / 56.8` | **41.5 / 75.8 tok/s** | `83.6% / 82.5%` |
| `qwen38-ud-iq3_xxs` + Titus (`alesha-v3`, `T=2` / `T=3`) | `--recur titus` | `21.5 / 47.0` (`16.4 / 37.0`) | **37.2 / 64.5** (**23.4 / 50.3**) | `84.1% / 81.2%` |
| `osmos-evo-1017` + R5-A (`T=2`, stock / `keep=271`) | `--recur` | `13.0 / 34.4` (`15.3 / 37.2`) | **20.3 / 40.1** (**23.6 / 45.2**) | DSpark |

`T = 1` and gate-zeroed adapters match the stock forward **0-ULP bit for bit**.

#### Native GPU Qwen3-VL vision encoder (`--vision`, `Qwen4-35B-A3B` `mmproj-BF16.gguf`, 0-ULP bit-exact text)

| Input | Pixel cap / Merged tokens | CPU prep | GPU encode | Repeat multi-turn `IMG` (LRU cache) |
| --- | --- | ---: | ---: | ---: |
| `300×200` PNG | 1M / 70 | `1.2 ms` | **22.0 ms** | **0.25 ms** |
| `1024×768` PNG | 1M / 768 | `2.8 ms` | **241.7 ms** | — |
| `1920×1080` PNG | 1M / 1,008 | `8.3 ms` | **354.0 ms** | **2.02 ms** (`1.26 ms` Qwen3.8) |
| `3840×2160` PNG | 1M / 1,008 | `21.8 ms` | **353.9 ms** | — |
| `3840×2160` PNG | 4M / 4,080 | `25.0 ms` | **3.04 s** | — |
| `2048×2048` PNG | 4M / 4,096 | `9.3 ms` | **3.08 s** | — |

#### Load-time expert pruning (`--keep`, DeepSeek-V4.1)

| | `osmos-evo-1017` (streamed) | `osmos-evo-1017-fast` (`keep 271`) | `gsq-rco-coder` (192e resident) |
| --- | --- | --- | --- |
| Prefill 16K / 32K / 64K / 128K tok/s | 676 / 704 / 677 / 559 | **759 / 775 / 753 / 670** | 781 / 806 / 780 / 708 |
| Plain decode 16K → 128K tok/s | 17.3 → 8.9 | **19.4 → 19.0** | 21.1 → 20.3 |
| `agent_bench` 4×8 wall | 552 s | **331 s** | **294 s** |
| Agent traces / Wiki10K PPL | **2.476** / **1.876** | 2.512 / 3.368 | 2.733 / 3.637 |
| HumanEval-164, effort `low` | **159** | 157 | 155 |

</details>

---

## How it works

- **Unified paged GPU KV cache (`docs/unified-kv.md`):** all six model families (`ink2`, `q4x`, `lfm3`, `hy4`, `ds4`, `mc5`) and their drafters share one `KvPool` (`512`-token pages) sized to `max_context` by default. Under pool pressure, `osmos-serve` runs a 4-tier manager (LRU `IDLE` eviction into `Slots`, FIFO admission + SRPT prefill pacing, lossless `READING` preemption, and clean single-lane refusal keeping sibling streams bit-exact).
- **Shared expert cache (the membrane) & load-time `--keep`:** dense weights stay in GPU memory while routed experts share one LRU cache auto-sized to available RAM (`--fill`). Hot experts preload from calibration picks; misses stream via `O_DIRECT` scheduled by [libevt](https://github.com/mrsirg97-rgb/libevt). `--keep N` retains only the top `N` experts per layer so pruned models run wholly resident from the same files.
- **Bit-exact unified kernels & phase-aliased memory:** every MoE family decodes routed experts at any batch size through unified int8 `v_dot4` kernels (identical bits on GPU and AVX-512 CPU lane), fused `gate+up+SwiGLU` tiles across `Q8_0`/`Q4_K`/`IQ3_*`/`IQ2_*`/`IQ1_M`, dense matrix-core `mm` with F32 accumulation, and family-specific long-context attention (sparse MLA, DeltaNet+QSA, LSA). Phase-aliased scratch arenas reclaim 0.8–4.4 GiB VRAM per pack.
- **Speculative drafting (MTP, DSpark, DFly2, DFlash2):** all active lanes draft in batched passes (`oseq_draft_all`, up to 16 lanes on Qwen4 DFlash2) with exact state rollback (including DeltaNet recurrence, conv tails, and DFlash2's 2,048-token `DfCursor` KV ring across `mark_load`). Qwen4's inline MTP uses cost-table depth pruning; opt-in `--dflash2` reads llama.cpp `dflash` GGUFs (`hc_mixed` taps) directly over causal F16 WMMA `attn_df16`, a 96K LM-head shortlist, fused conv/norm & large-batch FFN, and wave-register ballot top-k.
- **Recurrent-depth (`--recur`) & native vision (`--vision`):** `--recur` runs looped core passes `T` times through bridge modules + F32 LoRAs with per-pass state slots, optional LoopCD-Hidden, Prompt-Split, and full drafter support (`T=1` matches stock 0-ULP). `--vision` runs Qwen3-VL's `qwen3vl_merger` projector natively on the GPU with torchvision-exact CPU preprocessing and a bounded 128 MiB multi-turn LRU row cache.
- **Compact caches & hardened serving:** FP8/FP4 MLA (DeepSeek), Q8\_0 MLA (Hy4), Q8\_0 KV (Qwen / Ink2 / MiniCPM5), Q4\_0 KV + LSA (`osmos1.7b`), `flock`-guarded atomic `Slots` with batched `slots_dir_sync()`, XDG `v2` fit-hint caching (`--fit-cache`), and zero mutable globals across `osmos-api` and `osmos-serve`.

See [DESIGN.md](DESIGN.md) for architecture notes, kernel derivations, and reverted experiments, and [CHANGELOG.md](CHANGELOG.md) for per-release notes and contributor credits.

---

## Build, test, and reproduce

- **Requirements:** AMD Ryzen AI MAX+ 395 (`gfx1151`), Linux with **ROCm / HIP 7.15+** (tested on HIP 7.15–7.16; avoid ROCm/HIP 7.2, which produces false `f16` range overflows in `mm`), NVMe SSD supporting `O_DIRECT` (`ext4`, `btrfs`, `xfs`). Optional `--npu` requires `amdxdna` + `libxrt-dev`; CPU lane uses AVX-512 VNNI/VBMI.

```sh
make -j16 && make -j16 serve api    # libosmos.a, libosmos_hip.a, bin/osmos-serve, bin/osmos-api
make tests && make asan && make tsan
make api-test && python3 tools/install/test_install.py
make gpu-tests                      # GPU and whole-model bit-exactness tests (exit 77 = skipped)
make bench                          # per-engine microbenchmarks (dbench, q4x_bench, ...)
```

<details>
<summary>Reproduce the benchmarks &amp; project layout</summary>

```sh
powerprofilesctl set performance

# Pure 2K-prompt decode scaling & bit-exactness check (reports both steady & clean aggregate tok/s)
python3 tools/serve/decode_bench.py --config ~/Models/osmos/<pack>/osmos.json \
  --prompts <token dir> --ctx 524288 --streams 1,2,4,8 --modes plain,drafted

# Multi-conversation throughput with SSD slot swaps (1/2/4/8 streams, hash-verified)
python3 tools/serve/throughput_bench.py --config ~/Models/osmos/<pack>/osmos.json \
  --prompts <token dir> --streams 1,2,4,8 --modes plain,drafted

# 4 concurrent agents x 8 turns (add --fast --plain for a ~30s regression check)
python3 tools/serve/agent_bench.py --only osmos --config ~/Models/osmos/<pack>/osmos.json \
  --budget auto --max-tokens 4096 --prompts <token dir>

# Recorded coding session replay (add --fast for an 8-step check)
python3 tools/serve/session_bench.py --fixture <fixture.json> --config ~/Models/osmos/<pack>/osmos.json \
  --pack <pack> --plain [--sampled] [--against <baseline.answers.json>]
```

All four scripts also accept explicit flags (`--model <first shard> [--drafter <path|inline>] [--picks <file>] [--engram <gguf>] [--stream-ngram] [--osmos-flag <flag>]`) without an `osmos.json`. Generate token files for any pack with `bin/osmos-api --tokenize --model <first shard> < text`. Regenerate the README charts into `docs/charts/` with `python3 tools/docs/make_charts.py`.

| Path | Role |
| --- | --- |
| `include/osmos/` | Public C headers, each with its contract in a trailing comment |
| `src/model/`, `src/mem/` | GGUF, weights, Engram, `moe_route`; `KvPool`, expert membrane cache, and `O_DIRECT` readers |
| `src/run/`, `src/ds4/`, `src/q4x/` | Unified engine interface and sizing; DeepSeek forward/drafter; Qwen forward/drafters |
| `src/dflash/`, `src/recur/`, `src/vision/` | Shared DFlash2/DSpark core; recurrent-depth adapters; native GPU vision encoder |
| `src/ink2/`, `src/hy4/`, `src/lfm3/`, `src/mc5/`, `src/lsa/` | Inkling-2, Hy4-flash, LFM3 (`osmos1.7b`), MiniCPM5, and LSA |
| `src/serve/`, `src/text/`, `src/cpu/`, `src/npu/` | Conversation slots; tokenizers & chat templates; AVX-512 CPU lane; XRT NPU |
| `kernels/` | HIP/CUDA-portable kernels (`port.h`) and shared arithmetic contracts (`lane.h`, `quant.h`) |
| `tests/`, `tests/gpu/`, `tests/api/` | Host tests, GPU/whole-model bit-exactness tests, HTTP API tests |
| `oracle/`, `tools/`, `docs/` | Reference forwards; `osmos-api`, `osmos-serve`, installer, benchmarks, and architecture docs |

</details>

## Credits

- **Libraries & references:** [libevt](https://github.com/mrsirg97-rgb/libevt) (MIT), [Project Maya](https://github.com/mw00/project-maya) (MIT, DeepSeek reference `oracle/LICENSE.maya`), [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT, quant formats, IQ grids, `qwen4exp` & `mtmd` references), [vLLM](https://github.com/vllm-project/vllm) (Apache 2.0, DFly2 reference), [Talus](https://github.com/nsbradley88/talus-public) (MIT, cost-table draft depth & vision input design), [stb_image](https://github.com/nothings/stb) (public domain / MIT).
- **Models & drafters:** [DeepSeek](https://github.com/deepseek-ai), [Qwen](https://huggingface.co/Qwen), [OpenBMB](https://huggingface.co/openbmb) (MiniCPM5 & DSpark), [Thinking Machines](https://huggingface.co/thinkingmachines) (Inkling-2), [Liquid AI](https://huggingface.co/LiquidAI) (LFM3-1.7B), [osmos1.7b](https://huggingface.co/mrsirg97-rgb/osmos1.7b), [Tencent](https://huggingface.co/tencent) & [AngelSlim](https://huggingface.co/AngelSlim) (Hy4-flash & DFly2), [z-lab / RadixArk](https://huggingface.co/RadixArk) (DFlash2).
- **Looped adapters, quants & calibration:** [R5-A](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash), [alesha-v3 (Qwen4)](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B), [alesha-v3 (Qwen3.8)](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next), [Loop4-HC v3.0](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B), [unsloth](https://huggingface.co/unsloth), [ISTA-DASLab](https://huggingface.co/ISTA-DASLab) (GSQ-RCO), [PG-19](https://huggingface.co/datasets/deepmind/pg19), [imatrix-calibration](https://huggingface.co/datasets/eaddario/imatrix-calibration).

## Contributing and license

`CONTRIBUTING.md` covers the workflow and measurement discipline; `CHANGELOG.md` covers each release and contributor acknowledgments. MIT (`LICENSE`); third-party material keeps its own license.
