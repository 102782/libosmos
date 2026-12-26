// the attention core (osmos/gpu/attn_core.h, docs/attention-core.md): Inkling's attention byte for byte (ink2_fa,
// ink2_fa16, ink2_fa8, ink2_fa85 - prompts, a step at depth, split decodes and verifies, its f16 out), its bits a
// token's own (a prompt in one step and in three, a decode and its prompt row), and what it refuses, named. seeded
// inputs; every comparison's own mutation checked first
#include "attn_core_test.h"

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/ink2_ops.h"
}

// Inkling-2-Mini's attention: 24 heads over 8 KV heads (GQA 3), dim 128, 16 relative states over 1,024 positions
constexpr uint32_t H = 24, KV = 8, D = 128, R = 16, E = 1024;
constexpr float kScale = 0.08838834764831845f;  // 128^-0.5

enum Kind { KIND_F32, KIND_F16, KIND_KV8, KIND_KV85 };
static const char* kKind[] = {"F32", "f16", "Q8", "Q8 / Q5"};

// a sequence's inputs: K keys (positions key0 ..), T queries (the last T keys)
struct Inputs {
  uint32_t T, K, key0;
  float *q, *rel, *sink, *gate, *rp, *k, *v;
  const void *kc, *vc;  // the cache as the kind stores it
};

static Inputs make(Kind kind, uint32_t T, uint32_t K, uint32_t key0) {
  Inputs in{T, K, key0};
  in.q = up(rnd((size_t) T * H * D, 0.3f)), in.rel = up(rnd((size_t) T * H * R, 0.5f));
  in.sink = up(rnd((size_t) T * H, 1.0f)), in.gate = up(rnd((size_t) T * H * D, 1.0f)), in.rp = up(rnd((size_t) R * E, 0.5f));
  const size_t kv = (size_t) K * KV * D;
  in.k = up(rnd(kv, 1.0f)), in.v = up(rnd(kv, 1.0f));
  if (kind == KIND_F32)
    in.kc = in.k, in.vc = in.v;
  else if (kind == KIND_F16) {
    uint16_t *k16 = dev<uint16_t>(kv), *v16 = dev<uint16_t>(kv);
    HIP_OK(ink2_to_f16(in.k, kv, k16, nullptr) ? hipSuccess : hipErrorUnknown);
    HIP_OK(ink2_to_f16(in.v, kv, v16, nullptr) ? hipSuccess : hipErrorUnknown);
    in.kc = k16, in.vc = v16;
  } else {
    uint8_t *k8 = dev<uint8_t>((size_t) K * KV * INK2_KV8_RECORD), *v8 = dev<uint8_t>((size_t) K * KV * INK2_KV8_RECORD);
    HIP_OK(ink2_to_kv8(in.k, (uint64_t) K * KV, k8, nullptr) ? hipSuccess : hipErrorUnknown);
    const bool ok = kind == KIND_KV8 ? ink2_to_kv8(in.v, (uint64_t) K * KV, v8, nullptr)
                                     : ink2_to_kv5(in.v, (uint64_t) K * KV, v8, nullptr);
    HIP_OK(ok ? hipSuccess : hipErrorUnknown);
    in.kc = k8, in.vc = v8;
  }
  return in;
}

static AttnCoreDesc desc(Kind kind, uint32_t window, uint32_t max_tokens, uint32_t max_keys) {
  AttnCoreDesc d{};
  d.heads = H, d.kv_heads = KV, d.dk = D, d.dv = D;
  d.k_rows = kind == KIND_F32 ? ATTN_ROWS_F32 : kind == KIND_F16 ? ATTN_ROWS_F16 : ATTN_ROWS_KV8;
  d.v_rows = kind == KIND_F32 ? ATTN_ROWS_F32 : kind == KIND_F16 ? ATTN_ROWS_F16 : kind == KIND_KV8 ? ATTN_ROWS_KV8 : ATTN_ROWS_KV5;
  d.window = window, d.scaling = kScale;
  d.term = ATTN_TERM_REL, d.d_rel = R, d.extent = E;
  d.sink = ATTN_SINK_TOKEN, d.gate = ATTN_GATE_VALUE;
  d.max_tokens = max_tokens, d.max_keys = max_keys;
  return d;
}

// Inkling's attention as ink2_fa / fa16 / fa8 / fa85 gave it (0.17.1, before the core replaced them): each case's
// out and, a split decode's, its x16 - FNV-1a of the bytes, inkling()'s cases in order (3 runs the same)
static const uint64_t kInkling[][2] = {
    {0x45e6e50990054e7aull, 0x0000000000000000ull}, // inkling F32 window 0: 37 tokens of 37 keys from 0
    {0xcdb9f02cd5d0a997ull, 0x0000000000000000ull}, // inkling F32 window 0: 1000 tokens of 1000 keys from 0
    {0xfca1b81995b38e09ull, 0x0000000000000000ull}, // inkling F32 window 0: 2968 tokens of 2968 keys from 0
    {0x93275cf880ddbc03ull, 0x0000000000000000ull}, // inkling F32 window 0: 512 tokens of 3008 keys from 0
    {0x9f045f94cfa2641dull, 0x0000000000000000ull}, // inkling F32 window 0: 512 tokens of 1536 keys from 1024
    {0x6388355a692f53e0ull, 0xdfc4543f0fa3c93cull}, // inkling F32 window 0: 3 tokens of 1507 keys from 0
    {0x72aab601f0cbbef0ull, 0x9aeb072ad0259fe4ull}, // inkling F32 window 0: 16 tokens of 1520 keys from 0
    {0xeb32b07235260049ull, 0x0000000000000000ull}, // inkling F32 window 1024: 37 tokens of 37 keys from 0
    {0xe92eb0dcb61f1f9bull, 0x0000000000000000ull}, // inkling F32 window 1024: 1000 tokens of 1000 keys from 0
    {0x1b108d240cf73883ull, 0x0000000000000000ull}, // inkling F32 window 1024: 2968 tokens of 2968 keys from 0
    {0x0791852e2c2f2cabull, 0x0000000000000000ull}, // inkling F32 window 1024: 512 tokens of 3008 keys from 0
    {0xf8235ea1acc1cb7cull, 0x0000000000000000ull}, // inkling F32 window 1024: 512 tokens of 1536 keys from 1024
    {0x291c12c2092cac18ull, 0xf3f2a4793a0cd6b3ull}, // inkling F32 window 1024: 3 tokens of 1507 keys from 0
    {0x88b3fbcf025ed95eull, 0x71379744ff23b90eull}, // inkling F32 window 1024: 16 tokens of 1520 keys from 0
    {0x63688d5f64cecfc2ull, 0x0000000000000000ull}, // inkling f16 window 0: 37 tokens of 37 keys from 0
    {0x5bea49bc354891a7ull, 0x0000000000000000ull}, // inkling f16 window 0: 1000 tokens of 1000 keys from 0
    {0x950afc7d8f53eb05ull, 0x0000000000000000ull}, // inkling f16 window 0: 2968 tokens of 2968 keys from 0
    {0xd5a795ec900dce8full, 0x0000000000000000ull}, // inkling f16 window 0: 512 tokens of 3008 keys from 0
    {0xc533addbdf50b63full, 0x0000000000000000ull}, // inkling f16 window 0: 512 tokens of 1536 keys from 1024
    {0x33c2857f333fb685ull, 0x455d82453fdfc9bbull}, // inkling f16 window 0: 3 tokens of 1507 keys from 0
    {0x5802d0fcec0caafbull, 0x3bf57402b5781262ull}, // inkling f16 window 0: 16 tokens of 1520 keys from 0
    {0x7dcb7a227ed4bd16ull, 0x0000000000000000ull}, // inkling f16 window 1024: 37 tokens of 37 keys from 0
    {0x9e2dcce5abed0b7full, 0x0000000000000000ull}, // inkling f16 window 1024: 1000 tokens of 1000 keys from 0
    {0xc57ba58890e51ed3ull, 0x0000000000000000ull}, // inkling f16 window 1024: 2968 tokens of 2968 keys from 0
    {0xa7b6009753ef9e2aull, 0x0000000000000000ull}, // inkling f16 window 1024: 512 tokens of 3008 keys from 0
    {0x873c624677c158bcull, 0x0000000000000000ull}, // inkling f16 window 1024: 512 tokens of 1536 keys from 1024
    {0xc3e6b56fe89279ffull, 0xe782ac8c281d8579ull}, // inkling f16 window 1024: 3 tokens of 1507 keys from 0
    {0xd910a2bdc0ba825bull, 0x09d6cfa56c00ed10ull}, // inkling f16 window 1024: 16 tokens of 1520 keys from 0
    {0xda6a64f9d308aeeaull, 0x0000000000000000ull}, // inkling Q8 window 0: 37 tokens of 37 keys from 0
    {0x54fdabb0a052a5a2ull, 0x0000000000000000ull}, // inkling Q8 window 0: 1000 tokens of 1000 keys from 0
    {0x83d40b7e712ad45aull, 0x0000000000000000ull}, // inkling Q8 window 0: 2968 tokens of 2968 keys from 0
    {0x6f38b368fac0223bull, 0x0000000000000000ull}, // inkling Q8 window 0: 512 tokens of 3008 keys from 0
    {0xe0ea348bc3ee11ccull, 0x0000000000000000ull}, // inkling Q8 window 0: 512 tokens of 1536 keys from 1024
    {0xfc2aaecab840dd6eull, 0x83704f480765574eull}, // inkling Q8 window 0: 3 tokens of 1507 keys from 0
    {0x02549e1145da487cull, 0x5056180ec6b339eaull}, // inkling Q8 window 0: 16 tokens of 1520 keys from 0
    {0xf73c39d403274560ull, 0x0000000000000000ull}, // inkling Q8 window 1024: 37 tokens of 37 keys from 0
    {0x2405d1b090741921ull, 0x0000000000000000ull}, // inkling Q8 window 1024: 1000 tokens of 1000 keys from 0
    {0xaadfa96c12293f24ull, 0x0000000000000000ull}, // inkling Q8 window 1024: 2968 tokens of 2968 keys from 0
    {0x9032f0e3e426f3b7ull, 0x0000000000000000ull}, // inkling Q8 window 1024: 512 tokens of 3008 keys from 0
    {0x20cc405d0071c1a7ull, 0x0000000000000000ull}, // inkling Q8 window 1024: 512 tokens of 1536 keys from 1024
    {0xa35c5f47a9fdaaecull, 0x15718e3bead207a4ull}, // inkling Q8 window 1024: 3 tokens of 1507 keys from 0
    {0xd187cd70c6523c31ull, 0x87a7161b584ea33bull}, // inkling Q8 window 1024: 16 tokens of 1520 keys from 0
    {0x1d9a448b92339b2eull, 0x0000000000000000ull}, // inkling Q8 / Q5 window 0: 37 tokens of 37 keys from 0
    {0x93e03a09ddea6922ull, 0x0000000000000000ull}, // inkling Q8 / Q5 window 0: 1000 tokens of 1000 keys from 0
    {0xdf9fca411d985061ull, 0x0000000000000000ull}, // inkling Q8 / Q5 window 0: 2968 tokens of 2968 keys from 0
    {0x9fe11ef5c1fc8f42ull, 0x0000000000000000ull}, // inkling Q8 / Q5 window 0: 512 tokens of 3008 keys from 0
    {0x9cf08c5ed3befc9aull, 0x0000000000000000ull}, // inkling Q8 / Q5 window 0: 512 tokens of 1536 keys from 1024
    {0xde7acac04a88ba14ull, 0x5ffe3fa39e280296ull}, // inkling Q8 / Q5 window 0: 3 tokens of 1507 keys from 0
    {0xd7fb654faeec4cf7ull, 0x90e0249a149aa31aull}, // inkling Q8 / Q5 window 0: 16 tokens of 1520 keys from 0
    {0xe2e743ffaed9a5dfull, 0x0000000000000000ull}, // inkling Q8 / Q5 window 1024: 37 tokens of 37 keys from 0
    {0x3d0cc8e1b702cf40ull, 0x0000000000000000ull}, // inkling Q8 / Q5 window 1024: 1000 tokens of 1000 keys from 0
    {0x3cc71cc5d4068c36ull, 0x0000000000000000ull}, // inkling Q8 / Q5 window 1024: 2968 tokens of 2968 keys from 0
    {0x1ee4cb1be1fb379cull, 0x0000000000000000ull}, // inkling Q8 / Q5 window 1024: 512 tokens of 3008 keys from 0
    {0x3a13362594076807ull, 0x0000000000000000ull}, // inkling Q8 / Q5 window 1024: 512 tokens of 1536 keys from 1024
    {0x9f8e32c9305d73a5ull, 0x9747ee07cf46345eull}, // inkling Q8 / Q5 window 1024: 3 tokens of 1507 keys from 0
    {0x140a7ec7e94c1d4bull, 0xb4c5450370024c8eull}, // inkling Q8 / Q5 window 1024: 16 tokens of 1520 keys from 0

};

// the core on the same: tokens t0 .. t0 + n - 1 of the sequence, its keys up to the last of them; nothing (an empty
// vector) when the core is not made or refuses the step
static std::vector<uint8_t> core(Kind kind, uint32_t window, const Inputs& in, uint32_t t0, uint32_t n, bool x16,
                                 std::vector<uint8_t>* x16_out, std::string* why) {
  char err[OSMOS_ERR] = "";
  const AttnCoreDesc d = desc(kind, window, in.T, in.K);
  const uint64_t sb = attn_core_scratch(&d);
  void* scratch = dev<uint8_t>(sb);
  AttnCore* c = attn_core_create(&d, scratch, sb, err);
  if (!c) return (void) hipFree(scratch), *why = err, std::vector<uint8_t>();
  float* out = dev<float>((size_t) n * H * D);
  void* xb = x16 ? (void*) dev<uint16_t>((size_t) 16 * H * D + 4096) : nullptr;
  int32_t* of = dev<int32_t>(1);
  const uint64_t q = (uint64_t) t0 * H * D, r = (uint64_t) t0 * H * R, s = (uint64_t) t0 * H;
  AttnStep st{};
  st.q = in.q + q, st.n_tok = n, st.pos0 = in.key0 + in.K - in.T + t0;
  st.keys.k = in.kc, st.keys.v = in.vc, st.keys.key0 = in.key0, st.keys.n_keys = in.K - in.T + t0 + n;
  st.rel = in.rel + r, st.rel_proj = in.rp, st.sink = in.sink + s, st.gate = in.gate + q;
  st.out = out, st.x16 = xb, st.overflow = x16 ? of : nullptr;
  const bool ok = attn_core_run(c, &st, nullptr);
  std::vector<uint8_t> o;
  if (ok) o = down(out, (size_t) n * H * D * 4);
  else *why = "attn_core_run refused the step";
  if (ok && x16_out) *x16_out = down(xb, (size_t) 16 * H * D * 2);
  attn_core_destroy(c);
  (void) hipFree(out), (void) hipFree(xb), (void) hipFree(of), (void) hipFree(scratch);
  return o;
}

static void free_inputs(Inputs& in) {
  for (void* p : {(void*) in.q, (void*) in.rel, (void*) in.sink, (void*) in.gate, (void*) in.rp, (void*) in.k, (void*) in.v})
    (void) hipFree(p);
  if (in.kc != in.k) (void) hipFree((void*) in.kc), (void) hipFree((void*) in.vc);
}

// the comparisons themselves: a bit flipped in a copy must be caught, its hash too (else every check below proves
// nothing)
static void mutation() {
  std::vector<uint8_t> a(4096, 0x3c), b = a;
  check(same(a, b), "mutation: equal buffers compare the same");
  b[2049] ^= 0x01;
  check(!same(a, b), "mutation: one flipped bit caught");
  check(fnv(a) != fnv(b), "mutation: one flipped bit's hash differs");
}

// Inkling's every format, window, length: the core's out (and a split decode's x16) byte for byte ink2_fa*'s, by
// their hashes (kInkling)
static void inkling() {
  struct Case { uint32_t T, K, key0; };
  const Case cases[] = {{37, 37, 0}, {1000, 1000, 0}, {2968, 2968, 0}, {512, 3008, 0}, {512, 1536, 1024},
                        {1, 1504, 0}, {3, 1507, 0}, {4, 1504, 0}, {16, 1520, 0}};
  size_t n = 0;
  for (int kind = 0; kind < 4; kind++)
    for (uint32_t window : {0u, 1024u})
      for (const Case& c : cases) {
        if ((c.K - c.T) % ATTN_TILE) continue;  // (a step from a whole tile: the engine's)
        Inputs in = make((Kind) kind, c.T, c.K, c.key0);
        const bool split = c.T <= 16;
        std::vector<uint8_t> xc;
        std::string why;
        const std::vector<uint8_t> got = core((Kind) kind, window, in, 0, c.T, split, split ? &xc : nullptr, &why);
        char name[160];
        std::snprintf(name, sizeof name, "inkling %s window %u: %u tokens of %u keys from %u%s", kKind[kind], window, c.T,
                      c.K, c.key0, got.empty() ? (" (" + why + ")").c_str() : "");
        const bool known = n < sizeof kInkling / sizeof *kInkling;
        if (std::getenv("RECORD"))
          std::printf("# {0x%016llxull, 0x%016llxull}, // %s\n", (unsigned long long) fnv(got),
                      (unsigned long long) (split ? fnv(xc) : 0ull), name);
        check(known && !got.empty() && fnv(got) == kInkling[n][0], name);
        if (split) check(known && !got.empty() && fnv(xc) == kInkling[n][1], std::string(name) + ": its x16");
        n++;
        free_inputs(in);
      }
  check(n == sizeof kInkling / sizeof *kInkling, "inkling: every case's hash met");
}

// a token's bits its own: a 600-token prompt in one step and in three (200 each); its last 4 tokens decoded one at a
// time - each row the one-step prompt's
static void own_bits() {
  for (int kind = 0; kind < 4; kind++) {
    Inputs in = make((Kind) kind, 600, 600, 0);
    std::string why;
    const std::vector<uint8_t> whole = core((Kind) kind, 0, in, 0, 600, false, nullptr, &why);
    std::vector<uint8_t> steps, decodes;
    for (uint32_t t0 = 0; t0 < 600 && !whole.empty(); t0 += 200) {
      const std::vector<uint8_t> s = core((Kind) kind, 0, in, t0, 200, false, nullptr, &why);
      steps.insert(steps.end(), s.begin(), s.end());
    }
    for (uint32_t t = 596; t < 600 && !whole.empty(); t++) {
      const std::vector<uint8_t> s = core((Kind) kind, 0, in, t, 1, false, nullptr, &why);
      decodes.insert(decodes.end(), s.begin(), s.end());
    }
    const size_t row = (size_t) H * D * 4;
    const std::vector<uint8_t> tail = whole.empty() ? whole : std::vector<uint8_t>(whole.end() - 4 * row, whole.end());
    check(!whole.empty() && same(whole, steps), std::string("own bits ") + kKind[kind] + ": one step == three (" + why + ")");
    check(!whole.empty() && same(tail, decodes), std::string("own bits ") + kKind[kind] + ": decode == its prompt row (" + why + ")");
    free_inputs(in);
  }
}

// what it does not take, refused at create with the field named; a step past its desc refused at run
static void refusals() {
  struct Bad { const char* field; void (*bend)(AttnCoreDesc*); };
  const Bad bad[] = {
      {"dk", [](AttnCoreDesc* d) { d->dk = 96, d->dv = 96; }},
      {"kv_heads", [](AttnCoreDesc* d) { d->kv_heads = 5; }},             // 24 heads over 5: not a group
      {"group", [](AttnCoreDesc* d) { d->heads = 136, d->kv_heads = 8; }}, // 17 a KV head: past the tile's 16
      {"k_rows", [](AttnCoreDesc* d) { d->k_rows = ATTN_ROWS_KV5; }},       // Q5 keys: none made
      {"d_rel", [](AttnCoreDesc* d) { d->d_rel = 8; }},
      {"window", [](AttnCoreDesc* d) { d->window = 1000; }},               // not a whole tile
      {"max_tokens", [](AttnCoreDesc* d) { d->max_tokens = 0; }},
      {"max_keys", [](AttnCoreDesc* d) { d->max_keys = 1u << 30; }},     // past the scratch it was given
  };
  const AttnCoreDesc good = desc(KIND_KV85, 0, 64, 4096);
  char err[OSMOS_ERR] = "";
  const uint64_t sb = attn_core_scratch(&good);
  void* scratch = dev<uint8_t>(sb);
  AttnCore* c = attn_core_create(&good, scratch, sb, err);
  check(c != nullptr, std::string("refusals: Inkling's own desc made (") + err + ")");
  for (const Bad& b : bad) {
    AttnCoreDesc d = good;
    b.bend(&d);
    err[0] = 0;
    AttnCore* x = attn_core_create(&d, scratch, sb, err);
    check(!x && std::strstr(err, b.field), std::string("refusals: ") + b.field + " refused by name (\"" + err + "\")");
    attn_core_destroy(x);
  }
  if (c) {
    Inputs in = make(KIND_KV85, 64, 64, 0);
    AttnStep st{};
    st.q = in.q, st.n_tok = 65, st.pos0 = 0;  // past max_tokens
    st.keys.k = in.kc, st.keys.v = in.vc, st.keys.key0 = 0, st.keys.n_keys = 64;
    st.rel = in.rel, st.rel_proj = in.rp, st.sink = in.sink, st.gate = in.gate, st.out = in.k;
    check(!attn_core_run(c, &st, nullptr), "refusals: a step past max_tokens");
    st.n_tok = 16, st.keys.key0 = 8;  // key0 off a tile
    check(!attn_core_run(c, &st, nullptr), "refusals: key0 off a tile");
    free_inputs(in);
  }
  attn_core_destroy(c);
  (void) hipFree(scratch);
}

// long-context 2-pass interior + tail (G=3 Mini & G=6 Small, f16 / Q8 / Q85, unaligned pos0=16 and non-tile n_tok=301):
// byte-for-byte identical to split decode (which takes fa_split_many_kernel, never fa_interior_kernel)
static void two_pass_long() {
  const uint32_t n_tok = 301, n_keys = 2605, key0 = 16;  // base=2304, lim=1280, abs_end=1280 -> end_keys=1264 (>= 256)
  for (uint32_t heads : {24u, 48u})
    for (int kind = KIND_F16; kind <= KIND_KV85; kind++) {
      const size_t qn = (size_t) n_tok * heads * D, kv = (size_t) n_keys * KV * D;
      float *q = up(rnd(qn, 0.3f)), *rel = up(rnd((size_t) n_tok * heads * R, 0.5f));
      float *sink = up(rnd((size_t) n_tok * heads, 1.0f)), *gate = up(rnd(qn, 1.0f)), *rp = up(rnd((size_t) R * E, 0.5f));
      float *kf = up(rnd(kv, 1.0f)), *vf = up(rnd(kv, 1.0f));
      const void *kc = nullptr, *vc = nullptr;
      if (kind == KIND_F16) {
        uint16_t *k16 = dev<uint16_t>(kv), *v16 = dev<uint16_t>(kv);
        HIP_OK(ink2_to_f16(kf, kv, k16, nullptr) ? hipSuccess : hipErrorUnknown);
        HIP_OK(ink2_to_f16(vf, kv, v16, nullptr) ? hipSuccess : hipErrorUnknown);
        kc = k16, vc = v16;
      } else {
        uint8_t *k8 = dev<uint8_t>((size_t) n_keys * KV * INK2_KV8_RECORD),
                *v8 = dev<uint8_t>((size_t) n_keys * KV * INK2_KV8_RECORD);
        HIP_OK(ink2_to_kv8(kf, (uint64_t) n_keys * KV, k8, nullptr) ? hipSuccess : hipErrorUnknown);
        const bool ok = kind == KIND_KV8 ? ink2_to_kv8(vf, (uint64_t) n_keys * KV, v8, nullptr)
                                         : ink2_to_kv5(vf, (uint64_t) n_keys * KV, v8, nullptr);
        HIP_OK(ok ? hipSuccess : hipErrorUnknown);
        kc = k8, vc = v8;
      }
      AttnCoreDesc d = desc((Kind) kind, 0, n_tok, n_keys);
      d.heads = heads;
      char err[OSMOS_ERR] = "";
      const uint64_t sb = attn_core_scratch(&d);
      void* scratch = dev<uint8_t>(sb);
      AttnCore* c = attn_core_create(&d, scratch, sb, err);
      float* out = dev<float>(qn);
      AttnStep st{};
      st.q = q, st.n_tok = n_tok, st.pos0 = key0 + n_keys - n_tok;
      st.keys.k = kc, st.keys.v = vc, st.keys.key0 = key0, st.keys.n_keys = n_keys;
      st.rel = rel, st.rel_proj = rp, st.sink = sink, st.gate = gate, st.out = out;
      const bool ok_whole = c && attn_core_run(c, &st, nullptr);
      const std::vector<uint8_t> whole = ok_whole ? down(out, qn * 4) : std::vector<uint8_t>();
      // verify first, middle, and last rows against 1-token split decode (0-ULP byte-for-byte)
      bool ok_dec = ok_whole;
      const size_t row = (size_t) heads * D * 4;
      for (uint32_t t : {0u, 127u, 128u, n_tok - 1}) {
        AttnStep ds = st;
        ds.q = q + (uint64_t) t * heads * D, ds.rel = rel + (uint64_t) t * heads * R;
        ds.sink = sink + (uint64_t) t * heads, ds.gate = gate + (uint64_t) t * heads * D;
        ds.n_tok = 1, ds.pos0 = key0 + n_keys - n_tok + t, ds.keys.n_keys = n_keys - n_tok + t + 1;
        if (!c || !attn_core_run(c, &ds, nullptr)) { ok_dec = false; break; }
        const std::vector<uint8_t> got = down(out, row);
        const std::vector<uint8_t> want(whole.begin() + t * row, whole.begin() + (t + 1) * row);
        if (!same(got, want)) { ok_dec = false; break; }
      }
      char name[128];
      std::snprintf(name, sizeof name, "two_pass_long H=%u %s pos0=%u n=%u K=%u == split decode", heads, kKind[kind],
                    key0, n_tok, n_keys);
      check(ok_dec, name);
      attn_core_destroy(c);
      for (void* p : {(void*) q, (void*) rel, (void*) sink, (void*) gate, (void*) rp, (void*) kf, (void*) vf,
                      (void*) kc, (void*) vc, (void*) out, scratch})
        (void) hipFree(p);
    }
}

// paged block_table: shuffled non-contiguous pages (256 & 512) bit-for-bit identical to contiguous across all
// ATTN_BLOCK_TOKENS paths: fa_kernel (F32/F16/Q8/Q85), fa_interior_kernel + fa_tail_kernel (H=24 & H=48, key0=0 &
// key0=16), fa_split_many_kernel single & multi-step attn_core_run_many (including x16), plus refusals
static void paged() {
  auto row_bytes_k = [](Kind kind) -> uint64_t {
    return kind == KIND_F32 ? (uint64_t) KV * D * 4 : kind == KIND_F16 ? (uint64_t) KV * D * 2
                                                                        : (uint64_t) KV * ATTN_KV8_RECORD;
  };
  auto row_bytes_v = [](Kind kind) -> uint64_t {
    return kind == KIND_F32 ? (uint64_t) KV * D * 4 : kind == KIND_F16 ? (uint64_t) KV * D * 2
           : kind == KIND_KV8 ? (uint64_t) KV * ATTN_KV8_RECORD : (uint64_t) KV * ATTN_KV5_RECORD;
  };

  // 1. fa_kernel (prompt) & fa_split_many_kernel (decode/verify + x16) for all 4 kinds, page_size 256 & 512
  for (uint32_t ps : {256u, 512u})
    for (int kind = 0; kind < 4; kind++) {
      struct Case { uint32_t T, K, key0; };
      for (const Case& c : {Case{300, 1200, 0}, Case{1, 1504, 0}, Case{4, 1504, 0}}) {
        Inputs in = make((Kind) kind, c.T, c.K, c.key0);
        const bool split = c.T <= 16;
        std::vector<uint8_t> xc_ref, xc_pg;
        std::string why;
        const std::vector<uint8_t> ref = core((Kind) kind, 0, in, 0, c.T, split, split ? &xc_ref : nullptr, &why);
        PagedCopy pk = make_paged(in.kc, c.key0, c.K, row_bytes_k((Kind) kind), ps, 11 + kind);
        PagedCopy pv = make_paged(in.vc, c.key0, c.K, row_bytes_v((Kind) kind), ps, 11 + kind);
        AttnCoreDesc d = desc((Kind) kind, 0, c.T, c.K);
        d.page_size = ps;
        char err[OSMOS_ERR] = "";
        const uint64_t sb = attn_core_scratch(&d);
        void* scratch = dev<uint8_t>(sb);
        AttnCore* ac = attn_core_create(&d, scratch, sb, err);
        float* out = dev<float>((size_t) c.T * H * D);
        void* xb = split ? (void*) dev<uint16_t>((size_t) 16 * H * D + 4096) : nullptr;
        int32_t* of = dev<int32_t>(1);
        AttnStep st{};
        st.q = in.q, st.n_tok = c.T, st.pos0 = c.key0 + c.K - c.T;
        st.keys.k = pk.pool, st.keys.v = pv.pool, st.keys.key0 = c.key0, st.keys.n_keys = c.K;
        st.keys.block_table = pk.d_pages;
        st.rel = in.rel, st.rel_proj = in.rp, st.sink = in.sink, st.gate = in.gate;
        st.out = out, st.x16 = xb, st.overflow = split ? of : nullptr;
        const bool ok = ac && attn_core_run(ac, &st, nullptr);
        const std::vector<uint8_t> got = ok ? down(out, (size_t) c.T * H * D * 4) : std::vector<uint8_t>();
        if (ok && split) xc_pg = down(xb, (size_t) 16 * H * D * 2);
        char name[160];
        std::snprintf(name, sizeof name, "paged ps=%u %s T=%u K=%u == contiguous%s", ps, kKind[kind], c.T, c.K,
                      ok ? "" : (std::string(" (") + err + ")").c_str());
        check(ok && !ref.empty() && same(ref, got), name);
        if (split) check(ok && !xc_ref.empty() && same(xc_ref, xc_pg), std::string(name) + " (x16)");
        attn_core_destroy(ac);
        for (void* p : {(void*) out, xb, (void*) of, scratch}) (void) hipFree(p);
        free_paged(pk), free_paged(pv), free_inputs(in);
      }
    }

  // 2. fa_interior_kernel<..., true> + fa_tail_kernel for H=24 & H=48, F16/Q8/Q85, key0=0 & key0=16, page_size 256 & 512
  for (uint32_t ps : {256u, 512u})
    for (uint32_t key0 : {0u, 16u})
      for (uint32_t heads : {24u, 48u})
        for (int kind = KIND_F16; kind <= KIND_KV85; kind++) {
          const uint32_t n_tok = 301, n_keys = 2605;
          const size_t qn = (size_t) n_tok * heads * D, kv = (size_t) n_keys * KV * D;
          float *q = up(rnd(qn, 0.3f)), *rel = up(rnd((size_t) n_tok * heads * R, 0.5f));
          float *sink = up(rnd((size_t) n_tok * heads, 1.0f)), *gate = up(rnd(qn, 1.0f)), *rp = up(rnd((size_t) R * E, 0.5f));
          float *kf = up(rnd(kv, 1.0f)), *vf = up(rnd(kv, 1.0f));
          const void *kc = nullptr, *vc = nullptr;
          if (kind == KIND_F16) {
            uint16_t *k16 = dev<uint16_t>(kv), *v16 = dev<uint16_t>(kv);
            HIP_OK(ink2_to_f16(kf, kv, k16, nullptr) ? hipSuccess : hipErrorUnknown);
            HIP_OK(ink2_to_f16(vf, kv, v16, nullptr) ? hipSuccess : hipErrorUnknown);
            kc = k16, vc = v16;
          } else {
            uint8_t *k8 = dev<uint8_t>((size_t) n_keys * KV * INK2_KV8_RECORD),
                    *v8 = dev<uint8_t>((size_t) n_keys * KV * (kind == KIND_KV8 ? ATTN_KV8_RECORD : ATTN_KV5_RECORD));
            HIP_OK(ink2_to_kv8(kf, (uint64_t) n_keys * KV, k8, nullptr) ? hipSuccess : hipErrorUnknown);
            const bool ok = kind == KIND_KV8 ? ink2_to_kv8(vf, (uint64_t) n_keys * KV, v8, nullptr)
                                             : ink2_to_kv5(vf, (uint64_t) n_keys * KV, v8, nullptr);
            HIP_OK(ok ? hipSuccess : hipErrorUnknown);
            kc = k8, vc = v8;
          }
          PagedCopy pk = make_paged(kc, key0, n_keys, row_bytes_k((Kind) kind), ps, 71 + heads + kind);
          PagedCopy pv = make_paged(vc, key0, n_keys, row_bytes_v((Kind) kind), ps, 71 + heads + kind);
          AttnCoreDesc dc = desc((Kind) kind, 0, n_tok, n_keys);
          dc.heads = heads;
          AttnCoreDesc dp = dc;
          dp.page_size = ps;
          const uint64_t sb = attn_core_scratch(&dc);
          void* scratch = dev<uint8_t>(sb);
          char errc[OSMOS_ERR] = "", errp[OSMOS_ERR] = "";
          AttnCore *cc = attn_core_create(&dc, scratch, sb, errc), *cp = attn_core_create(&dp, scratch, sb, errp);
          float *oc = dev<float>(qn), *op = dev<float>(qn);
          AttnStep st{};
          st.q = q, st.n_tok = n_tok, st.pos0 = key0 + n_keys - n_tok;
          st.keys.k = kc, st.keys.v = vc, st.keys.key0 = key0, st.keys.n_keys = n_keys;
          st.rel = rel, st.rel_proj = rp, st.sink = sink, st.gate = gate, st.out = oc;
          const bool okc = cc && attn_core_run(cc, &st, nullptr);
          const std::vector<uint8_t> ref = okc ? down(oc, qn * 4) : std::vector<uint8_t>();
          st.keys.k = pk.pool, st.keys.v = pv.pool, st.keys.block_table = pk.d_pages, st.out = op;
          const bool okp = cp && attn_core_run(cp, &st, nullptr);
          const std::vector<uint8_t> got = okp ? down(op, qn * 4) : std::vector<uint8_t>();
          char name[160];
          std::snprintf(name, sizeof name, "paged two_pass ps=%u key0=%u H=%u %s == contiguous", ps, key0, heads,
                        kKind[kind]);
          check(okc && okp && same(ref, got), name);
          attn_core_destroy(cc), attn_core_destroy(cp);
          free_paged(pk), free_paged(pv);
          for (void* p : {(void*) q, (void*) rel, (void*) sink, (void*) gate, (void*) rp, (void*) kf, (void*) vf,
                          (void*) kc, (void*) vc, (void*) oc, (void*) op, scratch})
            (void) hipFree(p);
        }

  // 3. attn_core_run_many with 2 independent paged sequences (different lengths & shuffled tables)
  {
    Inputs a = make(KIND_KV85, 3, 1300, 0), b = make(KIND_KV85, 1, 700, 0);
    PagedCopy pka = make_paged(a.kc, 0, a.K, row_bytes_k(KIND_KV85), 512, 101);
    PagedCopy pva = make_paged(a.vc, 0, a.K, row_bytes_v(KIND_KV85), 512, 101);
    PagedCopy pkb = make_paged(b.kc, 0, b.K, row_bytes_k(KIND_KV85), 512, 202);
    PagedCopy pvb = make_paged(b.vc, 0, b.K, row_bytes_v(KIND_KV85), 512, 202);
    std::string why;
    const std::vector<uint8_t> ref_a = core(KIND_KV85, 0, a, 0, a.T, false, nullptr, &why);
    Inputs b2 = b;
    b2.rp = a.rp;
    const std::vector<uint8_t> ref_b2 = core(KIND_KV85, 0, b2, 0, b2.T, false, nullptr, &why);
    AttnCoreDesc d = desc(KIND_KV85, 0, 16, 2048);
    d.page_size = 512;
    const uint64_t sb = attn_core_scratch(&d) * 2;
    void* scratch = dev<uint8_t>(sb);
    char err[OSMOS_ERR] = "";
    AttnCore* ac = attn_core_create(&d, scratch, sb, err);
    float *oa = dev<float>((size_t) a.T * H * D), *ob = dev<float>((size_t) b.T * H * D);
    AttnStep steps[2] = {};
    steps[0].q = a.q, steps[0].n_tok = a.T, steps[0].pos0 = a.K - a.T, steps[0].rel = a.rel, steps[0].rel_proj = a.rp,
    steps[0].sink = a.sink, steps[0].gate = a.gate, steps[0].out = oa;
    steps[0].keys.k = pka.pool, steps[0].keys.v = pva.pool, steps[0].keys.n_keys = a.K,
    steps[0].keys.block_table = pka.d_pages;
    steps[1].q = b.q, steps[1].n_tok = b.T, steps[1].pos0 = b.K - b.T, steps[1].rel = b.rel, steps[1].rel_proj = a.rp,
    steps[1].sink = b.sink, steps[1].gate = b.gate, steps[1].out = ob;
    steps[1].keys.k = pkb.pool, steps[1].keys.v = pvb.pool, steps[1].keys.n_keys = b.K,
    steps[1].keys.block_table = pkb.d_pages;
    const bool ok = ac && attn_core_run_many(ac, steps, 2, nullptr);
    check(ok && same(ref_a, down(oa, (size_t) a.T * H * D * 4)), "paged run_many seq A == contiguous");
    check(ok && same(ref_b2, down(ob, (size_t) b.T * H * D * 4)), "paged run_many seq B == contiguous");
    attn_core_destroy(ac);
    (void) hipFree(oa), (void) hipFree(ob), (void) hipFree(scratch);
    free_paged(pka), free_paged(pva), free_paged(pkb), free_paged(pvb);
    free_inputs(a), free_inputs(b);
  }

  // 4. paged refusals
  {
    const AttnCoreDesc good = desc(KIND_KV85, 0, 64, 4096);
    const uint64_t sb = attn_core_scratch(&good);
    void* scratch = dev<uint8_t>(sb);
    char err[OSMOS_ERR] = "";
    for (uint32_t bad_ps : {100u, 128u, 300u}) {
      AttnCoreDesc d = good;
      d.page_size = bad_ps;
      err[0] = 0;
      AttnCore* x = attn_core_create(&d, scratch, sb, err);
      check(!x && std::strstr(err, "page_size"), std::string("paged refusal bad page_size=") + std::to_string(bad_ps));
      attn_core_destroy(x);
    }
    {
      AttnCoreDesc d = good;
      d.page_size = 512, d.slots = 1024;
      err[0] = 0;
      AttnCore* x = attn_core_create(&d, scratch, sb, err);
      check(!x && std::strstr(err, "page_size"), "paged refusal page_size with slots");
      attn_core_destroy(x);
    }
    // missing block_table when page_size != 0, and unexpected block_table when page_size == 0
    AttnCoreDesc dp = good;
    dp.page_size = 512;
    AttnCore *cp = attn_core_create(&dp, scratch, sb, err), *cc = attn_core_create(&good, scratch, sb, err);
    Inputs in = make(KIND_KV85, 16, 64, 0);
    int32_t* dummy_bt = dev<int32_t>(4);
    AttnStep st{};
    st.q = in.q, st.n_tok = 16, st.pos0 = 48, st.rel = in.rel, st.rel_proj = in.rp, st.sink = in.sink,
    st.gate = in.gate, st.out = in.k;
    st.keys.k = in.kc, st.keys.v = in.vc, st.keys.n_keys = 64;
    check(cp && !attn_core_run(cp, &st, nullptr), "paged refusal missing block_table");
    st.keys.block_table = dummy_bt;
    check(cc && !attn_core_run(cc, &st, nullptr), "paged refusal unexpected block_table on unpaged core");
    attn_core_destroy(cp), attn_core_destroy(cc);
    {  // invalid scaling (0, -1, NaN, +Inf) refused; ATTN_BLOCK_TOKENS gate mismatch refused
      for (float bad_sc : {0.0f, -1.0f, (float) NAN, (float) INFINITY}) {
        AttnCoreDesc ds = good;
        ds.scaling = bad_sc;
        err[0] = 0;
        AttnCore* xs = attn_core_create(&ds, scratch, sb, err);
        check(!xs && err[0], "refusal invalid scaling");
        attn_core_destroy(xs);
      }
      AttnCoreDesc dg = good;
      dg.gate = ATTN_GATE_VALUE;
      AttnCore* cg = attn_core_create(&dg, scratch, sb, err);
      AttnStep sg = st;
      sg.keys.block_table = nullptr;
      sg.gate = nullptr;
      check(cg && !attn_core_run(cg, &sg, nullptr), "refusal missing gate on ATTN_GATE_VALUE");
      attn_core_destroy(cg);
    }
    (void) hipFree(dummy_bt), (void) hipFree(scratch);
    free_inputs(in);
  }
}

int main() {
  mutation();
  inkling();
  own_bits();
  refusals();
  two_pass_long();
  paged();
  std::printf("attn_core: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
