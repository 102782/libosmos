// the attention core on the drafters' blocks (attn_core.h's ATTN_BLOCK_DRAFT; docs/attention-core.md C3): a block's
// queries against the ring's context and the block's own keys, not causal - each byte for byte its family's kernel as
// its caller called it: Inkling's MTP (an f16 ring: ink2_mtp_attn - 48 heads over 8, a block of 8, one span and many,
// a window over a ring that wraps) and Qwen's DFlash (an F32 ring: q4x_df_attn - 32 heads over 8, a block of 16, its
// window either way); and what it refuses
#include "attn_core_test.h"

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/ink2_ops.h"
#include "osmos/gpu/q4x_ops.h"
}

static const uint32_t kD = 128;

struct Shape {
  const char* name;
  uint32_t H, KH, nq;
  bool f16;  // the ring's rows: f16 (Inkling's MTP) or F32 (Qwen's DFlash)
};
static const Shape kMtp = {"MTP", 48, 8, 8, true}, kDf = {"DFlash", 32, 8, 16, false};

struct Case {
  int32_t pos0, from;
  uint32_t ring, window;
};

static AttnCoreDesc desc(const Shape& sh, const Case& c) {
  AttnCoreDesc d{};
  d.heads = sh.H, d.kv_heads = sh.KH, d.dk = d.dv = kD, d.k_rows = d.v_rows = sh.f16 ? ATTN_ROWS_F16 : ATTN_ROWS_F32;
  d.window = c.window, d.slots = c.ring, d.scaling = 1.0f / std::sqrt((float) kD), d.term = ATTN_TERM_NONE;
  d.sink = ATTN_SINK_NONE, d.gate = ATTN_GATE_NONE, d.block = ATTN_BLOCK_DRAFT, d.max_tokens = sh.nq;
  d.max_keys = c.ring + sh.nq;
  return d;
}

// the case's out's bytes, through the core; empty when refused
static std::vector<uint8_t> run(const Shape& sh, const Case& c, std::string* why) {
  const uint32_t row = sh.KH * kD;
  float *q = up(rnd((size_t) sh.nq * sh.H * kD, 1.0f)), *kb = up(rnd((size_t) sh.nq * row, 1.0f)),
        *vb = up(rnd((size_t) sh.nq * row, 1.0f)), *out = dev<float>((size_t) sh.nq * sh.H * kD);
  const std::vector<float> kr = rnd((size_t) c.ring * row, 1.0f), vr = rnd((size_t) c.ring * row, 1.0f);
  void *dkr, *dvr;
  if (sh.f16) {
    std::vector<_Float16> k16(kr.size()), v16(vr.size());
    for (size_t i = 0; i < kr.size(); i++) k16[i] = (_Float16) kr[i], v16[i] = (_Float16) vr[i];
    dkr = dev<uint16_t>(k16.size()), dvr = dev<uint16_t>(v16.size());
    HIP_OK(hipMemcpy(dkr, k16.data(), k16.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dvr, v16.data(), v16.size() * 2, hipMemcpyHostToDevice));
  } else {
    dkr = up(kr), dvr = up(vr);
  }
  const size_t ob = (size_t) sh.nq * sh.H * kD * 4;
  HIP_OK(hipMemset(out, 0x7f, ob));
  std::vector<uint8_t> o;
  const AttnCoreDesc d = desc(sh, c);
  const uint64_t sb = attn_core_scratch(&d);
  void* scratch = sb ? dev<uint8_t>(sb) : nullptr;
  char err[OSMOS_ERR] = "";
  AttnCore* core = attn_core_create(&d, scratch, sb, err);
  if (!core)
    *why = err;
  else {
    AttnStep st{};
    st.q = q, st.n_tok = sh.nq, st.pos0 = (uint32_t) c.pos0, st.out = out;
    st.keys.k = dkr, st.keys.v = dvr, st.keys.key0 = (uint32_t) c.from, st.keys.own_k = kb, st.keys.own_v = vb;
    if (attn_core_run(core, &st, nullptr)) o = down(out, ob); else *why = "attn_core_run refused the step";
  }
  attn_core_destroy(core);
  (void) hipFree(scratch);
  (void) hipFree(q), (void) hipFree(kb), (void) hipFree(vb), (void) hipFree(out), (void) hipFree(dkr), (void) hipFree(dvr);
  return o;
}

// each case's output as its family's kernel gave it (before the core took its code: FNV-1a of the bytes, the cases'
// order below, 3 runs the same)
static const uint64_t kWas[] = {
    0x24a78c1e2611a2f2ull, // MTP: 700 keys back, window 0
    0xd6055eeb9a494b9cull, // MTP: 19963 keys back, window 0
    0xc74a776a7a83dbd1ull, // MTP: 1040 keys back, window 1031
    0x005429f0a6e3ea4eull, // DFlash: 300 keys back, window 4096
    0xecb8a0d63bbd7aaeull, // DFlash: 2048 keys back, window 4096
    0xce9089b577c8ac86ull, // DFlash: 2000 keys back, window 700

};
static size_t g_case = 0;
static void compare(const std::string& what, const std::vector<uint8_t>& got, const std::string& why) {
  const size_t i = g_case++;
  if (std::getenv("RECORD")) std::printf("# 0x%016llxull, // %s\n", (unsigned long long) fnv(got), what.c_str());
  check(!got.empty() && i < sizeof kWas / sizeof *kWas && fnv(got) == kWas[i], what + (got.empty() ? " (" + why + ")" : ""));
}

static void refusals() {
  const AttnCoreDesc d = desc(kMtp, {700, 0, 1024, 0});
  const uint64_t sb = attn_core_scratch(&d);
  void* scratch = dev<uint8_t>(sb);
  char err[OSMOS_ERR] = "";
  AttnCore* c = attn_core_create(&d, scratch, sb, err);
  check(c != nullptr, std::string("draft refusals: the MTP's desc made (") + err + ")");
  attn_core_destroy(c);
  struct Bad { const char* field; void (*bend)(AttnCoreDesc*); };
  const Bad bad[] = {
      {"dk", [](AttnCoreDesc* x) { x->dk = x->dv = 256; }},
      {"kv_heads", [](AttnCoreDesc* x) { x->heads = 50; }},
      {"max_tokens", [](AttnCoreDesc* x) { x->max_tokens = 9; }},  // 9 x 6 rows past the MTP's 48
      {"k_rows", [](AttnCoreDesc* x) { x->k_rows = x->v_rows = ATTN_ROWS_Q8_0; }},
      {"sink", [](AttnCoreDesc* x) { x->sink = ATTN_SINK_HEAD; }},
      {"slots", [](AttnCoreDesc* x) { x->slots = 0; }},
      {"window", [](AttnCoreDesc* x) { x->k_rows = x->v_rows = ATTN_ROWS_F32, x->window = 0; }},  // DFlash's: at least the block
      {"causal", [](AttnCoreDesc* x) { x->causal = true; }},  // causal refused on MTP f16 ring (window == 0)
      {"causal", [](AttnCoreDesc* x) { x->slots = 0, x->page_size = 512, x->causal = true; }},  // causal refused on paged MTP
  };
  for (const Bad& b : bad) {
    AttnCoreDesc x = d;
    b.bend(&x);
    err[0] = 0;
    AttnCore* y = attn_core_create(&x, scratch, sb, err);
    check(!y && std::strstr(err, b.field), std::string("draft refusals: ") + b.field + " refused by name (\"" + err + "\")");
    attn_core_destroy(y);
  }
  (void) hipFree(scratch);
}

// paged Inkling MTP full layer (slots=0, page_size=512): single attn_core_run (short & long context) and
// multi-seq attn_core_run_many, 0-ULP vs contiguous ring, plus paged refusals
static void paged() {
  const uint32_t row = kMtp.KH * kD;
  const uint64_t row_bytes = (uint64_t) row * sizeof(uint16_t);
  for (const Case& c : {Case{700, 0, 1024, 0}, Case{2400, 37, 4096, 0}}) {
    float *q = up(rnd((size_t) kMtp.nq * kMtp.H * kD, 1.0f)), *kb = up(rnd((size_t) kMtp.nq * row, 1.0f)),
          *vb = up(rnd((size_t) kMtp.nq * row, 1.0f)), *oc = dev<float>((size_t) kMtp.nq * kMtp.H * kD),
          *op = dev<float>((size_t) kMtp.nq * kMtp.H * kD);
    const std::vector<float> kr = rnd((size_t) c.ring * row, 1.0f), vr = rnd((size_t) c.ring * row, 1.0f);
    std::vector<_Float16> k16(kr.size()), v16(vr.size());
    for (size_t i = 0; i < kr.size(); i++) k16[i] = (_Float16) kr[i], v16[i] = (_Float16) vr[i];
    uint16_t *dkr = dev<uint16_t>(k16.size()), *dvr = dev<uint16_t>(v16.size());
    HIP_OK(hipMemcpy(dkr, k16.data(), k16.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dvr, v16.data(), v16.size() * 2, hipMemcpyHostToDevice));
    PagedCopy pk = make_paged(dkr, 0, (uint32_t) c.pos0, row_bytes, 512, 211 + c.pos0);
    PagedCopy pv = make_paged(dvr, 0, (uint32_t) c.pos0, row_bytes, 512, 211 + c.pos0);
    AttnCoreDesc dc = desc(kMtp, c), dp = dc;
    dp.slots = 0, dp.page_size = 512;
    const uint64_t sb = attn_core_scratch(&dc) * 2;
    void* scratch = dev<uint8_t>(sb);
    char ec[OSMOS_ERR] = "", ep[OSMOS_ERR] = "";
    AttnCore *cc = attn_core_create(&dc, scratch, sb, ec), *cp = attn_core_create(&dp, scratch, sb, ep);
    const size_t ob = (size_t) kMtp.nq * kMtp.H * kD * 4;
    AttnStep st{};
    st.q = q, st.n_tok = kMtp.nq, st.pos0 = (uint32_t) c.pos0, st.out = oc;
    st.keys.k = dkr, st.keys.v = dvr, st.keys.key0 = (uint32_t) c.from, st.keys.own_k = kb, st.keys.own_v = vb;
    const bool okc = cc && attn_core_run(cc, &st, nullptr);
    const std::vector<uint8_t> ref = okc ? down(oc, ob) : std::vector<uint8_t>();
    st.keys.k = pk.pool, st.keys.v = pv.pool, st.keys.block_table = pk.d_pages, st.out = op;
    const bool okp = cp && attn_core_run(cp, &st, nullptr);
    const std::vector<uint8_t> got = okp ? down(op, ob) : std::vector<uint8_t>();
    check(okc && okp && same(ref, got),
          std::string("MTP paged pos0=") + std::to_string(c.pos0) + " == contiguous");
    // multi-seq attn_core_run_many with 2 copies (one at c.pos0, one shorter at 600)
    float* op2 = dev<float>((size_t) kMtp.nq * kMtp.H * kD);
    AttnStep st2 = st;
    st2.pos0 = 600, st2.keys.key0 = 0, st2.out = oc;
    st2.keys.k = dkr, st2.keys.v = dvr, st2.keys.block_table = nullptr;
    const bool okc2 = cc && attn_core_run(cc, &st2, nullptr);
    const std::vector<uint8_t> ref2 = okc2 ? down(oc, ob) : std::vector<uint8_t>();
    AttnStep many[2] = {st, st2};
    many[1].keys.k = pk.pool, many[1].keys.v = pv.pool, many[1].keys.block_table = pk.d_pages, many[1].out = op2;
    HIP_OK(hipMemset(op, 0x7f, ob));
    HIP_OK(hipMemset(op2, 0x7f, ob));
    const bool okm = cp && attn_core_run_many(cp, many, 2, nullptr);
    check(okm && same(ref, down(op, ob)) && same(ref2, down(op2, ob)),
          std::string("MTP paged run_many pos0=") + std::to_string(c.pos0));
    attn_core_destroy(cc), attn_core_destroy(cp);
    free_paged(pk), free_paged(pv);
    for (void* p : {(void*) q, (void*) kb, (void*) vb, (void*) oc, (void*) op, (void*) op2, (void*) dkr, (void*) dvr,
                    scratch})
      (void) hipFree(p);
  }
  // refusals: DFlash paged refused, MTP slots + page_size refused
  {
    AttnCoreDesc d = desc(kDf, {300, 0, 2048, 4096});
    d.slots = 0, d.page_size = 512;
    char err[OSMOS_ERR] = "";
    check(!attn_core_create(&d, nullptr, 0, err) && std::strstr(err, "page_size"), "DFlash paged refusal");
    AttnCoreDesc m = desc(kMtp, {700, 0, 1024, 0});
    m.page_size = 512;
    const uint64_t sb = attn_core_scratch(&m);
    void* scratch = dev<uint8_t>(sb);
    err[0] = 0;
    check(!attn_core_create(&m, scratch, sb, err) && std::strstr(err, "page_size"), "MTP slots + page_size refusal");
    (void) hipFree(scratch);
  }
}

// DSpark's GQA-16 f16 ring (attn_df16) over many lanes with the f16 side output: a block of 9 over 13 lanes is 117
// queries, the x16 padded to 128 rows - the merges' batch (64) fills on a pad row, so the last launch holds pads alone
// (0.25.2 launched its parts with an empty grid there: refused). each lane's out the bits of its own run, the pads 0
static void df16_x16_pads() {
  const uint32_t H = 32, KH = 2, B = 9, lanes = 13, ring = 4096, row = KH * kD, qc = H * kD;
  const uint32_t rows16 = (lanes * B + 15) / 16 * 16;
  AttnCoreDesc d{};
  d.heads = H, d.kv_heads = KH, d.dk = d.dv = kD, d.k_rows = d.v_rows = ATTN_ROWS_F16;
  d.window = ring, d.slots = ring, d.scaling = 1.0f / std::sqrt((float) kD), d.term = ATTN_TERM_NONE;
  d.sink = ATTN_SINK_NONE, d.gate = ATTN_GATE_NONE, d.block = ATTN_BLOCK_DRAFT, d.max_tokens = B;
  d.max_keys = ring + B;
  const std::vector<float> kr = rnd((size_t) ring * row, 1.0f), vr = rnd((size_t) ring * row, 1.0f);
  std::vector<_Float16> k16(kr.size()), v16(vr.size());
  for (size_t i = 0; i < kr.size(); i++) k16[i] = (_Float16) kr[i], v16[i] = (_Float16) vr[i];
  uint16_t *dkr = dev<uint16_t>(k16.size()), *dvr = dev<uint16_t>(v16.size());
  HIP_OK(hipMemcpy(dkr, k16.data(), k16.size() * 2, hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dvr, v16.data(), v16.size() * 2, hipMemcpyHostToDevice));
  const uint64_t sb = attn_core_scratch(&d);
  void* scratch = dev<uint8_t>(sb);
  char err[OSMOS_ERR] = "";
  AttnCore* core = attn_core_create(&d, scratch, sb, err);
  check(core != nullptr, std::string("DSpark f16 ring core: ") + err);
  const size_t ob = (size_t) B * qc * 4, xb = (size_t) rows16 * qc * 2;
  _Float16* x16 = dev<_Float16>((size_t) rows16 * qc);
  int32_t* ovf = dev<int32_t>(1);
  HIP_OK(hipMemset(x16, 0x7f, xb));
  HIP_OK(hipMemset(ovf, 0, 4));
  std::vector<AttnStep> st(lanes);
  std::vector<float*> outs(lanes), refs(lanes);
  std::vector<void*> owned;
  for (uint32_t s = 0; s < lanes; s++) {
    float *q = up(rnd((size_t) B * qc, 1.0f)), *kb = up(rnd((size_t) B * row, 1.0f)), *vb = up(rnd((size_t) B * row, 1.0f));
    outs[s] = dev<float>((size_t) B * qc), refs[s] = dev<float>((size_t) B * qc);
    owned.insert(owned.end(), {(void*) q, (void*) kb, (void*) vb, (void*) outs[s], (void*) refs[s]});
    AttnStep& a = st[s];
    a = AttnStep{};
    a.q = q, a.n_tok = B, a.pos0 = 200 + 3 * s, a.out = refs[s];
    a.keys.k = dkr, a.keys.v = dvr, a.keys.key0 = a.pos0 - 150, a.keys.own_k = kb, a.keys.own_v = vb;
  }
  bool ok_ref = core != nullptr;
  for (uint32_t s = 0; ok_ref && s < lanes; s++) ok_ref = attn_core_run(core, &st[s], nullptr);
  for (uint32_t s = 0; s < lanes; s++) {
    st[s].out = outs[s], st[s].x16 = x16, st[s].overflow = ovf, st[s].x16_row0 = s * B;
    HIP_OK(hipMemset(outs[s], 0x7f, ob));
  }
  const bool ok = core && attn_core_run_many(core, st.data(), lanes, nullptr);
  HIP_OK(hipDeviceSynchronize());
  check(ok_ref && ok, "DSpark f16 ring: 13 lanes of 9 with x16 (the last merge launch pads alone) runs");
  bool eq = ok_ref && ok;
  for (uint32_t s = 0; eq && s < lanes; s++) eq = same(down(refs[s], ob), down(outs[s], ob));
  check(eq, "DSpark f16 ring: each lane's out its own run's bits among 13");
  // the pad rows' values are zero wherever mm_x16 tiles them: every f16 of rows past 117 in the tiled layout - check
  // the whole buffer holds no 0x7f7f filler (every row 0 .. 127 written)
  const std::vector<uint8_t> xh = down(x16, xb);
  bool filled = ok;
  for (size_t i = 0; filled && i + 1 < xh.size(); i += 2) filled = !(xh[i] == 0x7f && xh[i + 1] == 0x7f);
  check(filled, "DSpark f16 ring: the x16's 128 rows all written (11 pad rows)");
  attn_core_destroy(core);
  for (void* p : owned) (void) hipFree(p);
  for (void* p : {(void*) dkr, (void*) dvr, scratch, (void*) x16, (void*) ovf}) (void) hipFree(p);
}

// Qwen4 DFlash2 causal (and non-causal) 0-ULP parity across all 4 attn_df dispatch tiers (GB=4, GB=2, GB=1, plain
// fallback) and multi-lane attn_core_run_many == single-lane attn_core_run
static void df_causal_tiled_and_many() {
  const uint32_t H = 16, KH = 2, nq = 8, row = KH * kD, qc = H * kD, win = 512, pos0 = 600, max_ring = 15000;
  const std::vector<float> qh = rnd((size_t) nq * qc, 1.0f), kbh = rnd((size_t) nq * row, 1.0f),
                           vbh = rnd((size_t) nq * row, 1.0f);
  std::vector<float> krh((size_t) max_ring * row, 0.0f), vrh((size_t) max_ring * row, 0.0f);
  const std::vector<float> ctx_k = rnd((size_t) pos0 * row, 1.0f), ctx_v = rnd((size_t) pos0 * row, 1.0f);
  std::memcpy(krh.data(), ctx_k.data(), ctx_k.size() * sizeof(float));
  std::memcpy(vrh.data(), ctx_v.data(), ctx_v.size() * sizeof(float));
  float *dq = up(qh), *dkb = up(kbh), *dvb = up(vbh), *dkr = up(krh), *dvr = up(vrh);
  const size_t ob = (size_t) nq * qc * 4;
  float* dout = dev<float>((size_t) nq * qc);
  const uint32_t rings[4] = {2056, 4096, 8192, max_ring};  // forces pick_gb -> 4, 2, 1, 0 (plain)
  for (bool causal : {false, true}) {
    std::vector<uint8_t> ref;
    for (uint32_t r = 0; r < 4; r++) {
      AttnCoreDesc d{};
      d.heads = H, d.kv_heads = KH, d.dk = d.dv = kD, d.k_rows = d.v_rows = ATTN_ROWS_F32;
      d.window = win, d.slots = rings[r], d.scaling = 1.0f / std::sqrt((float) kD), d.term = ATTN_TERM_NONE;
      d.sink = ATTN_SINK_NONE, d.gate = ATTN_GATE_NONE, d.block = ATTN_BLOCK_DRAFT, d.max_tokens = nq;
      d.max_keys = rings[r] + nq, d.causal = causal;
      char err[OSMOS_ERR] = "";
      AttnCore* core = attn_core_create(&d, nullptr, 0, err);
      HIP_OK(hipMemset(dout, 0x7f, ob));
      AttnStep st{};
      st.q = dq, st.n_tok = nq, st.pos0 = pos0, st.out = dout;
      st.keys.k = dkr, st.keys.v = dvr, st.keys.key0 = 0, st.keys.own_k = dkb, st.keys.own_v = dvb;
      const bool ok = core && attn_core_run(core, &st, nullptr);
      const std::vector<uint8_t> got = ok ? down(dout, ob) : std::vector<uint8_t>();
      if (r == 0) {
        check(ok, std::string("DFlash Qwen4 ") + (causal ? "causal" : "both-ways") + " GB=4 runs");
        ref = got;
      } else {
        check(ok && same(ref, got),
              std::string("DFlash Qwen4 ") + (causal ? "causal" : "both-ways") + " ring=" + std::to_string(rings[r]) +
                  " == GB=4 (0-ULP)");
      }
      attn_core_destroy(core);
    }
    // 4-lane attn_core_run_many with distinct wrapping positions & lengths == 4 single attn_core_run calls (0-ULP)
    const uint32_t ring = 2056, lanes = 4;
    AttnCoreDesc d{};
    d.heads = H, d.kv_heads = KH, d.dk = d.dv = kD, d.k_rows = d.v_rows = ATTN_ROWS_F32;
    d.window = 2048, d.slots = ring, d.scaling = 1.0f / std::sqrt((float) kD), d.term = ATTN_TERM_NONE;
    d.sink = ATTN_SINK_NONE, d.gate = ATTN_GATE_NONE, d.block = ATTN_BLOCK_DRAFT, d.max_tokens = nq;
    d.max_keys = ring + nq, d.causal = causal;
    char err[OSMOS_ERR] = "";
    AttnCore* core = attn_core_create(&d, nullptr, 0, err);
    std::vector<AttnStep> sts(lanes);
    std::vector<float*> outs(lanes), refs(lanes);
    std::vector<void*> owned;
    const uint32_t pos_l[4] = {120, 2048, 5000, 9013};
    const uint32_t nq_l[4] = {8, 6, 8, 4};
    for (uint32_t s = 0; s < lanes; s++) {
      float *qs = up(rnd((size_t) nq_l[s] * qc, 1.0f)), *kbs = up(rnd((size_t) nq_l[s] * row, 1.0f)),
            *vbs = up(rnd((size_t) nq_l[s] * row, 1.0f)), *krs = up(rnd((size_t) ring * row, 1.0f)),
            *vrs = up(rnd((size_t) ring * row, 1.0f));
      outs[s] = dev<float>((size_t) nq_l[s] * qc), refs[s] = dev<float>((size_t) nq_l[s] * qc);
      owned.insert(owned.end(), {(void*) qs, (void*) kbs, (void*) vbs, (void*) krs, (void*) vrs, (void*) outs[s],
                                 (void*) refs[s]});
      sts[s] = AttnStep{};
      sts[s].q = qs, sts[s].n_tok = nq_l[s], sts[s].pos0 = pos_l[s], sts[s].out = refs[s];
      sts[s].keys.k = krs, sts[s].keys.v = vrs, sts[s].keys.key0 = pos_l[s] > 2048 ? pos_l[s] - 2048 : 0;
      sts[s].keys.own_k = kbs, sts[s].keys.own_v = vbs;
    }
    bool ok_s = core != nullptr;
    for (uint32_t s = 0; ok_s && s < lanes; s++) ok_s = attn_core_run(core, &sts[s], nullptr);
    for (uint32_t s = 0; s < lanes; s++) {
      sts[s].out = outs[s];
      HIP_OK(hipMemset(outs[s], 0x7f, (size_t) nq_l[s] * qc * 4));
    }
    const bool ok_m = core && attn_core_run_many(core, sts.data(), lanes, nullptr);
    bool eq = ok_s && ok_m;
    for (uint32_t s = 0; eq && s < lanes; s++) {
      const size_t bytes = (size_t) nq_l[s] * qc * 4;
      eq = same(down(refs[s], bytes), down(outs[s], bytes));
    }
    check(eq, std::string("DFlash Qwen4 ") + (causal ? "causal" : "both-ways") + " 4-lane run_many == single (0-ULP)");
    attn_core_destroy(core);
    for (void* p : owned) (void) hipFree(p);
  }
  for (void* p : {(void*) dq, (void*) dkb, (void*) dvb, (void*) dkr, (void*) dvr, (void*) dout}) (void) hipFree(p);
}

// Generalized attn_df16 (G <= 16, F16 ring, optional causal block mask):
// 1) Numerical parity vs F32 attn_df reference across G=8 (causal & both-ways), G=4 (causal), G=16 (causal),
//    covering nc==1 (pos0=0, pos0=120), chunk boundary (pos0=255 where wave 0 has vis_end==j0 on chunk 1),
//    multi-chunk (pos0=600), and wrapping ring (pos0=5000); plus causal != both-ways mutation check.
// 2) Multi-lane attn_core_run_many == single-lane attn_core_run (0-ULP) and out==NULL + x16 parity + pad rows zeroed.
static void df16_general_and_causal() {
  auto rel_l2_f32 = [](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) -> double {
    const float *fa = (const float*) a.data(), *fb = (const float*) b.data();
    const size_t n = a.size() / sizeof(float);
    double e = 0.0, r = 0.0;
    for (size_t i = 0; i < n; i++) {
      const double d = (double) fa[i] - (double) fb[i];
      e += d * d, r += (double) fb[i] * (double) fb[i];
    }
    return r > 0.0 ? std::sqrt(e / r) : std::sqrt(e);
  };
  struct Cfg {
    uint32_t H, KH, nq;
    bool causal;
    bool df16;
  };
  const Cfg cfgs[] = {{16, 2, 8, true, false}, {16, 2, 8, false, false}, {16, 4, 8, true, false},
                      {16, 4, 8, false, true}, {24, 4, 8, false, true},  {32, 2, 8, true, false},
                      {16, 2, 12, true, false}};
  const uint32_t ring = 2056, win = 2048;
  const uint32_t pos_cases[] = {0, 120, 255, 600, 5000};
  for (const Cfg& cfg : cfgs) {
    const uint32_t row = cfg.KH * kD, qc = cfg.H * kD;
    const size_t ob = (size_t) cfg.nq * qc * 4;
    const std::vector<float> qh = rnd((size_t) cfg.nq * qc, 1.0f), kbh = rnd((size_t) cfg.nq * row, 1.0f),
                             vbh = rnd((size_t) cfg.nq * row, 1.0f), krh = rnd((size_t) ring * row, 1.0f),
                             vrh = rnd((size_t) ring * row, 1.0f);
    std::vector<_Float16> k16(krh.size()), v16(vrh.size());
    std::vector<float> kr_f16_ref(krh.size()), vr_f16_ref(vrh.size());
    for (size_t i = 0; i < krh.size(); i++) {
      k16[i] = (_Float16) krh[i], v16[i] = (_Float16) vrh[i];
      kr_f16_ref[i] = (float) k16[i], vr_f16_ref[i] = (float) v16[i];
    }
    float *dq = up(qh), *dkb = up(kbh), *dvb = up(vbh), *dkr32 = up(kr_f16_ref), *dvr32 = up(vr_f16_ref);
    uint16_t *dkr16 = dev<uint16_t>(k16.size()), *dvr16 = dev<uint16_t>(v16.size());
    HIP_OK(hipMemcpy(dkr16, k16.data(), k16.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dvr16, v16.data(), v16.size() * 2, hipMemcpyHostToDevice));
    float *o16 = dev<float>((size_t) cfg.nq * qc), *o32 = dev<float>((size_t) cfg.nq * qc);

    AttnCoreDesc d16{};
    d16.heads = cfg.H, d16.kv_heads = cfg.KH, d16.dk = d16.dv = kD;
    d16.k_rows = d16.v_rows = ATTN_ROWS_F16;
    d16.window = win, d16.slots = ring, d16.scaling = 1.0f / std::sqrt((float) kD);
    d16.term = ATTN_TERM_NONE, d16.sink = ATTN_SINK_NONE, d16.gate = ATTN_GATE_NONE;
    d16.block = ATTN_BLOCK_DRAFT, d16.max_tokens = cfg.nq, d16.max_keys = ring + cfg.nq, d16.causal = cfg.causal;
    d16.df16 = cfg.df16;
    const uint64_t sb = attn_core_scratch(&d16);
    void* scratch = dev<uint8_t>(sb);
    char err[OSMOS_ERR] = "";
    AttnCore* c16 = attn_core_create(&d16, scratch, sb, err);
    check(c16 != nullptr, std::string("df16 G=") + std::to_string(cfg.H / cfg.KH) + (cfg.causal ? " causal" : " both") +
                              " nq=" + std::to_string(cfg.nq) + " create: " + err);

    AttnCoreDesc d32 = d16;
    d32.k_rows = d32.v_rows = ATTN_ROWS_F32;
    d32.df16 = false;
    const uint64_t sb32 = attn_core_scratch(&d32);
    void* scratch32 = sb32 ? dev<uint8_t>(sb32) : nullptr;
    err[0] = 0;
    AttnCore* c32 = attn_core_create(&d32, scratch32, sb32, err);

    bool all_ok = c16 && c32;
    double max_rel = 0.0;
    for (uint32_t pos0 : pos_cases) {
      const uint32_t from = pos0 > win ? pos0 - win : 0u;
      AttnStep s16{}, s32{};
      s16.q = dq, s16.n_tok = cfg.nq, s16.pos0 = pos0, s16.out = o16;
      s16.keys.k = dkr16, s16.keys.v = dvr16, s16.keys.key0 = from, s16.keys.own_k = dkb, s16.keys.own_v = dvb;
      s32 = s16, s32.out = o32, s32.keys.k = dkr32, s32.keys.v = dvr32;
      HIP_OK(hipMemset(o16, 0x7f, ob));
      HIP_OK(hipMemset(o32, 0x7f, ob));
      all_ok = all_ok && attn_core_run(c16, &s16, nullptr) && attn_core_run(c32, &s32, nullptr);
      if (all_ok) {
        const double r = rel_l2_f32(down(o16, ob), down(o32, ob));
        if (r > max_rel) max_rel = r;
      }
    }
    check(all_ok && max_rel < 2.5e-3,
          std::string("df16 G=") + std::to_string(cfg.H / cfg.KH) + (cfg.causal ? " causal" : " both") +
              " nq=" + std::to_string(cfg.nq) + " vs F32 ref (rel=" + std::to_string(max_rel) + ")");
    attn_core_destroy(c16), attn_core_destroy(c32);
    for (void* p : {(void*) dq, (void*) dkb, (void*) dvb, (void*) dkr32, (void*) dvr32, (void*) dkr16, (void*) dvr16,
                    (void*) o16, (void*) o32, scratch, scratch32})
      (void) hipFree(p);
  }

  // Qwen4 G=8 causal multi-lane (8 lanes x 8 tok, mixed nc==1 and nc>1) run_many == single (0-ULP) + out==NULL x16
  const uint32_t H = 16, KH = 2, B = 8, lanes = 8, row = KH * kD, qc = H * kD;
  AttnCoreDesc d{};
  d.heads = H, d.kv_heads = KH, d.dk = d.dv = kD, d.k_rows = d.v_rows = ATTN_ROWS_F16;
  d.window = win, d.slots = ring, d.scaling = 1.0f / std::sqrt((float) kD);
  d.term = ATTN_TERM_NONE, d.sink = ATTN_SINK_NONE, d.gate = ATTN_GATE_NONE;
  d.block = ATTN_BLOCK_DRAFT, d.max_tokens = B * lanes, d.max_keys = ring + B * lanes, d.causal = true;
  const uint64_t sb = attn_core_scratch(&d);
  void* scratch = dev<uint8_t>(sb);
  char err[OSMOS_ERR] = "";
  AttnCore* core = attn_core_create(&d, scratch, sb, err);
  check(core != nullptr, std::string("df16 G=8 causal 8-lane core: ") + err);
  const uint32_t pos_l[8] = {0, 120, 255, 256, 600, 2048, 4096, 9013};
  const uint32_t nq_l[8] = {8, 8, 8, 5, 8, 8, 6, 8};  // total 59 rows -> padded to 64 in x16
  uint32_t total_rows = 0;
  for (uint32_t s = 0; s < lanes; s++) total_rows += nq_l[s];
  const uint32_t rows16 = (total_rows + 15) / 16 * 16;
  const size_t xb = (size_t) rows16 * qc * 2;
  _Float16 *x16_both = dev<_Float16>((size_t) rows16 * qc), *x16_null = dev<_Float16>((size_t) rows16 * qc);
  int32_t* ovf = dev<int32_t>(1);
  HIP_OK(hipMemset(x16_both, 0x7f, xb));
  HIP_OK(hipMemset(x16_null, 0x7f, xb));
  HIP_OK(hipMemset(ovf, 0, 4));
  std::vector<AttnStep> sts(lanes);
  std::vector<float*> outs(lanes), refs(lanes);
  std::vector<void*> owned;
  uint32_t r0 = 0;
  for (uint32_t s = 0; s < lanes; s++) {
    const std::vector<float> kr = rnd((size_t) ring * row, 1.0f), vr = rnd((size_t) ring * row, 1.0f);
    std::vector<_Float16> k16(kr.size()), v16(vr.size());
    for (size_t i = 0; i < kr.size(); i++) k16[i] = (_Float16) kr[i], v16[i] = (_Float16) vr[i];
    uint16_t *dkr = dev<uint16_t>(k16.size()), *dvr = dev<uint16_t>(v16.size());
    HIP_OK(hipMemcpy(dkr, k16.data(), k16.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dvr, v16.data(), v16.size() * 2, hipMemcpyHostToDevice));
    float *qs = up(rnd((size_t) nq_l[s] * qc, 1.0f)), *kbs = up(rnd((size_t) nq_l[s] * row, 1.0f)),
          *vbs = up(rnd((size_t) nq_l[s] * row, 1.0f));
    outs[s] = dev<float>((size_t) nq_l[s] * qc), refs[s] = dev<float>((size_t) nq_l[s] * qc);
    owned.insert(owned.end(), {(void*) dkr, (void*) dvr, (void*) qs, (void*) kbs, (void*) vbs, (void*) outs[s],
                               (void*) refs[s]});
    sts[s] = AttnStep{};
    sts[s].q = qs, sts[s].n_tok = nq_l[s], sts[s].pos0 = pos_l[s], sts[s].out = refs[s];
    sts[s].keys.k = dkr, sts[s].keys.v = dvr, sts[s].keys.key0 = pos_l[s] > win ? pos_l[s] - win : 0u;
    sts[s].keys.own_k = kbs, sts[s].keys.own_v = vbs;
    sts[s].x16_row0 = r0, r0 += nq_l[s];
  }
  bool ok_s = core != nullptr;
  for (uint32_t s = 0; ok_s && s < lanes; s++) {
    AttnStep one = sts[s];
    one.x16_row0 = 0;
    ok_s = attn_core_run(core, &one, nullptr);
  }
  for (uint32_t s = 0; s < lanes; s++) {
    sts[s].out = outs[s], sts[s].x16 = x16_both, sts[s].overflow = ovf;
    HIP_OK(hipMemset(outs[s], 0x7f, (size_t) nq_l[s] * qc * 4));
  }
  const bool ok_m = core && attn_core_run_many(core, sts.data(), lanes, nullptr);
  for (uint32_t s = 0; s < lanes; s++) sts[s].out = nullptr, sts[s].x16 = x16_null;
  const bool ok_n = core && attn_core_run_many(core, sts.data(), lanes, nullptr);
  bool eq = ok_s && ok_m && ok_n;
  for (uint32_t s = 0; eq && s < lanes; s++) eq = same(down(refs[s], (size_t) nq_l[s] * qc * 4), down(outs[s], (size_t) nq_l[s] * qc * 4));
  check(eq, "df16 G=8 causal 8-lane run_many == single (0-ULP)");
  const std::vector<uint8_t> xb_got = down(x16_both, xb), xn_got = down(x16_null, xb);
  check(ok_m && ok_n && same(xb_got, xn_got), "df16 G=8 causal out==NULL + x16 == out!=NULL + x16 (0-ULP)");
  bool filled = ok_n;
  for (size_t i = 0; filled && i + 1 < xn_got.size(); i += 2) filled = !(xn_got[i] == 0x7f && xn_got[i + 1] == 0x7f);
  check(filled, "df16 G=8 causal x16 all 64 rows written (5 pad rows)");
  attn_core_destroy(core);
  for (void* p : owned) (void) hipFree(p);
  for (void* p : {scratch, (void*) x16_both, (void*) x16_null, (void*) ovf}) (void) hipFree(p);

  // Explicit df16=true refusal on non-df16 desc (F32 ring with G=4)
  AttnCoreDesc bad_df16{};
  bad_df16.heads = 16, bad_df16.kv_heads = 4, bad_df16.dk = bad_df16.dv = kD;
  bad_df16.k_rows = bad_df16.v_rows = ATTN_ROWS_F32;
  bad_df16.window = win, bad_df16.slots = ring, bad_df16.scaling = 1.0f / std::sqrt((float) kD);
  bad_df16.term = ATTN_TERM_NONE, bad_df16.sink = ATTN_SINK_NONE, bad_df16.gate = ATTN_GATE_NONE;
  bad_df16.block = ATTN_BLOCK_DRAFT, bad_df16.max_tokens = 8, bad_df16.max_keys = ring + 8, bad_df16.df16 = true;
  err[0] = 0;
  check(attn_core_create(&bad_df16, nullptr, 0, err) == nullptr && err[0] != 0,
        "df16=true on F32 G=4 ring refused");
}

int main() {
  // the MTP's (its test's): every context position in one span and past many, a local layer's window over a wrapping ring
  for (const Case& c : {Case{700, 0, 1024, 0}, Case{20000, 37, 20480, 0}, Case{3000, 1960, 1040, 1031}}) {
    std::string why;
    compare(std::string("MTP: ") + std::to_string(c.pos0 - c.from) + " keys back, window " + std::to_string(c.window),
            run(kMtp, c, &why), why);
  }
  // DFlash's: a short context, a ring that wraps (the context its whole), a window shorter than the context
  for (const Case& c : {Case{300, 0, 2048, 4096}, Case{9000, 9000 - 2048, 2048, 4096}, Case{5000, 3000, 2048, 700}}) {
    std::string why;
    compare(std::string("DFlash: ") + std::to_string(c.pos0 - c.from) + " keys back, window " + std::to_string(c.window),
            run(kDf, c, &why), why);
  }
  refusals();
  paged();
  df16_x16_pads();
  df_causal_tiled_and_many();
  df16_general_and_causal();
  std::printf("attn_core draft: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
