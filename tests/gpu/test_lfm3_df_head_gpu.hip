// osmos1.7b's DFlash2 drafter head (0.31.1): a Q4_0 copy of the tied Q8_0 head, the drafter's alone - a speed-up,
// never a need. with the room for it the forward holds it (its bytes exactly); without, the forward is still made and
// drafts from the Q8_0 head, nothing else changed. needs a gfx1151 and osmos1.7b v-r20's Q8_0 + DFlash2; 77 without.
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/lfm3/forward.h"
#include "osmos/mem/ledger.h"
#include "osmos/model/gguf.h"
#include "osmos/q4x/dflash.h"
#include "osmos/run/fit.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

constexpr const char* kModel = "%s/Models/osmos1.7b/v-r20/osmos1.7b-Q8_0.gguf";
constexpr const char* kDraft = "%s/Models/osmos1.7b/v-r20/osmos1.7b-dflash2-Q4_0-QAT.gguf";
constexpr uint32_t kTokens = 16, kCtx = 4096;  // a small forward: the head's bytes the difference that matters
constexpr uint64_t kRoomy = 64ull << 30;       // past anything this forward takes
constexpr uint32_t kQ4Values = 32, kQ4Bytes = 18;  // ggml's Q4_0 block

// a forward made in this ledger, a prompt run and drafted from; the ledger's bytes while it stood
static uint64_t made(const Lfm3Weights* w, const Q4xDflash* df, OsmosLedger* l) {
  Lfm3Options o = {kTokens, kCtx, kTokens, LFM3_HEAD_FILE, nullptr, 0, nullptr, 0, 0, 0};
  o.dflash = df, o.ledger = l, o.kv_tokens = kCtx;
  char err[OSMOS_ERR] = "";
  Lfm3Forward* f = lfm3_forward_create(w, &o, err);
  if (!f) std::printf("  refused: %s\n", err);
  CHECK(f);
  const uint64_t taken = ledger_taken(l);
  Lfm3Seq* s = lfm3_seq_create(f, err);
  CHECK(s);
  std::vector<int32_t> toks(kTokens / 2);
  for (uint32_t i = 0; i < toks.size(); i++) toks[i] = (int32_t) (1000 + 37 * i);
  CHECK(lfm3_step(f, s, toks.data(), (uint32_t) toks.size(), 1, err));
  const float* lg = lfm3_logits(f);  // the step's last row, on the host
  CHECK(lg);
  int32_t y = 0;
  for (int32_t v = 1; v < w->geo.n_vocab; v++)
    if (lg[v] > lg[y]) y = v;
  CHECK(lfm3_dflash_seed(f, s, 0, (int32_t) toks.size(), err));
  int32_t drafts[kTokens];
  float conf[kTokens];
  const int n = lfm3_dflash_draft(f, s, y, kTokens / 2, 0.0f, 0.0f, drafts, conf, err);
  if (n < 0) std::printf("  draft refused: %s\n", err);
  CHECK(n >= 0);
  lfm3_seq_destroy(s);
  lfm3_forward_destroy(f);
  CHECK(ledger_taken(l) == 0);  // every byte given back
  return taken;
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_lfm3_df_head_gpu] start\n");
  const char* home = std::getenv("HOME") ? std::getenv("HOME") : "";
  char mp[512], dp[512], err[OSMOS_ERR] = "";
  std::snprintf(mp, sizeof mp, kModel, home);
  std::snprintf(dp, sizeof dp, kDraft, home);
  int devs = 0;
  Gguf *g = nullptr, *dg = nullptr;
  if (hipGetDeviceCount(&devs) != hipSuccess || !devs || !(g = gguf_create(mp, err)) || !(dg = gguf_create(dp, err))) {
    std::printf("[test_lfm3_df_head_gpu] skipped: no GPU or no osmos1.7b v-r20 Q8_0 + DFlash2 (%s)\n", err);
    gguf_destroy(g);
    return 77;
  }
  Lfm3Weights* w = lfm3_weights_create(g, err);
  CHECK(w);
  const Q4xDflashTarget t = {w->geo.n_embd, w->geo.n_vocab, w->geo.n_layers, 0, false, false};
  Q4xDflash* df = q4x_dflash_create_for(dg, &t, err);
  CHECK(df);
  const uint64_t V = (uint64_t) w->geo.n_vocab, D = (uint64_t) w->geo.n_embd;
  const uint64_t q4 = V * (D / kQ4Values) * kQ4Bytes;

  OsmosLedger* roomy = ledger_create_room(kRoomy, 0);
  CHECK(roomy);
  const uint64_t with = made(w, df, roomy);
  std::printf("  roomy: %.1f MiB, the Q4_0 head %.1f MiB of it\n", with / 1048576.0, q4 / 1048576.0);

  // room for all but the head: the forward made without it, drafting from the Q8_0 head
  OsmosLedger* tight = ledger_create_room(with - q4 / 2 + FIT_HEADROOM, 0);
  CHECK(tight);
  const uint64_t without = made(w, df, tight);
  std::printf("  tight: %.1f MiB\n", without / 1048576.0);
  CHECK(with - without == q4);  // the head alone left out

  ledger_destroy(tight);
  ledger_destroy(roomy);
  q4x_dflash_destroy(df);
  lfm3_weights_destroy(w);
  gguf_destroy(dg);
  gguf_destroy(g);
  std::printf("[test_lfm3_df_head_gpu] ok\n");
  return 0;
}
