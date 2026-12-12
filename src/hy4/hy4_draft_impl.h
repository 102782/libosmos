/* DFly2 internal layout shared by hip_hy4_draft_make.c and hip_hy4_draft.c */
#pragma once

#include "hy4_impl.h"

/* the release's config.json: dfly_target_kv_layers (= dfly_target_index_layer), dfly_mask_token_id */
static const int HY4_DFLY_TARGETS[HY4_DFLY_LAYERS] = {25, 29, 33, 37, 41};
#define HY4_DFLY_MASK_TOKEN 120009
#define HY4_DFLY_ROWS (HY4_DFLY_DRAFTS + 1)
#define HY4_DFLY_LANE_ROWS (HY4_DRAFT_LANES * HY4_DFLY_ROWS) /* a pass's rows: lane i's block at i * HY4_DFLY_ROWS */

typedef struct Hy4DflyLayer
{
  const void *q_a, *q_b, *kv_a, *gate, *o, *ffn_gate, *ffn_up, *ffn_down; /* BF16 or Q8_0 on the GPU */
  void *k_b, *v_b;                                                       /* Q8_0, built from kv_b */
  float *in_norm, *q_a_norm, *kv_a_norm, *post_proj_norm, *ffn_norm, *sinks; /* F32 on the GPU */
} Hy4DflyLayer;

struct Hy4Dfly
{
  GpuBufs bufs; /* every GPU and mapped buffer owned by the drafter */
  Gguf *st;
  bool q8;         /* matrices Q8_0 (ggml's rounding of the file's BF16), else BF16 */
  uint32_t wtype;  /* layers' and correction's matrix type: QTYPE_Q8_0 or QTYPE_BF16 */
  uint32_t ehtype; /* fusion matrix type: QTYPE_Q8_0 or QTYPE_F32 */
  void *head4;     /* q8: the drafts' head as Q4_0 (NULL: f->head8 or target's output) */
  void **dev;      /* the file's tensors on the GPU, by index (matrices alone) */
  Hy4DflyLayer layer[HY4_DFLY_LAYERS];
  float *eh; /* the fusion's eh_proj with its gate folded in */
  float *enorm, *hnorm, *final_norm, *hidden_norm, *embed_norm;
  void *corr_gu; /* [corr_gate; corr_up] concatenated for one mv_joint launch per draft step */
  const void *corr_down;
  uint32_t ff, corr_ff, cap;
  /* Transient device scratch (carved from f->scratch outside attn_part_sp, or fallback scratch_own) */
  uint8_t *scratch_own;
  int32_t *sel, *n_sel;
  float *h, *xn, *cat, *y, *qr, *qres, *q, *kva, *gt, *qa, *olat, *ao, *out, *ga, *up, *act, *z, *e, *c;
  float *logits;
  void *x16, *pick_scr, *ev;
  /* Coherent mapped host/device controls (zero H2D/D2H copies per pass) */
  int32_t *pin_ids, *ids;
  int32_t *pin_pos, *pos;
  int32_t *pin_y, *y_ids;
  int32_t *pin_pick, *pick;
  float *pin_prob, *prob;
  int32_t *pin_overflow, *overflow;
  OverflowFlag ovf;
};
