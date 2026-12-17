#ifndef OSMOS_GPU_LFM3_OPS_H
#define OSMOS_GPU_LFM3_OPS_H

/* LFM3's own steps (DESIGN.md, "vibes-flash: LFM3"), F32 on the GPU, queued on `stream` */

#include <stdbool.h>
#include <stdint.h>

#include "osmos/gpu/q4x_ops.h"

#define LFM3_CONV_TAPS_MAX 8  /* the short convolution's taps at most (its state taps - 1 rows) */
#define LFM3_CONV_RUNS_MAX 16 /* lfm3_shortconv_runs' most sequences in one launch (chunked past it) */

typedef struct Lfm3ConvRun
{
  const float *bcx; /* this run's slice: n_tok rows of 3 * dim */
  float *ring;      /* this sequence's flat circular row ring: slots x dim (slots >= taps - 1) */
  float *out;       /* this run's output: n_tok rows of dim (may be NULL in _x16 when side != NULL) */
  uint32_t n_tok;
  uint32_t cur;      /* next-write ring row (< slots); history k=0..taps-2 lives at (cur + slots - (taps-1) + k) % slots */
  uint32_t x16_row0; /* starting token row offset inside side->x16 (ignored when side == NULL) */
} Lfm3ConvRun;

bool lfm3_shortconv(const float *bcx, uint32_t n_tok, uint32_t dim, uint32_t taps, const float *w, float *ring,
                    uint32_t slots, uint32_t cur, float *out, void *stream);
bool lfm3_shortconv_runs(const Lfm3ConvRun *runs, uint32_t n_runs, uint32_t dim, uint32_t taps, const float *w,
                         uint32_t slots, void *stream);
/* lfm3_shortconv_runs emitting tiled f16 side->x16 directly (out may be NULL to skip dead F32 DRAM writes; 0-ULP
   identical to lfm3_shortconv_runs + mm_x16) */
bool lfm3_shortconv_runs_x16(const Lfm3ConvRun *runs, uint32_t n_runs, uint32_t dim, uint32_t taps, const float *w,
                             uint32_t slots, const Q4xX16 *side, void *stream);
bool lfm3_kv_turn(void *kc, uint32_t rows, uint32_t kv_heads, uint32_t dim, const Q4xRope *from, const Q4xRope *to,
                  void *stream);
bool lfm3_kv_turn_paged(void *kc, uint32_t rows, uint32_t kv_heads, uint32_t dim, const Q4xRope *from,
                        const Q4xRope *to, const int32_t *block_table, uint32_t page_size, void *stream);

#endif

/*
lfm3_shortconv
  the short convolution's operator between its projections: bcx a token's in_proj output (B, C, x: dim each, a row
  3 dim), u = B * x, out[t][c] = C[t][c] * (sum over k < taps, in order, of w[k * dim + c] * u'[t + k][c]), w stored
  transposed [taps][dim] for coalesced channel reads, u' the (taps - 1) rows before (ring rows (cur + slots - (taps-1)
  + k) % slots, oldest first) then the step's u - a depthwise causal conv, no activation (Liquid's Lfm3ShortConv).
  for the step's last min(n_tok, slots) tokens, writes u[t] into ring row (cur + t) % slots; caller advances cur by
  n_tok mod slots (a rollback retreats cur by n mod slots, up to slots - (taps - 1) tokens). a token's bits its own,
  whatever the step.

lfm3_kv_turn
  a full layer's cached keys turned from one rotation to another (a YaRN stage's crossing: DESIGN.md, "vibes-flash:
  2M"): kc's rows 0 .. rows - 1 (a row a position, kv_heads heads of dim, Q4X_KV_BLOCK_BYTES' Q8_0) each dequantized,
  a rotated pair's (i, i + dim / 2) turned back by `from`'s cos and sin at the row's position (rope_cs: their
  magnitude's square divided out) and on by `to`'s, the rest times to's magnitude over from's, then Q8_0 again in
  place (ggml's rounding). dim 128 (Q4X_QK_HEAD_NARROW) alone; the two rotations' dims and pairs the same.
*/
