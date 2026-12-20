/* QSA indexer stubs for CUDA builds (kernels/q4x_qsa.hip excluded from cuda.mk): fail closed cleanly */
#include "osmos/gpu/q4x_ops.h"

bool q4x_ix_q(const float *x, uint32_t n_tok, uint32_t heads, const Q4xRope *rope, const float *norm, float eps,
              int32_t pos0, float *q, void *stream)
{
  (void)x, (void)n_tok, (void)heads, (void)rope, (void)norm, (void)eps, (void)pos0, (void)q, (void)stream;
  return false;
}

bool q4x_ix_q_runs(const Q4xIxQRun *runs, uint32_t n_runs, uint32_t heads, const Q4xRope *rope, const float *norm,
                   float eps, void *stream)
{
  (void)runs, (void)n_runs, (void)heads, (void)rope, (void)norm, (void)eps, (void)stream;
  return false;
}

bool q4x_ix_pool(const float *raw, uint32_t n_tok, int32_t pos0, uint32_t ratio, float *ring, uint32_t ring_rows,
                 const Q4xRope *rope, const float *norm, float eps, float *pooled, void *stream)
{
  (void)raw, (void)n_tok, (void)pos0, (void)ratio, (void)ring, (void)ring_rows, (void)rope, (void)norm, (void)eps;
  (void)pooled, (void)stream;
  return false;
}

bool q4x_ix_pool_runs(const Q4xIxPoolRun *runs, uint32_t n_runs, uint32_t ratio, uint32_t ring_rows,
                      const Q4xRope *rope, const float *norm, float eps, void *stream)
{
  (void)runs, (void)n_runs, (void)ratio, (void)ring_rows, (void)rope, (void)norm, (void)eps, (void)stream;
  return false;
}

uint64_t q4x_ix_scratch(uint32_t max_ctx, uint32_t ratio) { return (void)max_ctx, (void)ratio, 0ull; }
uint32_t q4x_ix_piece(uint32_t n_tok, uint32_t nv_max, uint64_t scratch_floats)
{
  return (void)n_tok, (void)nv_max, (void)scratch_floats, 0u;
}
void q4x_ix_score_naive(bool on) { (void)on; }

bool q4x_ix_pick(const float *q, const float *pooled, uint32_t n_tok, uint32_t heads, int32_t pos0, uint32_t ratio,
                 uint32_t blocks, float *scratch, uint64_t scratch_floats, int32_t *sel, int32_t *npick, void *stream)
{
  (void)q, (void)pooled, (void)n_tok, (void)heads, (void)pos0, (void)ratio, (void)blocks, (void)scratch;
  (void)scratch_floats, (void)sel, (void)npick, (void)stream;
  return false;
}

bool q4x_ix_pick_runs(const Q4xIxPickRun *runs, uint32_t n_runs, uint32_t heads, uint32_t ratio, uint32_t blocks,
                      float *scratch, uint64_t scratch_floats, void *stream)
{
  (void)runs, (void)n_runs, (void)heads, (void)ratio, (void)blocks, (void)scratch, (void)scratch_floats, (void)stream;
  return false;
}
