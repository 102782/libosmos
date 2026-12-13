/* internal DFlash2/DSpark core helpers shared by hip_dflash_core.c and hip_dflash_mem.c */
#pragma once

#include "osmos/dflash/dflash_core.h"

#define DF_F sizeof(float)

/* DSpark (GQA-16) and Qwen4/causal DFlash2 (GQA-8 or causal G <= 16) HD=128 rings store f16 directly when
   ring >= 16 (attn_df16::kStep) on HIP builds; CUDA builds stay on F32 rings (attn_df) */
static inline bool df_ring_f16(const Q4xDflashGeometry *g, uint32_t ring)
{
#ifdef OSMOS_CUDA_HIP_RUNTIME_API_H
  (void)g, (void)ring;
  return false;
#else
  if (!g || g->head_dim != 128 || g->n_kv_heads < 1 || g->n_heads % g->n_kv_heads != 0 || ring < 16u || g->window < 1)
    return false;
  const int gr = g->n_heads / g->n_kv_heads;
  return (g->confidence && !g->conv_group && gr == 16) ||
         (!g->confidence && (gr == 8 || (g->causal && gr >= 1 && gr <= 16)));
#endif
}
