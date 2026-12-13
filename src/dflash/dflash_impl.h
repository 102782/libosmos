/* internal DFlash2/DSpark core helpers shared by hip_dflash_core.c and hip_dflash_mem.c */
#pragma once

#include "osmos/dflash/dflash_core.h"

#define DF_F sizeof(float)

/* DSpark GQA-16 HD=128 rings store f16 directly when ring >= 16 (attn_df16::kStep: 0-ULP identical) */
static inline bool df_ring_f16(const Q4xDflashGeometry *g, uint32_t ring)
{
  return g && g->confidence && !g->conv_group && g->head_dim == 128 && g->n_kv_heads > 0 &&
         g->n_heads / g->n_kv_heads == 16 && ring >= 16u;
}
