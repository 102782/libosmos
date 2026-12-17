#ifndef OSMOS_MEM_NPU_MOE_H
#define OSMOS_MEM_NPU_MOE_H

/* Shared NPU MoE tail-staging buffer ownership and chunk execution helper (src/mem/hip_npu_moe.c).
   Placed in src/mem/ so both ROCm and CUDA (cuda.mk filters out src/npu/%) compile cleanly. */

#include <stdbool.h>
#include <stdint.h>

#include "osmos/err.h"
#include "osmos/gpu/npu_pack.h"
#include "osmos/mem/ledger.h"
#include "osmos/npu/npu.h"

typedef struct NpuMoeTail
{
  uint32_t max_batch;
  uint32_t tail_cap;
  float *tail_c0, *tail_c1; /* device tail staging buffers registered with npu_device */
  NpuTailCopy *tails;       /* mapped coherent tail copy descriptors */
  void **c0, **c1;          /* host [max_batch]: per-part NPU output pointers */
  uint64_t bytes;           /* device + mapped bytes held */
} NpuMoeTail;

/* Allocate tail staging buffers (device tail_c0/c1, mapped tails, host c0/c1 pointer arrays) */
bool npu_moe_tail_alloc(NpuMoeTail *t, OsmosLedger *l, uint32_t max_batch, uint32_t tail_cap, uint32_t d, uint32_t ff,
                        char err[OSMOS_ERR]);
/* Register tail_c0 and tail_c1 with npu_device */
bool npu_moe_tail_register(const NpuMoeTail *t, Npu *npu, uint32_t d, uint32_t ff, char err[OSMOS_ERR]);
/* Free all resources in t and zero the struct (safe on partial init or zeroed struct) */
void npu_moe_tail_free(NpuMoeTail *t, OsmosLedger *l);

/* Run one already-staged NPU chunk (t->c0/c1 and t->tails[0..n_tails-1] populated via npu_stage_output):
   launches npu_run, copies any partial tails on copy_stream, and waits on sync_ev when sync_after && n_tails > 0. */
bool npu_moe_run_staged(Npu *npu, const NpuMoeTail *t, NpuKind kind, uint32_t qtype, uint32_t chunk, uint32_t cols,
                        uint64_t w_bytes, const void *const *w0, const void *const *w1, uint32_t n_tails,
                        void *copy_stream, void *sync_ev, bool sync_after, char err[OSMOS_ERR]);

#endif
