/* Stream-repack resident MoE routed experts from disk directly into GPU W4H32 slabs (osmos/mem/experts.h).
   Peak extra memory during load is bounded by a temporary <= 64 MiB host+device staging buffer freed before return. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <hip/hip_runtime_api.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/mem/experts.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/model/expert_units.h"
#include "osmos/model/gguf.h"
#include "osmos/model/qtype.h"

#define W4A4_EXPERT_STAGE (64ull << 20)

void w4a4_experts_destroy(W4a4Experts *we)
{
  if (!we)
    return;
  if (we->slabs)
  {
    for (uint32_t i = 0; i < we->n_slabs; i++)
      if (we->slabs[i])
        ledger_free(we->ledger, we->slabs[i]);
    free(we->slabs);
  }
  memset(we, 0, sizeof *we);
}

static bool pread_full(int fd, uint8_t *dst, uint64_t len, uint64_t off)
{
  uint64_t got = 0;
  while (got < len)
  {
    const ssize_t n = pread(fd, dst + got, (size_t)(len - got), (off_t)(off + got));
    if (n < 0)
    {
      if (errno == EINTR)
        continue;
      return false;
    }
    if (n == 0)
      return false;
    got += (uint64_t)n;
  }
  return true;
}

static bool expert_part_shape(const GgufTensor *t, uint32_t experts, bool fused_half, uint32_t *rows_out,
                              uint32_t *cols_out)
{
  if (!t || !experts || t->n_dims < 2 || t->dims[0] > UINT32_MAX || (t->bytes % experts) != 0)
    return false;
  const uint64_t cols = t->dims[0];
  uint64_t total_rows = 1;
  for (uint32_t d = 1; d < t->n_dims; d++)
  {
    if (t->dims[d] && total_rows > UINT64_MAX / t->dims[d])
      return false;
    total_rows *= t->dims[d];
  }
  if (total_rows % experts)
    return false;
  uint64_t rows = total_rows / experts;
  if (fused_half)
  {
    if (rows % 2)
      return false;
    rows /= 2;
  }
  if (!rows || rows > UINT32_MAX)
    return false;
  const QTypeInfo *qi = qtype_info(t->type);
  if (!qi || !qi->values || (cols % qi->values))
    return false;
  const uint64_t slice = t->bytes / experts;
  if (fused_half && (slice % 2))
    return false;
  const uint64_t expected = rows * (cols / qi->values) * qi->bytes;
  const uint64_t actual = fused_half ? slice / 2u : slice;
  if (expected != actual)
    return false;
  *rows_out = (uint32_t)rows;
  *cols_out = (uint32_t)cols;
  return true;
}

bool experts_try_w4a4(const PoolUnit *units, const W4a4ExpertLayer *layer_info, const bool *live, uint32_t layers,
                      uint32_t experts, uint64_t room, uint64_t budget, uint64_t fixed_bytes, uint64_t post_bytes,
                      OsmosLedger *ledger, GpuBufs *bufs, void *stream, W4a4Experts *out_w4,
                      const void ***exp_tab_dev, const void ***h_tab_out, bool *used_w4a4, char err[OSMOS_ERR])
{
  if (used_w4a4)
    *used_w4a4 = false;
  if (!units || !layer_info || !layers || !experts || !bufs || !out_w4 || !exp_tab_dev || !used_w4a4)
    return osmos_fail(err, "w4a4 experts: invalid arguments"), false;
  if ((uint64_t)layers > UINT32_MAX / experts)
    return osmos_fail(err, "w4a4 experts: layer * expert count overflow"), false;

  /* 1. Validate every layer/part against w4a4_takes() and compute exact W4H32 slab sizes. */
  uint64_t *layer_bytes = calloc(layers, sizeof *layer_bytes);
  if (!layer_bytes)
    return osmos_fail(err, "out of memory (w4a4 expert sizing)"), false;

  uint64_t total_w4 = 0, max_raw_slice = 0, max_part_raw = 0;
  for (uint32_t l = 0; l < layers; l++)
  {
    const W4a4ExpertLayer *li = &layer_info[l];
    const uint32_t n_parts = li->no_gate ? 2u : 3u;
    uint32_t n_live_l = 0;
    for (uint32_t e = 0; e < experts; e++)
      if (!live || live[(size_t)l * experts + e])
        n_live_l++;
    for (uint32_t p = 0; p < n_parts; p++)
    {
      if (!w4a4_takes(li->type[p], li->rows[p], li->cols[p]))
        return free(layer_bytes), true; /* ineligible type/shape -> fall back cleanly */
      const QTypeInfo *qi = qtype_info(li->type[p]);
      if (!qi || !qi->values || (li->cols[p] % qi->values))
        return free(layer_bytes), true;
      const uint64_t raw_slice = (uint64_t)li->rows[p] * (li->cols[p] / qi->values) * qi->bytes;
      const uint64_t w4_slice = w4a4_mat_bytes(li->rows[p], li->cols[p]);
      if (!raw_slice || !w4_slice)
        return free(layer_bytes), true;
      for (uint32_t e = 0; e < experts; e++)
      {
        const size_t u = (size_t)l * experts + e;
        if (live && !live[u])
          continue;
        if (units[u].n_parts < (int)n_parts || units[u].part[p].fd < 0 || units[u].part[p].bytes != raw_slice)
          return free(layer_bytes), true;
      }
      if (raw_slice > max_raw_slice)
        max_raw_slice = raw_slice;
      if ((uint64_t)n_live_l * raw_slice > max_part_raw)
        max_part_raw = (uint64_t)n_live_l * raw_slice;
      const uint64_t part_w4 = (uint64_t)n_live_l * w4_slice;
      if (layer_bytes[l] > UINT64_MAX - part_w4 || total_w4 > UINT64_MAX - part_w4)
        return free(layer_bytes), osmos_fail(err, "w4a4 experts: byte size overflow"), false;
      layer_bytes[l] += part_w4;
      total_w4 += part_w4;
    }
  }
  const uint64_t tab_bytes = (uint64_t)layers * 3u * (uint64_t)experts * sizeof(void *);
  if (!total_w4)
    return free(layer_bytes), true;

  /* 2. Budget fit check (respects --budget / FIT_BUDGET_NOW and explicit streaming room == 0). */
  const uint64_t total_need = total_w4 + tab_bytes + GPU_BUFS_PAD;
  const bool fits = budget ? (fixed_bytes <= budget && post_bytes <= budget - fixed_bytes &&
                              total_need <= budget - fixed_bytes - post_bytes)
                           : (room >= total_w4);
  if (!fits)
    return free(layer_bytes), true; /* exceeds budget -> fall back cleanly to streaming membrane */

  /* 3. Allocate temporary staging buffers (<= 64 MiB) + per-layer W4H32 GPU slabs + pointer table. */
  const uint64_t stage_cap = max_raw_slice > W4A4_EXPERT_STAGE ? max_raw_slice
                             : max_part_raw < W4A4_EXPERT_STAGE ? max_part_raw
                                                                : W4A4_EXPERT_STAGE;
  uint8_t *h_stage = malloc((size_t)stage_cap);
  void *d_stage = NULL;
  const void **h_tab = calloc((size_t)layers * 3u * experts, sizeof *h_tab);
  uint32_t *batch_e = malloc((size_t)experts * sizeof *batch_e);
  W4a4Experts we = {.ledger = ledger, .slabs = calloc(layers, sizeof *we.slabs), .n_slabs = layers, .bytes = 0};
  bool ok = h_stage && h_tab && batch_e && we.slabs;
  if (!ok)
    osmos_fail(err, "out of memory (w4a4 experts)");
  if (ok && ledger_malloc(ledger, &d_stage, stage_cap) != hipSuccess)
    ok = gpu_fail_alloc(ledger, err, "GPU memory refused (w4a4 expert staging)");
  for (uint32_t l = 0; ok && l < layers; l++)
  {
    if (!layer_bytes[l])
      continue;
    if (ledger_malloc(ledger, &we.slabs[l], layer_bytes[l]) != hipSuccess)
      ok = gpu_fail_alloc(ledger, err, "GPU memory refused (w4a4 expert slab)");
    else
      we.bytes += layer_bytes[l];
  }

  /* 4. Stream raw slices from disk in batches up to stage_cap -> H2D -> batched w4a4_repack -> W4H32 slab. */
  for (uint32_t l = 0; ok && l < layers; l++)
  {
    const W4a4ExpertLayer *li = &layer_info[l];
    const uint32_t n_parts = li->no_gate ? 2u : 3u;
    uint8_t *slab = (uint8_t *)we.slabs[l];
    uint64_t slab_off = 0;
    for (uint32_t p = 0; ok && p < n_parts; p++)
    {
      const QTypeInfo *qi = qtype_info(li->type[p]);
      const uint64_t raw_slice = (uint64_t)li->rows[p] * (li->cols[p] / qi->values) * qi->bytes;
      const uint64_t w4_slice = w4a4_mat_bytes(li->rows[p], li->cols[p]);
      uint32_t max_b = (uint32_t)(stage_cap / raw_slice);
      if (!max_b)
        max_b = 1u;
      if (max_b > UINT32_MAX / li->rows[p])
        max_b = UINT32_MAX / li->rows[p];

      uint32_t e = 0;
      while (ok && e < experts)
      {
        uint32_t nb = 0;
        while (e < experts && nb < max_b)
        {
          if (!live || live[(size_t)l * experts + e])
            batch_e[nb++] = e;
          e++;
        }
        if (!nb)
          break;
        /* Coalesce contiguous runs on disk into a single pread() whenever possible. */
        uint32_t i = 0;
        while (ok && i < nb)
        {
          const PoolRange *r0 = &units[(size_t)l * experts + batch_e[i]].part[p];
          uint32_t j = i + 1u;
          while (j < nb)
          {
            const PoolRange *rj = &units[(size_t)l * experts + batch_e[j]].part[p];
            if (rj->fd != r0->fd || rj->offset != r0->offset + (uint64_t)(j - i) * raw_slice)
              break;
            j++;
          }
          if (!pread_full(r0->fd, h_stage + (uint64_t)i * raw_slice, (uint64_t)(j - i) * raw_slice, r0->offset))
            ok = osmos_fail(err, "w4a4 experts: disk read failed");
          i = j;
        }
        if (!ok)
          break;
        uint8_t *dst_batch = slab + slab_off;
        if (hipMemcpyAsync(d_stage, h_stage, (uint64_t)nb * raw_slice, hipMemcpyHostToDevice, (hipStream_t)stream) !=
                hipSuccess ||
            !w4a4_repack(li->type[p], d_stage, nb * li->rows[p], li->cols[p], dst_batch, stream) ||
            hipStreamSynchronize((hipStream_t)stream) != hipSuccess)
        {
          ok = osmos_fail(err, "w4a4 experts: GPU repack failed");
          break;
        }
        for (uint32_t bi = 0; bi < nb; bi++)
        {
          const uint32_t ex_i = batch_e[bi];
          void *ep = dst_batch + (uint64_t)bi * w4_slice;
          h_tab[((size_t)l * 3u + p) * experts + ex_i] = ep;
          if (li->no_gate && p == 1u)
            h_tab[((size_t)l * 3u + 2u) * experts + ex_i] = ep; /* slot 2 mirrors down for 3-slot routers */
        }
        slab_off += (uint64_t)nb * w4_slice;
      }
    }
  }

  /* 5. Free staging buffers immediately, then upload device pointer table. */
  if (d_stage)
    ledger_free(ledger, d_stage);
  free(h_stage);
  free(batch_e);
  free(layer_bytes);

  if (ok)
  {
    ok = (gpu_bufs_one(bufs, ledger, exp_tab_dev, tab_bytes) &&
          hipMemcpy((void *)*exp_tab_dev, h_tab, tab_bytes, hipMemcpyHostToDevice) == hipSuccess) ||
         gpu_fail_alloc(ledger, err, "GPU memory refused (w4a4 experts' address table)");
  }
  if (!ok)
  {
    free(h_tab);
    w4a4_experts_destroy(&we);
    return false;
  }
  *out_w4 = we;
  if (h_tab_out)
    *h_tab_out = h_tab;
  else
    free(h_tab);
  *used_w4a4 = true;
  return true;
}

bool experts_try_w4a4_tensors(const Gguf *model, const ExpertTensors *tensors, uint32_t layers, uint32_t experts,
                              uint64_t room, uint64_t budget, uint64_t fixed_bytes, uint64_t post_bytes,
                              OsmosLedger *ledger, GpuBufs *bufs, void *stream, W4a4Experts *out_w4,
                              const void ***exp_tab_dev, const void ***h_tab_out, bool *used_w4a4, char err[OSMOS_ERR])
{
  if (used_w4a4)
    *used_w4a4 = false;
  if (!model || !tensors || !layers || !experts || !used_w4a4)
    return osmos_fail(err, "w4a4 experts: invalid tensor arguments"), false;
  if ((uint64_t)layers > UINT32_MAX / experts)
    return osmos_fail(err, "w4a4 experts: layer * expert count overflow"), false;

  const size_t n = (size_t)layers * experts;
  W4a4ExpertLayer *info = calloc(layers, sizeof *info);
  PoolUnit *units = calloc(n, sizeof *units);
  int *fds = malloc((size_t)model->n_files * sizeof *fds);
  bool ok = info && units && fds;
  if (!ok)
  {
    free(info), free(units), free(fds);
    return osmos_fail(err, "out of memory (w4a4 expert setup)"), false;
  }
  for (int i = 0; i < model->n_files; i++)
    fds[i] = -1;

  /* Quick shape check before opening files. */
  bool eligible = true;
  for (uint32_t l = 0; l < layers && eligible; l++)
  {
    const ExpertTensors *x = &tensors[l];
    info[l].no_gate = x->no_gate;
    if (x->no_gate)
    {
      info[l].type[0] = x->up ? x->up->type : 0;
      info[l].type[1] = x->down ? x->down->type : 0;
      eligible = expert_part_shape(x->up, experts, false, &info[l].rows[0], &info[l].cols[0]) &&
                 expert_part_shape(x->down, experts, false, &info[l].rows[1], &info[l].cols[1]) &&
                 w4a4_takes(info[l].type[0], info[l].rows[0], info[l].cols[0]) &&
                 w4a4_takes(info[l].type[1], info[l].rows[1], info[l].cols[1]);
    }
    else
    {
      const GgufTensor *g = x->gate, *u = x->fused ? x->gate : x->up, *d = x->down;
      info[l].type[0] = g ? g->type : 0;
      info[l].type[1] = u ? u->type : 0;
      info[l].type[2] = d ? d->type : 0;
      eligible = expert_part_shape(g, experts, x->fused, &info[l].rows[0], &info[l].cols[0]) &&
                 expert_part_shape(u, experts, x->fused, &info[l].rows[1], &info[l].cols[1]) &&
                 expert_part_shape(d, experts, false, &info[l].rows[2], &info[l].cols[2]) &&
                 w4a4_takes(info[l].type[0], info[l].rows[0], info[l].cols[0]) &&
                 w4a4_takes(info[l].type[1], info[l].rows[1], info[l].cols[1]) &&
                 w4a4_takes(info[l].type[2], info[l].rows[2], info[l].cols[2]);
    }
  }
  if (!eligible)
  {
    free(info), free(units), free(fds);
    return true; /* ineligible -> caller falls back cleanly */
  }

  for (int i = 0; ok && i < model->n_files; i++)
    ok = (fds[i] = open(model->paths[i], O_RDONLY)) >= 0;
  if (!ok)
    osmos_fail(err, "w4a4 experts: model file not opened");
  ok = ok && (expert_units(tensors, layers, experts, fds, units, n) == n ||
              osmos_fail(err, "w4a4 experts: expert tensors not n_experts equal slices"));
  if (ok)
    ok = experts_try_w4a4(units, info, NULL, layers, experts, room, budget, fixed_bytes, post_bytes, ledger, bufs,
                          stream, out_w4, exp_tab_dev, h_tab_out, used_w4a4, err);
  for (int i = 0; i < model->n_files; i++)
    if (fds[i] >= 0)
      close(fds[i]);
  free(fds), free(units), free(info);
  return ok;
}
