#include <hip/hip_runtime_api.h>

#include <stdlib.h>

#include "osmos/mem/ledger_hip.h"
#include "osmos/mem/hip_slots.h"

#ifdef _WIN32

/* shortcut: TheRock ships no hsa-runtime64 import lib on Windows, so the
   coarse-pool path below cannot link. hipHostMalloc is host-visible by
   construction; upgrade to the pool path when an hsa import lib appears. */

struct HipSlots
{
  OsmosLedger *ledger; /* borrowed */
};

static void *alloc(uint64_t bytes, void *ctx)
{
  HipSlots *h = ctx;
  void *p = NULL;
  if (!ledger_reserve(h->ledger, bytes))
    return NULL;
  if (hipHostMalloc(&p, (size_t)bytes, hipHostMallocPortable) != hipSuccess)
    return ledger_unreserve(h->ledger, bytes), NULL;
  ledger_keep(h->ledger, p, bytes);
  return p;
}

static void release(void *dev, void *ctx)
{
  HipSlots *h = ctx;
  ledger_release(h->ledger, dev);
  (void)hipHostFree(dev);
}

HipSlots *hip_slots_create(OsmosLedger *l, char err[OSMOS_ERR])
{
  HipSlots *h = calloc(1, sizeof *h);
  if (!h)
    return osmos_fail(err, "out of memory (the GPU's slots)"), NULL;
  h->ledger = l;
  return h;
}

void hip_slots_destroy(HipSlots *h) { free(h); }

Slots hip_slots(HipSlots *h) { return (Slots){alloc, release, h}; }

#else /* POSIX: the GPU's coarse-grained global pool, and the CPU agent its memory is opened to */

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

typedef struct Where
{
  hsa_amd_memory_pool_t pool;
  hsa_agent_t cpu;
  bool has_pool, has_cpu;
} Where;

struct HipSlots
{
  Where where;
  OsmosLedger *ledger; /* borrowed */
};

static hsa_status_t coarse(hsa_amd_memory_pool_t p, void *arg)
{
  Where *w = arg;
  hsa_amd_segment_t seg;
  uint32_t flags = 0;
  if (!w->has_pool &&
      hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) == HSA_STATUS_SUCCESS &&
      seg == HSA_AMD_SEGMENT_GLOBAL &&
      hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) == HSA_STATUS_SUCCESS &&
      flags == HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED)
    w->pool = p, w->has_pool = true;
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t agent(hsa_agent_t a, void *arg)
{
  Where *w = arg;
  hsa_device_type_t type;
  if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &type) != HSA_STATUS_SUCCESS)
    return HSA_STATUS_SUCCESS;
  if (type == HSA_DEVICE_TYPE_GPU && !w->has_pool) /* the first GPU's: the forward runs on device 0 */
    (void)hsa_amd_agent_iterate_memory_pools(a, coarse, w);
  if (type == HSA_DEVICE_TYPE_CPU && !w->has_cpu)
    w->cpu = a, w->has_cpu = true;
  return HSA_STATUS_SUCCESS;
}

static void *alloc(uint64_t bytes, void *ctx)
{
  HipSlots *h = ctx;
  const Where *w = &h->where;
  void *dev = NULL;
  if (!w->has_pool || !w->has_cpu || !ledger_reserve(h->ledger, bytes))
    return NULL;
  if (hsa_amd_memory_pool_allocate(w->pool, bytes, 0, &dev) != HSA_STATUS_SUCCESS)
    return ledger_unreserve(h->ledger, bytes), NULL;
  if (hsa_amd_agents_allow_access(1, &w->cpu, NULL, dev) != HSA_STATUS_SUCCESS)
  {
    (void)hsa_amd_memory_pool_free(dev);
    return ledger_unreserve(h->ledger, bytes), NULL;
  }
  ledger_keep(h->ledger, dev, bytes);
  return dev;
}

static void release(void *dev, void *ctx)
{
  HipSlots *h = ctx;
  ledger_release(h->ledger, dev);
  (void)hsa_amd_memory_pool_free(dev);
}

HipSlots *hip_slots_create(OsmosLedger *l, char err[OSMOS_ERR])
{
  HipSlots *h = calloc(1, sizeof *h);
  if (!h)
    return osmos_fail(err, "out of memory (the GPU's slots)"), NULL;
  h->ledger = l;
  /* the runtime up (HSA under it), then the pool and the CPU: fail closed if unavailable */
  if (hipInit(0) == hipSuccess)
    (void)hsa_iterate_agents(agent, &h->where);
  if (!h->where.has_pool || !h->where.has_cpu)
  {
    free(h);
    return osmos_fail(err, "GPU memory pool or CPU agent not found (HSA/HIP init failed)"), NULL;
  }
  return h;
}

void hip_slots_destroy(HipSlots *h) { free(h); }

Slots hip_slots(HipSlots *h) { return (Slots){alloc, release, h}; }

#endif
