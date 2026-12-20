#include <stdio.h>
#include <string.h>
#include <time.h>

#include <hip/hip_runtime_api.h>

#include "osmos/run/fit.h"
#include "osmos/run/gpu.h"

int gpu_device_count(void)
{
  int n = 0;
  return hipGetDeviceCount(&n) == hipSuccess && n > 0 ? n : 0;
}

bool gpu_device_info(int dev, GpuDeviceInfo *out)
{
  if (!out || dev < 0)
    return false;
  const int n = gpu_device_count();
  if (dev >= n)
    return false;
  memset(out, 0, sizeof *out);
  out->id = dev;
  int integrated = 0, mem_khz = 0, bus_bits = 0;
  if (hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, dev) == hipSuccess)
    out->integrated = integrated != 0;
  (void)hipDeviceGetAttribute(&mem_khz, hipDeviceAttributeMemoryClockRate, dev);
  (void)hipDeviceGetAttribute(&bus_bits, hipDeviceAttributeMemoryBusWidth, dev);
  hipDeviceProp_t prop;
  if (hipGetDeviceProperties(&prop, dev) == hipSuccess)
  {
    snprintf(out->name, sizeof out->name, "%.*s", (int)(sizeof out->name - 1), prop.name);
    out->total_bytes = (uint64_t)prop.totalGlobalMem;
  }
  else
    snprintf(out->name, sizeof out->name, "gpu%d", dev);
  /* DDR effective rate = 2 * mem_clock_khz (kHz) * bus_width (bits) / 8 / 1e6 -> GB/s */
  if (mem_khz > 0 && bus_bits > 0)
    out->bw_gbps = 2.0 * (double)mem_khz * ((double)bus_bits / 8.0) / 1e6;
  else
    out->bw_gbps = out->integrated ? 256.0 : 500.0;

  int prev = 0;
  const bool had_prev = hipGetDevice(&prev) == hipSuccess;
  if (!had_prev || prev != dev)
  {
    if (hipSetDevice(dev) != hipSuccess)
      return false;
  }
  size_t free_b = 0, total_b = 0;
  const bool got_mem = hipMemGetInfo(&free_b, &total_b) == hipSuccess;
  if (had_prev && prev != dev)
    (void)hipSetDevice(prev);
  if (!got_mem)
    return false;
  out->free_bytes = (uint64_t)free_b;
  if (total_b)
    out->total_bytes = (uint64_t)total_b;
  return true;
}

bool gpu_auto_devices(uint64_t need, int *out, uint32_t cap, uint32_t *n)
{
  enum { MAX = 16 };
  GpuDeviceInfo infos[MAX];
  int order[MAX];
  int n_ok = 0;
  const int ng = gpu_device_count();
  *n = 0;
  for (int d = 0; d < ng && n_ok < MAX && (uint32_t)n_ok < cap; d++)
    if (gpu_device_info(d, &infos[n_ok]))
      order[n_ok] = n_ok, n_ok++;
  if (!n_ok)
    return false;
  for (int i = 0; i < n_ok; i++)
    for (int j = i + 1; j < n_ok; j++)
    {
      const GpuDeviceInfo *a = &infos[order[i]], *b = &infos[order[j]];
      if (b->bw_gbps > a->bw_gbps || (b->bw_gbps == a->bw_gbps && b->id < a->id))
      {
        const int tmp = order[i];
        order[i] = order[j], order[j] = tmp;
      }
    }
  uint64_t got = 0;
  for (int i = 0; i < n_ok; i++)
  {
    const GpuDeviceInfo *inf = &infos[order[i]];
    out[(*n)++] = inf->id;
    got += inf->free_bytes > FIT_HEADROOM ? inf->free_bytes - FIT_HEADROOM : 0;
    if (got >= need)
      break;
  }
  return true;
}

/* a sleeping wait: polled for its first 50 us (a short wait - an LSA window's copy back - woken no later than the
   runtime's blocking sync woke it), then a backoff from 50 us doubling to 250 us (test_sleep_gpu: ~1% of a core on a
   300 ms wait, a wake at most 250 us late) */
#define GPU_WAIT_SPIN_NS 50000L
#define GPU_WAIT_MIN_NS 50000L
#define GPU_WAIT_MAX_NS 250000L

bool gpu_sleep_on_waits(void) { return hipSetDeviceFlags(hipDeviceScheduleBlockingSync) == hipSuccess; }

bool gpu_alive(void) { return hipDeviceSynchronize() == hipSuccess; }

bool gpu_identity(char *out, size_t cap)
{
  if (!out || !cap)
    return false;
  out[0] = '\0';
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess)
    return false;
#ifdef __HIP_PLATFORM_AMD__
  hipDeviceProp_t p;
  if (hipGetDeviceProperties(&p, dev) == hipSuccess)
  {
    const int w = snprintf(out, cap, "%s|%s|%llu", p.name, p.gcnArchName, (unsigned long long)p.totalGlobalMem);
    return w > 0 && (size_t)w < cap;
  }
#endif
  size_t free_b = 0, total_b = 0;
  if (hipMemGetInfo(&free_b, &total_b) != hipSuccess)
    return false;
  const int w = snprintf(out, cap, "dev%d|%llu", dev, (unsigned long long)total_b);
  return w > 0 && (size_t)w < cap;
}

void *gpu_event_create(void)
{
  hipEvent_t ev = NULL;
  return hipEventCreateWithFlags(&ev, hipEventDisableTiming) == hipSuccess ? (void *)ev : NULL;
}

void gpu_event_destroy(void *ev)
{
  if (ev)
    hipEventDestroy((hipEvent_t)ev);
}

static hipError_t event_query(void *h) { return hipEventQuery((hipEvent_t)h); }
static hipError_t stream_query(void *h) { return hipStreamQuery((hipStream_t)h); }

/* poll query(h) until it is no longer not-ready: spin, or the first GPU_WAIT_SPIN_NS spun then the backoff */
static bool poll(hipError_t (*query)(void *), void *h, bool spin)
{
  hipError_t e;
  if (spin)
  {
    while ((e = query(h)) == hipErrorNotReady)
    {
#if defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#endif
    }
    return e == hipSuccess;
  }
  struct timespec t0, t;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  do
  {
    if ((e = query(h)) != hipErrorNotReady)
      return e == hipSuccess;
    clock_gettime(CLOCK_MONOTONIC, &t);
  } while ((t.tv_sec - t0.tv_sec) * 1000000000L + (t.tv_nsec - t0.tv_nsec) < GPU_WAIT_SPIN_NS);
  long ns = GPU_WAIT_MIN_NS;
  while ((e = query(h)) == hipErrorNotReady)
  {
    struct timespec ts = {0, ns};
    nanosleep(&ts, NULL);
    if (ns < GPU_WAIT_MAX_NS)
      ns = ns * 2 < GPU_WAIT_MAX_NS ? ns * 2 : GPU_WAIT_MAX_NS;
  }
  return e == hipSuccess;
}

bool gpu_event_wait(void *ev, bool spin) { return ev && poll(event_query, ev, spin); }

bool gpu_stream_wait(void *ev, void *stream, bool spin)
{
  if (!ev)
    return gpu_stream_drain(stream);
  if (hipEventRecord((hipEvent_t)ev, (hipStream_t)stream) != hipSuccess)
    return false;
  return gpu_event_wait(ev, spin);
}

/* the stream polled itself - no event recorded (a record per wait measured 2% of osmos1.7b's decode: kept_greedy's
   pick a step) */
bool gpu_stream_drain(void *stream) { return poll(stream_query, stream, false); }
