// Unit tests for discrete-GPU dual-pool OsmosLedger and gpu_device_info() bandwidth discovery
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>

extern "C" {
#include "osmos/err.h"
#include "osmos/mem/ledger.h"
#include "osmos/run/fit.h"
#include "osmos/run/gpu.h"
}

#define CHECK(cond)                                                     \
  do {                                                                  \
    if (!(cond)) {                                                      \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
      exit(1);                                                          \
    }                                                                   \
  } while (0)

int main() {
  const uint64_t GIB = 1ull << 30;
  printf("[test_ledger_discrete_gpu] start\n");

  // 1. Unified single-pool ledger (APU mode): ledger_is_discrete == false, VRAM & RAM share 1 ceiling
  {
    OsmosLedger* u = ledger_create_room(32 * GIB, 8 * GIB);
    CHECK(u != nullptr);
    CHECK(!ledger_is_discrete(u));
    CHECK(ledger_vram_left(u) == 32 * GIB - FIT_HEADROOM);
    CHECK(ledger_ram_left(u) == 32 * GIB - FIT_HEADROOM);
    CHECK(ledger_reserve(u, 20 * GIB));
    void* p1 = (void*) 0x1000;
    ledger_keep(u, p1, 20 * GIB);
    CHECK(ledger_vram_left(u) == 12 * GIB - FIT_HEADROOM);
    CHECK(ledger_ram_left(u) == 12 * GIB - FIT_HEADROOM);
    CHECK(!ledger_reserve_host(u, 15 * GIB));  // shared pool: 20 + 15 > 31 GiB -> refused!
    ledger_release(u, p1);
    CHECK(ledger_taken(u) == 0);
    ledger_destroy(u);
  }

  // 2. Discrete dual-pool ledger (e.g. RTX 5090 32 GiB VRAM + 80 GiB host RAM): independent ceilings!
  {
    OsmosLedger* d = ledger_create_discrete(32 * GIB, 80 * GIB, 8 * GIB);
    CHECK(d != nullptr);
    CHECK(ledger_is_discrete(d));
    CHECK(ledger_vram_left(d) == 32 * GIB - FIT_HEADROOM);
    CHECK(ledger_ram_left(d) == 80 * GIB - FIT_HEADROOM);

    // Reserve 25 GiB VRAM -> leaves 6 GiB VRAM, STILL leaves 79 GiB RAM!
    CHECK(ledger_reserve(d, 25 * GIB));
    void* pv = (void*) 0x2000;
    ledger_keep(d, pv, 25 * GIB);
    CHECK(ledger_vram_taken(d) == 25 * GIB);
    CHECK(ledger_ram_taken(d) == 0);
    CHECK(ledger_vram_left(d) == 7 * GIB - FIT_HEADROOM);
    CHECK(ledger_ram_left(d) == 80 * GIB - FIT_HEADROOM);

    // Reserve 40 GiB Host RAM (> 32 GiB VRAM!) -> succeeds on RAM pool, leaves VRAM untouched!
    CHECK(ledger_reserve_host(d, 40 * GIB));
    void* pr = (void*) 0x3000;
    ledger_keep_host(d, pr, 40 * GIB);
    CHECK(ledger_ram_taken(d) == 40 * GIB);
    CHECK(ledger_vram_taken(d) == 25 * GIB);
    CHECK(ledger_taken(d) == 65 * GIB);
    CHECK(ledger_vram_left(d) == 7 * GIB - FIT_HEADROOM);
    CHECK(ledger_ram_left(d) == 40 * GIB - FIT_HEADROOM);

    // Exceeding VRAM refuses; exceeding RAM refuses
    CHECK(!ledger_reserve(d, 7 * GIB));
    CHECK(ledger_why(d)[0] != '\0');
    CHECK(!ledger_reserve_host(d, 40 * GIB));
    CHECK(ledger_why(d)[0] != '\0');

    // Release both -> zero held, full room restored
    ledger_release(d, pv);
    ledger_release(d, pr);
    CHECK(ledger_vram_taken(d) == 0 && ledger_ram_taken(d) == 0 && ledger_taken(d) == 0);
    CHECK(ledger_vram_left(d) == 32 * GIB - FIT_HEADROOM);
    CHECK(ledger_ram_left(d) == 80 * GIB - FIT_HEADROOM);
    ledger_destroy(d);
  }

  // 3. Hardware device info & live ledger check
  const int ndev = gpu_device_count();
  if (ndev <= 0) return 77;
  for (int i = 0; i < ndev; i++) {
    GpuDeviceInfo info = {};
    CHECK(gpu_device_info(i, &info));
    CHECK(info.id == i);
    CHECK(info.total_bytes > 0);
    CHECK(info.free_bytes <= info.total_bytes);
    CHECK(info.bw_gbps > 10.0);
    CHECK(info.name[0] != '\0');
    printf("  gpu[%d]: %s (%s, %.2f/%.2f GiB, %.1f GB/s)\n", info.id, info.name,
           info.integrated ? "integrated" : "discrete", (double) info.free_bytes / GIB,
           (double) info.total_bytes / GIB, info.bw_gbps);
  }
  GpuDeviceInfo bad = {};
  CHECK(!gpu_device_info(-1, &bad));
  CHECK(!gpu_device_info(ndev, &bad));

  char err[OSMOS_ERR] = "";
  OsmosLedger* live = ledger_create(FIT_RAM_FREE, err);
  CHECK(live != nullptr);
  GpuDeviceInfo d0 = {};
  CHECK(gpu_device_info(0, &d0));
  CHECK(ledger_is_discrete(live) == !d0.integrated);
  ledger_destroy(live);

  printf("[test_ledger_discrete_gpu] ok\n");
  return 0;
}
