/* WIN-11 probe: does hipHostMalloc (portable, GPU-identity VA on APU) break the GPU queue above some size?
   Theory: the WDDM "shared memory" pool on an UMA APU is ~16 GiB and the 18.9 GiB experts' slots cross it.
   Per size: allocate pinned, get device pointer, small host->device copy + sync (the op that died in serve).
   Run with gufo stopped:  ./probe-pinned  */
#include <hip/hip_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
  unsigned flags = argc > 1 ? (unsigned)atoi(argv[1]) : hipHostMallocPortable;
  printf("flags=%u\n", flags);
  void *dev = NULL, *pin = NULL, *dpin = NULL;
  if (hipMalloc(&dev, 1 << 20) != hipSuccess) { printf("setup hipMalloc failed\n"); return 1; }
  if (atoi(argv[1]) == 2) /* device-side slots: '2 19' = one hipMalloc 19 GiB + CPU write + copy (the WIN-11 fix candidate) */
  {
    void *p[8], *h = malloc(1 << 20); double sz[8]; hipError_t a[8]; int n = 0;
    char *list = strdup(argv[2]), *tok = strtok(list, ",");
    for (; tok && n < 8; tok = strtok(NULL, ","))
      sz[n] = atof(tok), a[n] = hipMalloc(&p[n], (size_t)(sz[n] * 1073741824.0)), ++n;
    for (int i = 0; i < n; i++)
    {
      printf("dev %d (%.1f GiB): alloc %s\n", i, sz[i], hipGetErrorName(a[i]));
      if (a[i] != hipSuccess) continue;
      *(volatile char *)p[i] = 'x'; /* segfault here = hipMalloc ptr not CPU-writable = slab fill can't target it */
      printf("dev %d: cpu write ok, copy %s\n", i, hipGetErrorName(hipMemcpy(h, p[i], 1 << 20, hipMemcpyDeviceToHost)));
    }
    printf("sync: %s\n", hipGetErrorName(hipDeviceSynchronize()));
    return 0;
  }
  if (argc > 2) /* simultaneous chunks ("5,5,5"): alive below 8 GiB each is only a workaround if this lives */
  {
    void *p[8]; double sz[8]; hipError_t a[8]; int n = 0;
    char *list = strdup(argv[2]), *tok = strtok(list, ",");
    for (; tok && n < 8; tok = strtok(NULL, ","))
      sz[n] = atof(tok), a[n] = hipHostMalloc(&p[n], (size_t)(sz[n] * 1073741824.0), flags), ++n;
    for (int i = 0; i < n; i++)
      printf("chunk %d (%.1f GiB): alloc %s\n", i, sz[i], hipGetErrorName(a[i]));
    for (int i = 0; i < n; i++)
      printf("chunk %d: devptr %s, copy %s\n", i, hipGetErrorName(hipHostGetDevicePointer(&dpin, p[i], 0)),
             hipGetErrorName(hipMemcpy(dev, p[i], 1 << 20, hipMemcpyHostToDevice)));
    printf("sync: %s\n", hipGetErrorName(hipDeviceSynchronize()));
    return 0;
  }
  const double sizes[] = {8, 9, 10, 12, 19};
  for (unsigned i = 0; i < sizeof sizes / sizeof *sizes; ++i)
  {
    size_t bytes = (size_t)(sizes[i] * 1024.0 * 1024.0 * 1024.0);
    hipError_t a = hipHostMalloc(&pin, bytes, flags);
    hipError_t g = a == hipSuccess ? hipHostGetDevicePointer(&dpin, pin, 0) : hipErrorUnknown;
    hipError_t c = g == hipSuccess ? hipMemcpy(dev, pin, 1 << 20, hipMemcpyHostToDevice) : hipErrorUnknown;
    hipError_t s = c == hipSuccess ? hipDeviceSynchronize() : hipErrorUnknown;
    printf("%5.1f GiB: alloc %s, devptr %s, copy %s, sync %s\n", sizes[i], hipGetErrorName(a), hipGetErrorName(g),
           hipGetErrorName(c), hipGetErrorName(s));
    fflush(stdout);
    if (pin)
      hipHostFree(pin);
    if (a != hipSuccess || s != hipSuccess)
      break; /* the queue is dead; larger sizes cannot be judged from here */
  }
  hipFree(dev);
  return 0;
}
