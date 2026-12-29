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
  const double sizes[] = {8, 9, 10, 12, 19};
  void *dev = NULL, *pin = NULL, *dpin = NULL;
  if (hipMalloc(&dev, 1 << 20) != hipSuccess) { printf("setup hipMalloc failed\n"); return 1; }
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
