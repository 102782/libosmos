#ifndef OSMOS_PORT_SYS_RESOURCE_H
#define OSMOS_PORT_SYS_RESOURCE_H
/* shim: Linux rusage for the gpu tests' CPU-time helper; wall clock stands in
   on Windows, upgrade when CPU-time precision matters (WIN-5.3). */
#include <time.h>
#define RUSAGE_SELF 0
#define RUSAGE_THREAD 1
struct rusage
{
  struct
  {
    long tv_sec;
    long tv_usec;
  } ru_utime, ru_stime;
  long ru_maxrss;
  long ru_majflt;
};
#ifdef __cplusplus
extern "C" {
#endif
static inline int getrusage(int who, struct rusage *r)
{
  (void)who;
#pragma push_macro("clock")
#undef clock /* HIP renames clock -> osmos_hip_clock (__device__); bind to UCRT's host clock() */
  clock_t t = clock();
#pragma pop_macro("clock")
  r->ru_utime.tv_sec = (long)(t / CLOCKS_PER_SEC);
  r->ru_utime.tv_usec = (long)((t % CLOCKS_PER_SEC) * 1000000 / CLOCKS_PER_SEC);
  r->ru_stime = r->ru_utime;
  r->ru_maxrss = 0;
  r->ru_majflt = 0;
  return 0;
}
#ifdef __cplusplus
}
#endif
#endif
