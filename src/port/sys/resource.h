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
static inline void osmos_port_from_100ns(unsigned long long t100, long *sec, long *usec)
{
  *sec = (long)(t100 / 10000000ull);
  *usec = (long)((t100 % 10000000ull) / 10);
}
static inline int getrusage(int who, struct rusage *r)
{
  (void)who;
  FILETIME cre, ex, kern, user;
  if (GetThreadTimes(GetCurrentThread(), &cre, &ex, &kern, &user))
  {
    /* per-thread CPU; ru_stime was a copy of ru_utime, which doubled every test's count */
    unsigned long long u = ((unsigned long long)user.dwHighDateTime << 32) | user.dwLowDateTime;
    unsigned long long k = ((unsigned long long)kern.dwHighDateTime << 32) | kern.dwLowDateTime;
    osmos_port_from_100ns(u, &r->ru_utime.tv_sec, &r->ru_utime.tv_usec);
    osmos_port_from_100ns(k, &r->ru_stime.tv_sec, &r->ru_stime.tv_usec);
  }
  else
  {
#pragma push_macro("clock")
#undef clock /* HIP renames clock -> osmos_hip_clock (__device__); bind to UCRT's host clock() */
    clock_t t = clock();
#pragma pop_macro("clock")
    osmos_port_from_100ns((unsigned long long)t * 10ull, &r->ru_utime.tv_sec, &r->ru_utime.tv_usec);
    r->ru_stime = r->ru_utime;
  }
  r->ru_maxrss = 0;
  r->ru_majflt = 0;
  return 0;
}
#ifdef __cplusplus
}
#endif
#endif
