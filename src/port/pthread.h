#ifndef OSMOS_PORT_PTHREAD_H
#define OSMOS_PORT_PTHREAD_H
/* Minimal pthread shim for MSVC/Windows (WIN-4).
 * Covers exactly what libosmos uses: mutex/cond/create/join/once/timedwait/
 * sigmask/attr-affinity. pthread_self/detach/equal are unused upstream. */
#ifdef _WIN32
#ifndef _MSC_VER /* clang on Windows takes the same path */
#endif

#include "port.h"
#include <stdlib.h>
#include <string.h>

typedef HANDLE osmos_thread_t;

typedef SRWLOCK pthread_mutex_t;
#define PTHREAD_MUTEX_INITIALIZER SRWLOCK_INIT
typedef CONDITION_VARIABLE pthread_cond_t;
#define PTHREAD_COND_INITIALIZER CONDITION_VARIABLE_INIT

typedef HANDLE pthread_t;
typedef void *(*osmos_thread_start)(void *);

typedef struct
{
  osmos_thread_start fn;
  void *arg;
  void *ret;
} osmos_thread_boot;

typedef struct
{
  GROUP_AFFINITY aff;
  int has_aff;
} pthread_attr_t;
typedef INIT_ONCE pthread_once_t;
#define PTHREAD_ONCE_INIT INIT_ONCE_STATIC_INIT

static inline int osmos_mutex_init(pthread_mutex_t *m, const void *a) { (void)a; InitializeSRWLock(m); return 0; }
static inline int osmos_mutex_lock(pthread_mutex_t *m) { AcquireSRWLockExclusive(m); return 0; }
static inline int osmos_mutex_trylock(pthread_mutex_t *m) { return TryAcquireSRWLockExclusive(m) ? 0 : EBUSY; }
static inline int osmos_mutex_unlock(pthread_mutex_t *m) { ReleaseSRWLockExclusive(m); return 0; }
static inline int osmos_mutex_destroy(pthread_mutex_t *m) { (void)m; return 0; }

static inline int osmos_cond_init(pthread_cond_t *c, const void *a) { (void)a; InitializeConditionVariable(c); return 0; }
static inline int osmos_cond_wait(pthread_cond_t *c, pthread_mutex_t *m)
{
  return SleepConditionVariableSRW(c, m, INFINITE, 0) ? 0 : EINVAL;
}
static inline int osmos_cond_timedwait(pthread_cond_t *c, pthread_mutex_t *m, const struct timespec *ts)
{
  struct timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  const long long ns = (long long)(ts->tv_sec - now.tv_sec) * 1000000000ll + (ts->tv_nsec - now.tv_nsec);
  long long ms = ns > 0 ? (ns + 999999) / 1000000 : 0; /* round up: never spin through the last millisecond */
  if (ms >= INFINITE)
    ms = INFINITE - 1;
  if (SleepConditionVariableSRW(c, m, (DWORD)ms, 0))
    return 0;
  return GetLastError() == ERROR_TIMEOUT ? ETIMEDOUT : EINVAL;
}
static inline int osmos_cond_signal(pthread_cond_t *c) { WakeConditionVariable(c); return 0; }
static inline int osmos_cond_broadcast(pthread_cond_t *c) { WakeAllConditionVariable(c); return 0; }
static inline int osmos_cond_destroy(pthread_cond_t *c) { (void)c; return 0; }

static DWORD WINAPI osmos_thread_trampoline(LPVOID p)
{
  osmos_thread_boot *b = (osmos_thread_boot *)p;
  b->ret = b->fn(b->arg);
  free(b);
  return 0;
}
static inline int osmos_thread_create(pthread_t *t, const pthread_attr_t *a,
                                      osmos_thread_start fn, void *arg)
{
  osmos_thread_boot *b = (osmos_thread_boot *)malloc(sizeof *b);
  if (!b)
    return EAGAIN;
  b->fn = fn;
  b->arg = arg;
  b->ret = NULL;
  HANDLE h = CreateThread(NULL, 0, osmos_thread_trampoline, b, CREATE_SUSPENDED, NULL);
  if (!h)
  {
    free(b);
    return EAGAIN;
  }
  if (a && a->has_aff && !SetThreadGroupAffinity(h, &a->aff, NULL))
  {
    TerminateThread(h, 0); /* never ran: still suspended */
    CloseHandle(h);
    free(b);
    return EINVAL;
  }
  *t = h;
  ResumeThread(h);
  return 0;
}
static inline int osmos_thread_join(pthread_t t, void **ret)
{
  WaitForSingleObject(t, INFINITE);
  if (ret)
    *ret = NULL; /* boot struct is freed by the thread; ret path unused upstream */
  CloseHandle(t);
  return 0;
}

static BOOL CALLBACK osmos_once_trampoline(PINIT_ONCE o, PVOID p, PVOID *c)
{
  (void)o, (void)c;
  (*(void (**)(void))p)();
  return TRUE;
}

static inline int osmos_once(pthread_once_t *once, void (*init)(void))
{
  static_assert(sizeof(pthread_once_t) <= sizeof(INIT_ONCE), "once size");
  return InitOnceExecuteOnce(once, osmos_once_trampoline, (PVOID)&init, NULL) ? 0 : EINVAL;
}

/* sigmask: Windows has no signal masking for our threads; ignore. */
typedef unsigned long osmos_sigset_t;
#define sigset_t osmos_sigset_t
static inline int osmos_sigmask(int how, const osmos_sigset_t *set, osmos_sigset_t *old)
{
  (void)how;
  (void)set;
  (void)old;
  return 0;
}
#define pthread_sigmask osmos_sigmask

static inline int osmos_attr_init(pthread_attr_t *a)
{
  memset(a, 0, sizeof *a);
  return 0;
}
static inline int osmos_attr_destroy(pthread_attr_t *a)
{
  (void)a;
  return 0;
}
static inline int osmos_attr_setaffinity_np(pthread_attr_t *a, size_t cpusize,
                                            const void *cpuset_bits)
{
  const unsigned long *bits = (const unsigned long *)cpuset_bits; /* 32-bit words here; the HIP device pass has no cpu_set_t */
  memset(&a->aff, 0, sizeof a->aff);
  for (int i = 0; i < 64 && i < (int)(cpusize * 8); i++)
    if (bits[i / 32] >> (i % 32) & 1ul)
      a->aff.Mask |= (KAFFINITY)1 << i;
  if (!a->aff.Mask)
    return EINVAL;
  a->has_aff = 1;
  return 0;
}
#define pthread_attr_setaffinity_np osmos_attr_setaffinity_np

#define pthread_mutex_init osmos_mutex_init
#define pthread_mutex_lock osmos_mutex_lock
#define pthread_mutex_trylock osmos_mutex_trylock
#define pthread_mutex_unlock osmos_mutex_unlock
#define pthread_mutex_destroy osmos_mutex_destroy
#define pthread_cond_init osmos_cond_init
#define pthread_cond_wait osmos_cond_wait
#define pthread_cond_timedwait osmos_cond_timedwait
#define pthread_cond_signal osmos_cond_signal
#define pthread_cond_broadcast osmos_cond_broadcast
#define pthread_cond_destroy osmos_cond_destroy

/* condattr: clock choice is a no-op here (osmos_cond_timedwait is always monotonic) */
typedef int pthread_condattr_t;
static inline int pthread_condattr_init(pthread_condattr_t *a) { *a = 0; return 0; }
static inline int pthread_condattr_setclock(pthread_condattr_t *a, int clock_id) { (void)a; (void)clock_id; return 0; }
static inline int pthread_condattr_destroy(pthread_condattr_t *a) { (void)a; return 0; }
#define pthread_create osmos_thread_create
#define pthread_join osmos_thread_join
#define pthread_attr_init osmos_attr_init
#define pthread_attr_destroy osmos_attr_destroy
#define pthread_once osmos_once

#endif /* _WIN32 */
#endif /* OSMOS_PORT_PTHREAD_H */