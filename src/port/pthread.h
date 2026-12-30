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

typedef struct
{
  CRITICAL_SECTION cs;
} osmos_mutex_t;
typedef osmos_mutex_t *pthread_mutex_t;
#define PTHREAD_MUTEX_INITIALIZER NULL

typedef struct
{
  CONDITION_VARIABLE cv;
} osmos_cond_t;
typedef osmos_cond_t *pthread_cond_t;
#define PTHREAD_COND_INITIALIZER NULL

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

static inline int osmos_mutex_init(pthread_mutex_t *m, const void *a)
{
  (void)a;
  osmos_mutex_t *x = (osmos_mutex_t *)malloc(sizeof *x);
  if (!x)
    return ENOMEM;
  InitializeCriticalSection(&x->cs);
  *m = x;
  return 0;
}
static inline int osmos_mutex_lock_slow(pthread_mutex_t *m)
{
  if (!*m)
    osmos_mutex_init(m, NULL);
  EnterCriticalSection(&(*m)->cs);
  return 0;
}
static inline int osmos_mutex_lock(pthread_mutex_t *m)
{
  return *m ? (EnterCriticalSection(&(*m)->cs), 0) : osmos_mutex_lock_slow(m);
}
static inline int osmos_mutex_trylock(pthread_mutex_t *m)
{
  if (!*m && osmos_mutex_init(m, NULL) != 0)
    return ENOMEM;
  return TryEnterCriticalSection(&(*m)->cs) ? 0 : EBUSY;
}
static inline int osmos_mutex_unlock(pthread_mutex_t *m)
{
  LeaveCriticalSection(&(*m)->cs);
  return 0;
}
static inline int osmos_mutex_destroy(pthread_mutex_t *m)
{
  if (*m)
  {
    DeleteCriticalSection(&(*m)->cs);
    free(*m);
    *m = NULL;
  }
  return 0;
}

static inline int osmos_cond_init(pthread_cond_t *c, const void *a)
{
  (void)a;
  osmos_cond_t *x = (osmos_cond_t *)malloc(sizeof *x);
  if (!x)
    return ENOMEM;
  InitializeConditionVariable(&x->cv);
  *c = x;
  return 0;
}
static inline int osmos_cond_wait(pthread_cond_t *c, pthread_mutex_t *m)
{
  if (!*c && osmos_cond_init(c, NULL) != 0)
    return ENOMEM;
  SleepConditionVariableCS(&(*c)->cv, &(*m)->cs, INFINITE);
  return 0;
}
static inline int osmos_cond_timedwait(pthread_cond_t *c, pthread_mutex_t *m,
                                       const struct timespec *ts)
{
  if (!*c && osmos_cond_init(c, NULL) != 0)
    return ENOMEM;
  struct timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  long long ms = (long long)(ts->tv_sec - now.tv_sec) * 1000 +
                 (ts->tv_nsec - now.tv_nsec) / 1000000;
  if (ms < 0)
    ms = 0;
  if (!SleepConditionVariableCS(&(*c)->cv, &(*m)->cs, (DWORD)ms))
    return (GetLastError() == ERROR_TIMEOUT) ? ETIMEDOUT : EINVAL;
  return 0;
}
static inline int osmos_cond_signal(pthread_cond_t *c)
{
  if (*c)
    WakeConditionVariable(&(*c)->cv);
  return 0;
}
static inline int osmos_cond_broadcast(pthread_cond_t *c)
{
  if (*c)
    WakeAllConditionVariable(&(*c)->cv);
  return 0;
}
static inline int osmos_cond_destroy(pthread_cond_t *c)
{
  if (*c)
  {
    free(*c);
    *c = NULL;
  }
  return 0;
}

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
  HANDLE h = CreateThread(NULL, 0, osmos_thread_trampoline, b, 0, NULL);
  if (!h)
  {
    free(b);
    return EAGAIN;
  }
  if (a && a->has_aff)
    SetThreadGroupAffinity(h, &a->aff, NULL);
  *t = h;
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
  /* cpuset is a cpu_set_t bitset (64-bit words); map first set CPU into a
   * GROUP_AFFINITY mask (single-group assumption, fits 8060S). */
  const unsigned long *bits = (const unsigned long *)cpuset_bits;
  a->aff.Group = 0;
  a->aff.Mask = 0;
  for (int i = 0; i < 64 && i < (int)(cpusize * 8); i++)
    if (bits[0] & (1ul << i))
    {
      a->aff.Mask |= ((KAFFINITY)1) << i;
      break;
    }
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