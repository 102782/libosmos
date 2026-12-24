#ifndef OSMOS_PORT_SIGNAL_H
#define OSMOS_PORT_SIGNAL_H
#ifdef _WIN32
#include "port.h"
#include <string.h>

/* Self-contained: MSVC's <signal.h> cannot be reached from here (this file
 * shadows it and cl has no #include_next). Numbers match UCRT where UCRT
 * defines the signal; the extras are POSIX-only and unused by UCRT. */
#ifndef SIGKILL
#define SIGKILL 9 /* POSIX-only (no UCRT equivalent); engine.c uses it in a message and via kill() (WIN-4.2) */
#endif
#ifndef SIGHUP
#define SIGHUP 1
#endif
#ifndef SIGINT
#define SIGINT 2
#endif
#ifndef SIGQUIT
#define SIGQUIT 3
#endif
#ifndef SIGILL
#define SIGILL 4
#endif
#ifndef SIGTRAP
#define SIGTRAP 5
#endif
#ifndef SIGBUS
#define SIGBUS 7
#endif
#ifndef SIGFPE
#define SIGFPE 8
#endif
#ifndef SIGUSR1
#define SIGUSR1 10
#endif
#ifndef SIGUSR2
#define SIGUSR2 12
#endif
#ifndef SIGPIPE
#define SIGPIPE 13
#endif
#ifndef SIGALRM
#define SIGALRM 14
#endif
#ifndef SIGTERM
#define SIGTERM 15
#endif
#ifndef SIGSTKFLT
#define SIGSTKFLT 16
#endif
#ifndef SIGCHLD
#define SIGCHLD 17
#endif
#ifndef SIGCONT
#define SIGCONT 18
#endif
#ifndef SIGTSTP
#define SIGTSTP 20
#endif
#ifndef SIGABRT
#define SIGABRT 22
#endif

#ifndef SIG_DFL
#define SIG_DFL ((void (*)(int))0)
#endif
#ifndef SIG_IGN
#define SIG_IGN ((void (*)(int))1)
#endif
#ifndef SIG_ERR
#define SIG_ERR ((void (*)(int))-1)
#endif

void (*signal(int _Sig, void (*_Func)(int)))(int);
int raise(int _Sig);

#define SIG_BLOCK 0
#define SIG_UNBLOCK 1
#define SIG_SETMASK 2

typedef unsigned long osmos_sigset_t;
#ifndef sigset_t
#define sigset_t osmos_sigset_t
#endif

static inline int sigemptyset(osmos_sigset_t *m)
{
  *m = 0;
  return 0;
}
static inline int sigfillset(osmos_sigset_t *m)
{
  *m = ~0UL;
  return 0;
}
static inline int sigaddset(osmos_sigset_t *m, int sig)
{
  if ((unsigned)sig >= 8 * sizeof *m)
    return -1;
  *m |= 1UL << sig;
  return 0;
}
static inline int sigdelset(osmos_sigset_t *m, int sig)
{
  *m &= ~(1UL << sig);
  return 0;
}

struct sigaction
{
  void (*sa_handler)(int);
  int sa_flags;
  osmos_sigset_t sa_mask;
};
#ifndef SA_RESTART
#define SA_RESTART 0
#endif

static inline int sigaction(int sig, const struct sigaction *act, struct sigaction *old)
{
  void (*prev)(int) = SIG_DFL;
  if (act)
    prev = signal(sig, act->sa_handler);
  if (old)
  {
    memset(old, 0, sizeof *old);
    old->sa_handler = prev;
  }
  return (act && prev == SIG_ERR) ? -1 : 0;
}
#endif
#endif
