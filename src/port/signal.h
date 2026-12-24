#ifndef OSMOS_PORT_SIGNAL_H
#define OSMOS_PORT_SIGNAL_H
#ifdef _WIN32
#include "port.h"
#include <string.h>

/* Self-contained: MSVC's <signal.h> cannot be reached from here (this file
 * shadows it and cl has no #include_next). Numbers match UCRT where UCRT
 * defines the signal; the extras are POSIX-only and unused by UCRT. */
#ifndef _INC_SIGNAL /* if UCRT's signal.h got in first, reuse its constants */
#define SIGHUP 1
#define SIGINT 2
#define SIGQUIT 3
#define SIGILL 4
#define SIGTRAP 5
#define SIGABRT_COMPAT 6
#define SIGBUS 7
#define SIGFPE 8
#define SIGUSR1 10
#define SIGUSR2 12
#define SIGPIPE 13
#define SIGALRM 14
#define SIGTERM 15
#define SIGSTKFLT 16
#define SIGCHLD 17
#define SIGCONT 18
#define SIGSTOP 19
#define SIGTSTP 20
#define SIGBREAK 21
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
