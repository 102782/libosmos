#ifndef OSMOS_PORT_SYS_PRCTL_H
#define OSMOS_PORT_SYS_PRCTL_H
#ifdef _WIN32
/* No prctl on Windows; the only use is PR_SET_PDEATHSIG after fork(), and there is no fork() here. */
#define PR_SET_PDEATHSIG 1
static inline int prctl(int option, ...) { (void)option; return 0; }
#endif /* _WIN32 */
#endif /* OSMOS_PORT_SYS_PRCTL_H */
