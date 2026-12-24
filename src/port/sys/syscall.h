#ifndef OSMOS_PORT_SYS_SYSCALL_H
#define OSMOS_PORT_SYS_SYSCALL_H
#ifdef _WIN32
/* No syscall()/SYS_* ids here; engine.c's pidfd path is guarded by #ifdef SYS_pidfd_open and stays off. */
#endif /* _WIN32 */
#endif /* OSMOS_PORT_SYS_SYSCALL_H */
