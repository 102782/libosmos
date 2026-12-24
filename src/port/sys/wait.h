#ifndef OSMOS_PORT_SYS_WAIT_H
#define OSMOS_PORT_SYS_WAIT_H
#ifdef _WIN32
/* Win32 waitpid emulation (WIN-4.2): exit code packed as (code << 8); no fork() yet,
   so these paths only run if the engine ever gets a real spawn implementation (WIN-5). */
#include <sys/types.h> /* pid_t (MSVC); mingw already defines the W* macros below */

#ifndef WEXITSTATUS
#define WEXITSTATUS(st) (((st) >> 8) & 0xFF)
#endif
#ifndef WIFEXITED
#define WIFEXITED(st) (((st) & 0xFF) == 0)
#endif
#ifndef WIFSIGNALED
#define WIFSIGNALED(st) (((st) & 0x7F) != 0 && ((st) & 0x80) == 0)
#endif
#ifndef WTERMSIG
#define WTERMSIG(st) ((st) & 0x7F)
#endif
#ifndef WNOHANG
#define WNOHANG 1
#endif

pid_t waitpid(pid_t pid, int *status, int options);
#endif /* _WIN32 */
#endif /* OSMOS_PORT_SYS_WAIT_H */
