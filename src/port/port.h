#ifndef OSMOS_PORT_H
#define OSMOS_PORT_H
#if defined(__HIP_DEVICE_COMPILE__)
/* HIP device pass: host bodies are still parsed but never run; these stubs
 * only need to compile. */
#include <stddef.h>
#include <stdio.h>
#define O_RDONLY 0
#define O_WRONLY 1
#define O_RDWR 2
#ifdef __cplusplus
extern "C" { /* .hip TUs are C++; keep these symbols C-linkage to match the C side */
#endif
#ifndef __clang_analyzer__
typedef long long osmos_gfx_ssize_t;
typedef long long osmos_gfx_off_t;
#define ssize_t osmos_gfx_ssize_t
#define off_t osmos_gfx_off_t
#endif
static inline ssize_t pread(int, void *, size_t, off_t) { return 0; }
static inline ssize_t pwrite(int, const void *, size_t, off_t) { return 0; }
static inline int fileno(FILE *) { return -1; }
static inline int access(const char *, int) { return 0; }
#define F_OK 0
#define R_OK 4
#define W_OK 2
#define X_OK 4
/* device pass parses the same headers (pthread shim etc.) as host; the real
   windows.h parses fine here and nothing device-emitted links against it. */
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <time.h>
#ifndef clock_gettime
static inline int clock_gettime(int clk, struct timespec *tp)
{
  (void)clk;
  tp->tv_sec = 0;
  tp->tv_nsec = 0;
  return 0;
}
#define clock_gettime clock_gettime
#endif
static inline int open(const char *, int, ...) { return -1; }
static inline int close(int) { return 0; }
static inline char *getenv(const char *) { return 0; }
static inline int setenv(const char *, const char *, int) { return 0; }
static inline int unsetenv(const char *) { return 0; }
static inline int symlink(const char *, const char *) { return 0; }
static inline int rmdir(const char *) { return 0; }
static inline char *mkdtemp(char *t) { return t; }
static inline int mkdir(const char *, int) { return 0; } /* device pass only parses host mkdir() calls */
#ifndef CLOCK_MONOTONIC
#define CLOCK_MONOTONIC 1
#endif
#ifdef near
#undef near /* windows.h legacy macros break identifiers like `near = 0` */
#undef far
#endif
#ifdef IN
#undef IN /* windows.h param annotations eat IN/OUT (lfm3's `IN = KV * 64`) */
#undef OUT
#undef OPTIONAL
#endif
#ifdef agent_ptr
#undef agent_ptr /* synchapi.h eats hsa_ext_amd's `void** agent_ptr` param */
#endif
#ifndef S_ISDIR
#define S_ISDIR(m) (((m) & 0170000) == 0040000)
#endif
static inline int getpid(void) { return (int)GetCurrentProcessId(); }
static inline void usleep(unsigned us) { (void)us; }
#ifndef O_DIRECT
#define O_DIRECT 0x4000
#endif
#ifndef POSIX_FADV_DONTNEED
#define POSIX_FADV_NORMAL 0
#define POSIX_FADV_DONTNEED 4
#endif
static inline int ioctl(int fd, unsigned long cmd, ...)
{
  (void)fd;
  (void)cmd;
  return -1; /* shortcut: no FICLONE on Windows; callers fall back to copy */
}
#define PROT_NONE 0
#define PROT_READ 1
#define PROT_WRITE 2
#define PROT_EXEC 4
#define MAP_SHARED 0x01
#define MAP_PRIVATE 0x02
#define MAP_ANONYMOUS 0x20
#define MAP_FAILED ((void *)-1)
#define MAP_POPULATE 0x8000
static inline void *mmap(void *, size_t, int, int, int, long long) { return MAP_FAILED; }
static inline int munmap(void *, size_t) { return 0; }
static inline int madvise(void *, size_t, int) { return 0; }
static inline int posix_fadvise(int, long long, long long, int) { return 0; }
/* shortcut: no hsa lib on WIN; hostbw's lock_to_pool call falls back (real decl comes from hsa_ext_amd.h) */
#define STDIN_FILENO 0
#define STDOUT_FILENO 1
#define STDERR_FILENO 2
#ifdef __cplusplus
}
#endif
#elif defined(_WIN32)
#if defined(_MSC_VER) && !defined(__clang__)
#pragma fp_contract(off) /* WIN-13.2/WP1: MSVC 既定の乗算加算融合を無効化（Linux の -ffp-contract=off と揃える） */
#endif
/* POSIX names the tests use; UCRT lacks them or prefixes with _ */
#ifndef S_ISDIR
#define S_ISDIR(m) (((m) & 0170000) == 0040000)
#endif
#ifndef getpid
#define getpid _getpid
#endif
char *realpath(const char *path, char *resolved); /* shortcut: no symlink resolution; upgrade to GetFinalPathNameByHandleA if ever needed */
int mkostemps(char *tmpl, int suffixlen, int flags);
#ifndef POSIX_FADV_DONTNEED
#define POSIX_FADV_NORMAL 0
#define POSIX_FADV_DONTNEED 4
#endif
static inline int ioctl(int fd, unsigned long cmd, ...)
{
  (void)fd;
  (void)cmd;
  return -1; /* shortcut: no FICLONE on Windows; callers fall back to copy */
}
/* Windows portability core for libosmos (WIN-4).
 * Pulled in by every shadow header under src/port on Windows builds.
 * POSIX calls are real functions; where UCRT already claims a name with an
 * incompatible signature (read/write/stat/fstat/...), rename macros map the
 * POSIX spelling onto osmos_* implementations declared right below them.
 * O_* flag values are MSVC _O_*-compatible; POSIX-only extras use high bits. */
#ifdef __HIP_DEVICE_COMPILE__
#define OSMOS_PORT_SKIPPED_ON_DEVICE 1
#else
#if !defined(__GNUC__) && !defined(__clang__) /* TheRock clang does NOT define __GNUC__ on MSVC targets */
#define __attribute__(x) /* GCC attributes (format, etc.) are documentation-only here */
#endif

#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <winsock2.h>
#include <ws2tcpip.h>
#ifdef near
#undef near /* windows.h legacy + sal.h param macros break identifiers (lfm3's IN, hsa_ext_amd's agent_ptr) */
#undef far
#endif
#ifdef IN
#undef IN
#undef OUT
#undef OPTIONAL
#endif
#ifdef agent_ptr
#undef agent_ptr
#endif
#include <share.h>
#include <fcntl.h>
#include <io.h>
#include <direct.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <stdint.h>
#include <stddef.h>
#include <stdarg.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h> /* __iso_volatile_*, _ReadWriteBarrier (WIN-13.5/WP4 atomics) */
#endif
#if defined(__HIP__)
/* UCRT declares clock_t clock(); HIP declares __device__ long long clock().
 * Differing only in return type cannot be overloaded — rename HIP's spelling
 * in HIP TUs. Host code uses std::chrono only, never bare clock(). */
#define clock osmos_hip_clock
#endif
#ifdef near /* windows.h legacy macros collide with test variable names */
#undef near
#endif
#ifdef far
#undef far
#endif
#ifdef __cplusplus
extern "C" { /* the .hip tests are C++; their calls must reach the C definitions in port_win.c */
#endif

typedef int socklen_t;
#ifndef SSIZE_T_DEFINED
#define SSIZE_T_DEFINED
typedef SSIZE_T ssize_t;
#ifndef _MODE_T_DEFINED
typedef int mode_t;
#endif
#endif

/* --- open() flags (see port_win.c: osmos_open_impl passes low bits to _sopen) --- */
#ifndef O_RDONLY
#define O_RDONLY 0x0000
#endif
#ifndef O_WRONLY
#define O_WRONLY 0x0001
#endif
#ifndef O_RDWR
#define O_RDWR 0x0002
#endif
#ifndef O_APPEND
#define O_APPEND 0x0008
#endif
#ifndef O_CREAT
#define O_CREAT 0x0100
#endif
#ifndef O_TRUNC
#define O_TRUNC 0x0200
#endif
#ifndef O_EXCL
#define O_EXCL 0x0400
#endif
#ifndef O_BINARY
#define O_BINARY 0x8000
#endif
#ifndef O_CLOEXEC
#define O_CLOEXEC 0x0080 /* == _O_NOINHERIT */
#endif
#ifndef O_NONBLOCK
#define O_NONBLOCK 0x0020 /* shim-private bit (UCRT has no O_NONBLOCK); pipe2 honors it, fcntl() records it (see port_win.c) */
#endif
#ifndef F_DUPFD
#define F_DUPFD 0
#endif
#ifndef F_GETFD
#define F_GETFD 1
#endif
#ifndef F_SETFD
#define F_SETFD 2
#endif
#ifndef F_GETFL
#define F_GETFL 3
#endif
#ifndef F_SETFL
#define F_SETFL 4
#endif
#ifndef F_DUPFD_CLOEXEC
#define F_DUPFD_CLOEXEC 1030
#endif
int fcntl(int fd, int cmd, ...);
int pipe2(int fds[2], int flags);
#define OSMOS_O_DIRECT 0x040000
#define OSMOS_O_DIRECTORY 0x020000
#define OSMOS_O_NOFOLLOW 0x010000
#define OSMOS_O_PREAD 0x080000 /* pread-only fd: overlapped handle */
#define O_PREAD OSMOS_O_PREAD  /* 設計指示書 WP3 変更2。Linux では 0x80000==O_CLOEXEC(02000000) で無害 */
#ifndef O_DIRECT
#define O_DIRECT OSMOS_O_DIRECT
#endif
#ifndef O_DIRECTORY
#define O_DIRECTORY OSMOS_O_DIRECTORY
#endif
#ifndef O_NOFOLLOW
#define O_NOFOLLOW OSMOS_O_NOFOLLOW
#endif
#ifndef O_ACCMODE
#define O_ACCMODE 0x0003
#endif
#ifndef F_OK
#define F_OK 0
#endif
#ifndef R_OK
#define R_OK 4
#endif
#ifndef W_OK
#define W_OK 2
#endif
#ifndef X_OK
#define X_OK 1
#endif
#ifndef S_ISREG
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#endif
#ifndef S_ISDIR
#define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#endif
/* POSIX permission bits: UCRT spells them _S_* only */
#ifndef S_IRUSR
#define S_IRWXU 0700
#define S_IRUSR 0400
#define S_IWUSR 0200
#define S_IXUSR 0100
#define S_IRWXG 0070
#define S_IRGRP 0040
#define S_IWGRP 0020
#define S_IXGRP 0010
#define S_IRWXO 0007
#define S_IROTH 0004
#define S_IWOTH 0002
#define S_IXOTH 0001
#endif

/* --- stat: UCRT struct stat has no timespec; wrap whole struct (rewrites stat() calls too) ---
 * port.h includes <sys/stat.h> above, so later source includes of it are guarded no-ops. */

/* --- CPU affinity sets (lane.c; 8060S is a single processor group) ---
   MSVC's C parser rejects sizeof as the RHS operand of '>>' (C2143), so the
   per-word bit count is one enum constant instead of inline sizeof text. */
#ifndef CPU_SETSIZE
#define CPU_SETSIZE 1024
enum { OSMOS_CPU_BITS = 8 * sizeof(unsigned long) };
typedef struct
{
  unsigned long bits[CPU_SETSIZE / OSMOS_CPU_BITS];
} cpu_set_t;
#define CPU_ZERO(s) memset((s), 0, sizeof *(s))
#define CPU_SET(cpu, s) ((s)->bits[(cpu) / OSMOS_CPU_BITS] |= 1UL << ((cpu) % OSMOS_CPU_BITS))
#define CPU_ISSET(cpu, s) (((s)->bits[(cpu) / OSMOS_CPU_BITS] >> ((cpu) % OSMOS_CPU_BITS)) & 1UL)
int sched_getaffinity(int pid, size_t cpusize, cpu_set_t *set);
#endif

#define read osmos_port_read /* not osmos_read: engine.h's public API owns that name */
#define write osmos_write
#define getcwd osmos_getcwd
#define fstat osmos_fstat
#define lstat osmos_lstat
#define access osmos_access
#define mkdir osmos_mkdir
int mkdir(const char *path, ...); /* POSIX form; the mode is ignored on Windows */

struct osmos_stat
{
  unsigned long long st_dev, st_ino;
  unsigned st_mode, st_uid;
  long long st_size;   /* bytes */
  long long st_mtime;  /* seconds */
  struct timespec st_mtim; /* filled by port_win.c from UCRT st_mtime */
};
#define stat osmos_stat /* must precede every decl below using struct stat */
int stat(const char *path, struct stat *st);

/* --- fd / path I/O (implemented in port/port_win.c) --- */
int open(const char *path, int flags, ...);
ssize_t read(int fd, void *buf, size_t n);
ssize_t write(int fd, const void *buf, size_t n);
ssize_t pread(int fd, void *buf, size_t n, long long off);
ssize_t pwrite(int fd, const void *buf, size_t n, long long off);

/* POSIX large-file stdio: UCRT has only the _-prefixed i64 forms, and its sys/types off_t is a 32-bit long -
   model shard offsets pass 2GB, so widen it for every WIN TU (-include port.h runs before them) (WIN-5.1) */
#define off_t long long
int fseeko(FILE *f, off_t off, int whence);
off_t ftello(FILE *f);
int fsync(int fd);
int ftruncate(int fd, long long len);
int fstat(int fd, struct stat *st);
int lstat(const char *path, struct stat *st);
int access(const char *path, int mode);
int unlink(const char *path);
int rmdir(const char *path);
int dup(int fd);
int dup2(int fd, int to);
#define lseek _lseeki64
#define geteuid() 0 /* shortcut: NT ACL ownership; POSIX uid checks pass trivially (WIN-6 if serve security matters) */
#ifndef PATH_MAX
#define PATH_MAX 4096
#endif
int close(int fd); /* real function: fam->close() member must survive */
static inline int getpid(void) { return (int)GetCurrentProcessId(); }
typedef int pid_t; /* MSVC headers do not define it (api.h Engine.pid) */
static inline pid_t getppid(void) { return 0; } /* shortcut: no fork() on Win; child-race check unused, revisit if spawn emulation lands */
/* WIN-6.1 engine spawn (port_win.c): CreateProcess replacement for fork+exec; serve picks the
   passed socketpair ends up via the OSMOS_SPAWN_IN/OUT env vars the spawn sets. */
pid_t osmos_win_spawn(char *const argv[], int child_in, int child_out);
void osmos_win_child_stdio(void);
int osmos_stdin_fd(void);
int osmos_out_fd(void); /* protocol stdout end: the OSMOS_SPAWN_OUT socket as an api child, else fd 1 */
#ifdef _MSC_VER /* UCRT lacks these; mingw-w64 has all of them natively (WIN-4.2) */
pid_t fork(void);
int kill(pid_t pid, int sig);
ssize_t readlink(const char *path, char *buf, size_t bufsiz);
int unsetenv(const char *name);
int setenv(const char *name, const char *value, int overwrite);
int symlink(const char *oldpath, const char *newpath);
int mkostemp(char *tmpl, int flags);
int mkstemp(char *tmpl);
char *strtok_r(char *str, const char *delim, char **saveptr);
void *memmem(const void *hay, size_t hn, const void *needle, size_t nn);
void qsort_r(void *base, size_t n, size_t sz,
             int (*cmp)(const void *, const void *, void *), void *arg);
#ifndef __clang__ /* clang ships these builtins (the windows-msvc target defines _MSC_VER too); the WIN-4.2 stubs are for cl */
int __builtin_cpu_init(void);
int __builtin_cpu_supports(const char *feat);
#endif
#endif
int nanosleep(const struct timespec *req, struct timespec *rem);
static inline int usleep(unsigned us)
{
  const struct timespec ts = {(time_t)(us / 1000000u), (long)(us % 1000000u) * 1000L};
  return nanosleep(&ts, NULL);
}
static inline unsigned int sleep(unsigned s)
{
  Sleep(s * 1000u);
  return 0;
}

#ifndef ELOOP
#define ELOOP 62
#endif
#ifndef ENAMETOOLONG
#define ENAMETOOLONG 36
#endif
#ifndef EINVAL
#define EINVAL 22
#endif
#ifndef ENOENT
#define ENOENT 2
#endif
#ifndef EEXIST
#define EEXIST 17
#endif
#ifndef EAGAIN
#define EAGAIN WSAEWOULDBLOCK
#endif
#ifndef EWOULDBLOCK
#define EWOULDBLOCK WSAEWOULDBLOCK
#endif

/* --- mmap --- */
#define PROT_NONE 0
#define PROT_READ 1
#define PROT_WRITE 2
#define PROT_EXEC 4
#define MAP_SHARED 0x01
#define MAP_PRIVATE 0x02
#define MAP_ANONYMOUS 0x20
#define MAP_FAILED ((void *)-1)
#ifndef MAP_POPULATE
#define MAP_POPULATE 0x8000
#endif
#define MADV_NORMAL 0
#define MADV_SEQUENTIAL 1
#define MADV_RANDOM 2
#define MADV_WILLNEED 3
#define MADV_DONTNEED 4
#define MADV_HUGEPAGE 14
#define MADV_POPULATE_WRITE 23
void *mmap(void *addr, size_t len, int prot, int flags, int fd, long long off);
int munmap(void *addr, size_t len);
int madvise(void *addr, size_t len, int advice);

#define POSIX_FADV_NORMAL 0
#define POSIX_FADV_SEQUENTIAL 1
#define POSIX_FADV_RANDOM 2
#define POSIX_FADV_WILLNEED 3
#define POSIX_FADV_DONTNEED 4
static inline int posix_fadvise(int fd, long long off, long long len, int adv)
{
  (void)fd; (void)off; (void)len; (void)adv;
  return 0;
}

/* --- flock --- */
#define LOCK_SH 1
#define LOCK_EX 2
#define LOCK_NB 4
#define LOCK_UN 8
int flock(int fd, int op);

/* --- *at() family (dirfd-relative; flattened via GetFinalPathNameByHandle) --- */
#ifndef AT_FDCWD
#define AT_FDCWD (-100)
#endif
#ifndef AT_SYMLINK_NOFOLLOW
#define AT_SYMLINK_NOFOLLOW 0x100
#endif
#ifndef AT_REMOVEDIR
#define AT_REMOVEDIR 0x200
#endif
int fstatat(int dirfd, const char *rel, struct stat *st, int flags);
int faccessat(int dirfd, const char *rel, int mode, int flags);
int unlinkat(int dirfd, const char *rel, int flags);
int renameat(int odf, const char *oldp, int ndf, const char *newp);
int openat(int dirfd, const char *rel, int flags, ...);

/* --- misc --- */
char *mkdtemp(char *tmpl);
int getrandom(void *buf, size_t len, unsigned flags);
#define _SC_NPROCESSORS_ONLN 85
#define _SC_PAGESIZE 50 /* the name's value is ours alone (glibc's 30): sysconf below is the only reader */
long sysconf(int name);
int nanosleep(const struct timespec *req, struct timespec *rem);
const char *strsignal(int sig);
char *getcwd(char *buf, size_t cap);

#if !defined(CLOCK_MONOTONIC)
#define CLOCK_MONOTONIC 1
#define CLOCK_REALTIME 0
static inline int clock_gettime(int clk, struct timespec *ts)
{
  if (clk == CLOCK_MONOTONIC)
  {
    static LARGE_INTEGER hz; /* constant since boot: a racing first call writes the same value */
    LARGE_INTEGER c;
    if (!hz.QuadPart)
      QueryPerformanceFrequency(&hz);
    QueryPerformanceCounter(&c);
    ts->tv_sec = (time_t)(c.QuadPart / hz.QuadPart);
    ts->tv_nsec = (long)(c.QuadPart % hz.QuadPart * 1000000000ll / hz.QuadPart);
    return 0;
  }
  FILETIME ft;
  GetSystemTimePreciseAsFileTime(&ft);
  ULARGE_INTEGER u;
  u.LowPart = ft.dwLowDateTime;
  u.HighPart = ft.dwHighDateTime;
  u.QuadPart -= 116444736000000000ull;
  ts->tv_sec = (long)(u.QuadPart / 10000000ull);
  ts->tv_nsec = (long)((u.QuadPart % 10000000ull) * 100);
  return 0;
}
#endif

/* --- GCC's __atomic_* builtins (lane.c): MSVC's interlocked intrinsics.
   every order becomes a full barrier (x86: Interlocked* fences anyway, a safe superset).
   shortcut: only the widths lane.c uses (_Bool/int/unsigned/uint64); add others when a TU needs them. --- */
#if defined(_MSC_VER) && !defined(__clang__)
#define __ATOMIC_RELAXED 0
#define __ATOMIC_ACQUIRE 1
#define __ATOMIC_RELEASE 2
#define __ATOMIC_ACQ_REL 3
#define __ATOMIC_SEQ_CST 4
#define OSMOS_IA_1(fn, p, v) ((sizeof(*(p)) == 1) ? (long long)fn##8((volatile signed char *)(p), (signed char)(v)) \
                             : (sizeof(*(p)) == 8) ? fn##64((volatile long long *)(p), (long long)(v)) \
                                                   : (long long)fn((volatile long *)(p), (long)(v)))
static __forceinline long long osmos_atomic_load(const volatile void *p, size_t n)
{
  const long long v = n == 1   ? __iso_volatile_load8((const volatile __int8 *)p)
                      : n == 8 ? __iso_volatile_load64((const volatile __int64 *)p)
                               : __iso_volatile_load32((const volatile __int32 *)p);
  _ReadWriteBarrier();
  return v;
}
static __forceinline void osmos_atomic_store(volatile void *p, long long v, size_t n)
{
  _ReadWriteBarrier();
  if (n == 1)
    __iso_volatile_store8((volatile __int8 *)p, (__int8)v);
  else if (n == 8)
    __iso_volatile_store64((volatile __int64 *)p, v);
  else
    __iso_volatile_store32((volatile __int32 *)p, (__int32)v);
}
#define __atomic_load_n(p, order) osmos_atomic_load((p), sizeof(*(p)))
#define __atomic_fetch_add(p, v, order) OSMOS_IA_1(_InterlockedExchangeAdd, p, v)
#define __atomic_fetch_sub(p, v, order) OSMOS_IA_1(_InterlockedExchangeAdd, p, -(long long)(v))
#define __atomic_add_fetch(p, v, order) (OSMOS_IA_1(_InterlockedExchangeAdd, p, v) + (long long)(v))
#define __atomic_sub_fetch(p, v, order) (OSMOS_IA_1(_InterlockedExchangeAdd, p, -(long long)(v)) - (long long)(v))
#define __atomic_exchange_n(p, v, order) OSMOS_IA_1(_InterlockedExchange, p, v)
#define __atomic_store_n(p, v, order) \
  ((order) == __ATOMIC_SEQ_CST ? (void)__atomic_exchange_n(p, v, order) \
                               : osmos_atomic_store((p), (long long)(v), sizeof(*(p))))
#endif

#ifdef __cplusplus
} /* extern "C" (WIN host decls) */
#endif
#endif /* __HIP_DEVICE_COMPILE__ (port skip) */
#endif /* _WIN32 */
#endif /* OSMOS_PORT_H */