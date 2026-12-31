/* port_win.c — Windows implementations for the POSIX surface declared in
 * src/port/port.h and the shadow headers (WIN-4).
 * Compile with -Isrc/port; every caller gets port.h through the shadows. */
#ifdef _WIN32

#include "port.h"
#include "sys/wait.h" /* waitpid/WNOHANG live here in the port (WIN-4.2) */
#include <stdbool.h>  /* engine_pump stub below (WIN-4.2) */

#include <ctype.h>
#include <direct.h>
#include <limits.h> /* PATH_MAX for realpath */
#define _CRT_RAND_S
#include <stdlib.h>
#include <sys/stat.h>
#include <sys/types.h>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <intrin.h>  /* __cpuid/__cpuidex/_xgetbv (WIN-13.3/S-3) */
#include <string.h>  /* strcmp in __builtin_cpu_supports */

#include "dirent.h"
#include "sys/uio.h"
#include "sys/socket.h"

#define OSMOS_MAP_FAILED ((void *)-1)

/* ------------------------------------------------------------------ */
/* small helpers                                                       */
/* ------------------------------------------------------------------ */

static void fill_stat(const struct __stat64 *s, struct osmos_stat *out)
{
  out->st_dev = (unsigned long long)s->st_dev;
  out->st_ino = (unsigned long long)s->st_ino;
  out->st_mode = (unsigned)s->st_mode;
  out->st_uid = 0;
  out->st_size = (long long)s->st_size;
  out->st_mtime = (long long)s->st_mtime;
  out->st_mtim.tv_sec = (time_t)s->st_mtime;
  out->st_mtim.tv_nsec = 0;
}

/* Resolve (dirfd, rel) to a plain path in `out`. Returns NULL on failure. */
static const char *resolve_at(int dirfd, const char *rel, char *out,
                              size_t cap)
{
  if (rel[0] == '/' || rel[0] == '\\' || rel[1] == ':' || dirfd < 0)
    return rel; /* absolute, or AT_FDCWD */
  HANDLE h = (HANDLE)_get_osfhandle(dirfd);
  if (h == INVALID_HANDLE_VALUE)
    return NULL;
  char full[PATH_MAX];
  DWORD n = GetFinalPathNameByHandleA(h, full, sizeof full, 0);
  if (n == 0 || n >= sizeof full)
    return NULL;
  const char *base = full;
  if (strncmp(base, "\\\\?\\UNC", 7) == 0)
    return NULL; /* UNC dirs unsupported here */
  if (strncmp(base, "\\\\?\\", 4) == 0)
    base += 4;
  int w = _snprintf(out, cap, "%s\\%s", base, rel);
  return (w > 0 && (size_t)w < cap) ? out : NULL;
}

/* ------------------------------------------------------------------ */
/* socket fd registry (WIN-6.1)                                        */
/* ------------------------------------------------------------------ */

/* pipe2/socket/accept4 hand out raw Winsock fds the CRT table does not know, so
   read/write/close/fcntl must not route them through _read/_close. 256 slots cover the api
   server peak (128 conns + listener + pipes); overflow closes the socket and returns EMFILE.
   SRWLOCK: api threads check is_sock on every I/O (shared) while accept/close register (exclusive). */
static SRWLOCK g_sock_lock = SRWLOCK_INIT;
static int g_sock_fds[256];
static int g_sock_n;

static bool osmos_is_sock(int fd)
{
  bool found = false;
  AcquireSRWLockShared(&g_sock_lock);
  for (int i = 0; i < g_sock_n; i++)
    if (g_sock_fds[i] == fd)
    {
      found = true;
      break;
    }
  ReleaseSRWLockShared(&g_sock_lock);
  return found;
}

static bool osmos_reg_sock(int fd)
{
  bool ok;
  AcquireSRWLockExclusive(&g_sock_lock);
  ok = g_sock_n < (int)(sizeof g_sock_fds / sizeof g_sock_fds[0]);
  if (ok)
    g_sock_fds[g_sock_n++] = fd;
  ReleaseSRWLockExclusive(&g_sock_lock);
  return ok;
}

static void osmos_unreg_sock(int fd)
{
  AcquireSRWLockExclusive(&g_sock_lock);
  for (int i = 0; i < g_sock_n; i++)
    if (g_sock_fds[i] == fd)
    {
      g_sock_fds[i] = g_sock_fds[--g_sock_n];
      return;
    }
  ReleaseSRWLockExclusive(&g_sock_lock);
}

/* ------------------------------------------------------------------ */
/* open / close                                                        */
/* ------------------------------------------------------------------ */

/* Translate our oflag (port.h values, MSVC-compatible low bits + OSMOS_*
 * high bits) into CreateFileA pieces. Returns fd, or -1. */
static int open_common(const char *path, int oflag, int mode)
{
  int special = oflag & (OSMOS_O_DIRECT | OSMOS_O_DIRECTORY |
                         OSMOS_O_NOFOLLOW | OSMOS_O_PREAD);
  int base = (oflag & ~special) | _O_BINARY;

  if (oflag & OSMOS_O_NOFOLLOW)
  {
    DWORD attr = GetFileAttributesA(path);
    if (attr != INVALID_FILE_ATTRIBUTES &&
        (attr & FILE_ATTRIBUTE_REPARSE_POINT))
    {
      errno = ELOOP;
      return -1;
    }
  }

  if (!special)
    return _sopen(path, base, _SH_DENYNO, (mode & 0777) ? (mode & 0777) : 0666);

  /* Special flags need a real CreateFileA handle. */
  DWORD access = 0, disp = 0;
  int rw = base & (O_RDWR | O_WRONLY);
  if (rw == O_RDWR)
    access = GENERIC_READ | GENERIC_WRITE;
  else if (rw == O_WRONLY)
    access = GENERIC_WRITE;
  else
    access = GENERIC_READ;

  if ((base & (O_CREAT | O_EXCL)) == (O_CREAT | O_EXCL))
    disp = CREATE_NEW;
  else if (base & O_CREAT)
    disp = OPEN_ALWAYS;
  else if (base & O_TRUNC)
    disp = TRUNCATE_EXISTING;
  else
    disp = OPEN_EXISTING;

  DWORD flags = FILE_FLAG_BACKUP_SEMANTICS; /* also allows directories */
  if (oflag & OSMOS_O_DIRECT)
    flags |= FILE_FLAG_NO_BUFFERING;
  if (oflag & (OSMOS_O_DIRECT | OSMOS_O_PREAD)) /* pread from many threads: a synchronous handle serialises them */
    flags |= FILE_FLAG_OVERLAPPED;

  HANDLE h = CreateFileA(path, access, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                         NULL, disp, flags | FILE_FLAG_POSIX_SEMANTICS, NULL);
  if (h == INVALID_HANDLE_VALUE)
  {
    const DWORD e = GetLastError();
    errno = e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND ? ENOENT
            : e == ERROR_FILE_EXISTS || e == ERROR_ALREADY_EXISTS  ? EEXIST
            : e == ERROR_ACCESS_DENIED || e == ERROR_SHARING_VIOLATION ? EACCES
                                                                    : EIO;
    return -1;
  }

  if ((base & O_TRUNC) && !(base & O_CREAT) && disp != TRUNCATE_EXISTING)
    SetEndOfFile(h);

  int osf = _O_NOINHERIT;
  if (rw == O_RDWR)
    osf = _O_RDWR | _O_NOINHERIT;
  else if (rw == O_WRONLY)
    osf = _O_WRONLY | _O_NOINHERIT;
  else
    osf = _O_RDONLY | _O_NOINHERIT;

  int fd = _open_osfhandle((intptr_t)h, osf);
  if (fd < 0)
  {
    CloseHandle(h);
    return -1;
  }
  return fd;
}

int open(const char *path, int flags, ...)
{
  mode_t mode = 0;
  if (flags & O_CREAT)
  {
    va_list ap;
    va_start(ap, flags);
    mode = (mode_t)va_arg(ap, int);
    va_end(ap);
  }
  return open_common(path, flags, (int)mode);
}

int openat(int dirfd, const char *rel, int flags, ...)
{
  mode_t mode = 0;
  if (flags & O_CREAT)
  {
    va_list ap;
    va_start(ap, flags);
    mode = (mode_t)va_arg(ap, int);
    va_end(ap);
  }
  char buf[PATH_MAX];
  const char *p = resolve_at(dirfd, rel, buf, sizeof buf);
  if (!p)
    return -1;
  return open_common(p, flags, (int)mode);
}

int close(int fd)
{
  if (osmos_is_sock(fd))
  {
    if (getenv("OSMOS_SPAWN_IN")) /* wiring trace: only the spawn child, to its shared console */
      fprintf(stderr, "osmos-wiring: child close sock fd=%d\n", fd);
    osmos_unreg_sock(fd);
    return closesocket((SOCKET)(INT_PTR)fd) == 0 ? 0 : -1;
  }
  return _close(fd);
}

/* ------------------------------------------------------------------ */
/* fd I/O                                                              */
/* ------------------------------------------------------------------ */

ssize_t read(int fd, void *buf, size_t n)
{
  if (osmos_is_sock(fd)) /* socketpair ends are not in the CRT fd table (WIN-6.1) */
    return osmos_recv(fd, buf, n, 0);
  size_t done = 0;
  while (done < n)
  {
    unsigned chunk = (n - done > UINT_MAX) ? UINT_MAX : (unsigned)(n - done);
    int r = _read(fd, (char *)buf + done, chunk);
    if (r < 0)
      return (done > 0) ? (ssize_t)done : -1;
    if (r == 0)
      break; /* EOF */
    done += (size_t)r;
    break; /* POSIX read may return short; caller loops */
  }
  return (ssize_t)done;
}

ssize_t write(int fd, const void *buf, size_t n)
{
  if (osmos_is_sock(fd))
    return osmos_send(fd, buf, n, 0);
  size_t done = 0;
  while (done < n)
  {
    unsigned chunk = (n - done > UINT_MAX) ? UINT_MAX : (unsigned)(n - done);
    int r = _write(fd, (const char *)buf + done, chunk);
    if (r < 0)
      return (done > 0) ? (ssize_t)done : -1;
    done += (size_t)r;
    if ((size_t)r < chunk)
      break;
  }
  return (ssize_t)done;
}

/* positioned I/O: works on synchronous and overlapped handles; the event is this call's own, so threads may share fd */
static ssize_t pio(int fd, void *buf, size_t n, long long off, bool wr)
{
  HANDLE h = (HANDLE)_get_osfhandle(fd);
  if (h == INVALID_HANDLE_VALUE)
    return -1;
  OVERLAPPED ov;
  memset(&ov, 0, sizeof ov);
  ov.Offset = (DWORD)(off & 0xFFFFFFFF);
  ov.OffsetHigh = (DWORD)((off >> 32) & 0xFFFFFFFF);
  if (!(ov.hEvent = CreateEventW(NULL, TRUE, FALSE, NULL)))
    return errno = EIO, -1;
  const DWORD chunk = n > 0x40000000u ? 0x40000000u : (DWORD)n; /* 1 GiB: a short count, still sector-aligned */
  DWORD got = 0, e = 0;
  if (!(wr ? WriteFile(h, buf, chunk, NULL, &ov) : ReadFile(h, buf, chunk, NULL, &ov)))
    e = GetLastError();
  if ((e == 0 || e == ERROR_IO_PENDING))
    e = GetOverlappedResult(h, &ov, &got, TRUE) ? 0 : GetLastError();
  CloseHandle(ov.hEvent);
  if (e == 0)
    return (ssize_t)got;
  if (!wr && (e == ERROR_HANDLE_EOF || e == ERROR_BROKEN_PIPE))
    return 0;
  LARGE_INTEGER size; /* unbuffered: the unaligned offset of the file's own end is refused, where Linux reads 0 */
  if (!wr && e == ERROR_INVALID_PARAMETER && GetFileSizeEx(h, &size) && off >= size.QuadPart)
    return 0;
  errno = e == ERROR_INVALID_PARAMETER ? EINVAL : EIO; /* EINVAL: an unaligned read of an O_DIRECT fd, as Linux */
  return -1;
}
ssize_t pread(int fd, void *buf, size_t n, long long off) { return pio(fd, buf, n, off, false); }
ssize_t pwrite(int fd, const void *buf, size_t n, long long off) { return pio(fd, (void *)buf, n, off, true); }

int fsync(int fd)
{
  HANDLE h = (HANDLE)_get_osfhandle(fd);
  return (h != INVALID_HANDLE_VALUE && FlushFileBuffers(h)) ? 0 : -1;
}

int ftruncate(int fd, long long len)
{
  return (_chsize_s(fd, (__int64)len) == 0) ? 0 : -1;
}

int dup(int fd) { return _dup(fd); }
int dup2(int fd, int to) { return _dup2(fd, to); }

/* ------------------------------------------------------------------ */
/* stat family                                                         */
/* ------------------------------------------------------------------ */

int stat(const char *path, struct osmos_stat *st)
{
  struct __stat64 s;
  if (_stat64(path, &s) != 0)
    return -1;
  fill_stat(&s, st);
  return 0;
}

int lstat(const char *path, struct osmos_stat *st)
{
  struct __stat64 s;
  if (_stat64(path, &s) != 0) /* Windows has no lstat: same as stat */
    return -1;
  fill_stat(&s, st);
  return 0;
}

int fstat(int fd, struct osmos_stat *st)
{
  struct __stat64 s;
  if (_fstat64(fd, &s) != 0)
    return -1;
  fill_stat(&s, st);
  return 0;
}

int access(const char *path, int mode)
{
  return _access(path, mode == X_OK ? 4 /* read as proxy */ : mode);
}

int unlink(const char *path) { return _unlink(path); }
int rmdir(const char *path) { return _rmdir(path); }

int mkdir(const char *path, ...)
{
  return _mkdir(path); /* mode argument ignored (shadowed via osmos_mkdir) */
}

int fstatat(int dirfd, const char *rel, struct osmos_stat *st, int flags)
{
  char buf[PATH_MAX];
  const char *p = resolve_at(dirfd, rel, buf, sizeof buf);
  if (!p)
    return -1;
  return (flags & AT_SYMLINK_NOFOLLOW) ? lstat(p, st) : stat(p, st);
}

int faccessat(int dirfd, const char *rel, int mode, int flags)
{
  char buf[PATH_MAX];
  const char *p = resolve_at(dirfd, rel, buf, sizeof buf);
  if (!p)
    return -1;
  (void)flags;
  return access(p, mode);
}

int unlinkat(int dirfd, const char *rel, int flags)
{
  char buf[PATH_MAX];
  const char *p = resolve_at(dirfd, rel, buf, sizeof buf);
  if (!p)
    return -1;
  return (flags & AT_REMOVEDIR) ? _rmdir(p) : _unlink(p);
}

int renameat(int odf, const char *oldp, int ndf, const char *newp)
{
  char a[PATH_MAX], b[PATH_MAX];
  const char *pa = resolve_at(odf, oldp, a, sizeof a);
  const char *pb = resolve_at(ndf, newp, b, sizeof b);
  if (!pa || !pb)
    return -1;
  if (_access(pb, 0) == 0)
    _unlink(pb); /* POSIX rename replaces; Windows rename does not */
  return rename(pa, pb);
}

/* ------------------------------------------------------------------ */
/* mmap                                                                */
/* ------------------------------------------------------------------ */

/* Registry so munmap knows whether a block is a file-mapping view (and can
 * close the section handle) or a VirtualAlloc anonymous block. */
struct map_ent
{
  void *base;
  HANDLE section;
  struct map_ent *next;
};
static CRITICAL_SECTION map_lock;
static struct map_ent *map_list;
static INIT_ONCE map_once = INIT_ONCE_STATIC_INIT;

static BOOL CALLBACK map_init(PINIT_ONCE o, PVOID *c, PVOID *r)
{
  (void)o; (void)c; (void)r;
  InitializeCriticalSection(&map_lock);
  return TRUE;
}

static void map_add(void *base, HANDLE section)
{
  struct map_ent *e = (struct map_ent *)malloc(sizeof *e);
  if (!e)
    return;
  e->base = base;
  e->section = section;
  InitOnceExecuteOnce(&map_once, map_init, NULL, NULL);
  EnterCriticalSection(&map_lock);
  e->next = map_list;
  map_list = e;
  LeaveCriticalSection(&map_lock);
}

static HANDLE map_take(void *base)
{
  HANDLE sec = NULL;
  InitOnceExecuteOnce(&map_once, map_init, NULL, NULL);
  EnterCriticalSection(&map_lock);
  struct map_ent **pp = &map_list;
  while (*pp)
  {
    if ((*pp)->base == base)
    {
      struct map_ent *dead = *pp;
      *pp = dead->next;
      sec = dead->section;
      free(dead);
      break;
    }
    pp = &(*pp)->next;
  }
  LeaveCriticalSection(&map_lock);
  return sec;
}

void *mmap(void *addr, size_t len, int prot, int flags, int fd, long long off)
{
  (void)addr;
  if (flags & MAP_ANONYMOUS)
  {
    DWORD protect = PAGE_NOACCESS;
    if (prot & PROT_WRITE)
      protect = (prot & PROT_EXEC) ? PAGE_EXECUTE_READWRITE : PAGE_READWRITE;
    else if (prot & PROT_READ)
      protect = (prot & PROT_EXEC) ? PAGE_EXECUTE_READ : PAGE_READONLY;
    void *p = VirtualAlloc(NULL, len, MEM_COMMIT | MEM_RESERVE, protect);
    return p ? p : OSMOS_MAP_FAILED;
  }

  HANDLE h = (HANDLE)_get_osfhandle(fd);
  if (h == INVALID_HANDLE_VALUE)
    return OSMOS_MAP_FAILED;

  DWORD protect = PAGE_WRITECOPY;
  if (prot & PROT_WRITE)
    protect = (flags & MAP_SHARED) ? PAGE_READWRITE : PAGE_WRITECOPY;
  else if (prot & PROT_READ)
    protect = PAGE_READONLY;

  LARGE_INTEGER sz;
  if (!GetFileSizeEx(h, &sz))
    return OSMOS_MAP_FAILED;
  if ((size_t)sz.QuadPart < len)
  {
    /* extend file to mapping length (POSIX behaviour) */
    LARGE_INTEGER want;
    want.QuadPart = (LONGLONG)len;
    SetFilePointerEx(h, want, NULL, FILE_BEGIN);
    SetEndOfFile(h);
  }

  HANDLE sec = CreateFileMappingA(h, NULL, protect, 0, 0, NULL);
  if (!sec)
    return OSMOS_MAP_FAILED;

  SIZE_T view = 0; /* whole file/section when 0-ish; use len explicitly */
  void *p = MapViewOfFile(sec,
                          protect == PAGE_READWRITE ? FILE_MAP_WRITE
                          : protect == PAGE_WRITECOPY ? FILE_MAP_COPY
                                                      : FILE_MAP_READ,
                          (DWORD)(off >> 32), (DWORD)(off & 0xFFFFFFFF), len);
  if (!p)
  {
    CloseHandle(sec);
    return OSMOS_MAP_FAILED;
  }
  map_add(p, sec);
  return p;
}

int munmap(void *addr, size_t len)
{
  (void)len;
  if (!addr || addr == OSMOS_MAP_FAILED)
    return 0;
  HANDLE sec = map_take(addr);
  BOOL ok;
  MEMORY_BASIC_INFORMATION mbi;
  if (sec == NULL &&
      VirtualQuery(addr, &mbi, sizeof mbi) && mbi.Type == MEM_PRIVATE)
    ok = VirtualFree(addr, 0, MEM_RELEASE);
  else
    ok = UnmapViewOfFile(addr);
  if (sec)
    CloseHandle(sec);
  return ok ? 0 : -1;
}

int madvise(void *addr, size_t len, int advice)
{
  (void)addr; (void)len; (void)advice; /* hints only on Windows */
  return 0;
}

/* ------------------------------------------------------------------ */
/* flock                                                               */
/* ------------------------------------------------------------------ */

int flock(int fd, int op)
{
  HANDLE h = (HANDLE)_get_osfhandle(fd);
  if (h == INVALID_HANDLE_VALUE)
    return -1;
  OVERLAPPED ov;
  memset(&ov, 0, sizeof ov);

  if (op & LOCK_UN)
    return UnlockFileEx(h, 0, 0xFFFFFFFF, 0xFFFFFFFF, &ov) ? 0 : -1;

  DWORD flags = 0;
  if (op & LOCK_EX)
    flags |= LOCKFILE_EXCLUSIVE_LOCK;
  if (op & LOCK_NB)
    flags |= LOCKFILE_FAIL_IMMEDIATELY;
  if (!LockFileEx(h, flags, 0, 0xFFFFFFFF, 0xFFFFFFFF, &ov))
  {
    errno = EWOULDBLOCK;
    return -1;
  }
  return 0;
}

/* ------------------------------------------------------------------ */
/* misc POSIX                                                          */
/* ------------------------------------------------------------------ */

char *mkdtemp(char *tmpl)
{
  size_t n = strlen(tmpl);
  if (n < 6 || strncmp(tmpl + n - 6, "XXXXXX", 6) != 0)
  {
    errno = EINVAL;
    return NULL;
  }
  for (int tries = 0; tries < 1000; tries++)
  {
    for (size_t i = n - 6; i < n; i++)
    {
      unsigned r;
      rand_s(&r);
      tmpl[i] = (char)("0123456789abcdefghijklmnopqrstuvwxyz"[r % 36]);
    }
    if (_mkdir(tmpl) == 0)
      return tmpl;
    if (errno != EEXIST)
      return NULL;
  }
  errno = EEXIST;
  return NULL;
}

int getrandom(void *buf, size_t len, unsigned flags)
{
  (void)flags;
  unsigned char *p = (unsigned char *)buf;
  for (size_t i = 0; i < len; i++)
  {
    unsigned r;
    if (rand_s(&r) != 0)
      return -1;
    p[i] = (unsigned char)(r & 0xFF);
  }
  return (int)len;
}

int fseeko(FILE *f, off_t off, int whence) { return _fseeki64(f, off, whence); }
off_t ftello(FILE *f) { return _ftelli64(f); }

long sysconf(int name)
{
  if (name == _SC_NPROCESSORS_ONLN)
    return (long)GetActiveProcessorCount((WORD)-1) /* ALL_PROCESSORS group */;
  if (name == _SC_PAGESIZE)
    {
      SYSTEM_INFO si;
      GetSystemInfo(&si);
      return (long)si.dwPageSize;
    }
  errno = EINVAL;
  return -1;
}

int nanosleep(const struct timespec *req, struct timespec *rem)
{
  (void)rem;
  if (!req)
  {
    errno = EFAULT;
    return -1;
  }
  if (req->tv_sec < 0 || req->tv_nsec < 0 || req->tv_nsec >= 1000000000L)
  {
    errno = EINVAL;
    return -1;
  }
  const long long ticks = (long long)req->tv_sec * 10000000ll + (req->tv_nsec + 99) / 100; /* 100 ns units */
  if (ticks == 0)
    return 0;
  HANDLE t = CreateWaitableTimerExW(NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
  LARGE_INTEGER due;
  due.QuadPart = -ticks; /* negative: relative */
  if (t && SetWaitableTimer(t, &due, 0, NULL, NULL, FALSE))
    WaitForSingleObject(t, INFINITE);
  else
    Sleep((DWORD)((ticks + 9999) / 10000)); /* before Windows 10 1803 */
  if (t)
    CloseHandle(t);
  return 0;
}

char *getcwd(char *buf, size_t cap)
{
  return _getcwd(buf, (int)cap);
}

const char *strsignal(int sig)
{
  static char buf[64];
  _snprintf(buf, sizeof buf, "signal %d", sig);
  return buf;
}

int sched_getaffinity(int pid, size_t cpusize, cpu_set_t *set)
{
  (void)pid; (void)cpusize;
  DWORD_PTR procMask = 0, sysMask = 0;
  if (!GetProcessAffinityMask(GetCurrentProcess(), &procMask, &sysMask))
    return -1;
  CPU_ZERO(set);
  for (int i = 0; i < 64; i++)
    if (procMask & ((DWORD_PTR)1 << i))
      CPU_SET(i, set);
  return 0;
}

/* ------------------------------------------------------------------ */
/* dirent (shadow src/port/dirent.h)                                   */
/* ------------------------------------------------------------------ */

static DIR *dir_begin(const char *pattern, int fd)
{
  DIR *d = (DIR *)calloc(1, sizeof *d);
  if (!d)
    return NULL;
  d->h = FindFirstFileA(pattern, &d->fd);
  if (d->h == INVALID_HANDLE_VALUE)
  {
    free(d);
    return NULL;
  }
  d->first = 1;
  d->fd_of = fd;
  return d;
}

DIR *opendir(const char *path)
{
  char pat[PATH_MAX];
  int n = _snprintf(pat, sizeof pat, "%s\\*", path);
  if (n < 0 || (size_t)n >= sizeof pat)
  {
    errno = ENAMETOOLONG;
    return NULL;
  }
  return dir_begin(pat, -1);
}

DIR *fdopendir(int fd)
{
  HANDLE h = (HANDLE)_get_osfhandle(fd);
  if (h == INVALID_HANDLE_VALUE)
    return NULL;
  char full[PATH_MAX];
  DWORD n = GetFinalPathNameByHandleA(h, full, sizeof full, 0);
  if (n == 0 || n >= sizeof full)
    return NULL;
  const char *base = full;
  if (strncmp(base, "\\\\?\\", 4) == 0)
    base += 4;
  char pat[PATH_MAX];
  int w = _snprintf(pat, sizeof pat, "%s\\*", base);
  if (w < 0 || (size_t)w >= sizeof pat)
    return NULL;
  return dir_begin(pat, fd); /* closedir owns fd (POSIX) */
}

struct dirent *readdir(DIR *d)
{
  if (!d)
    return NULL;
  if (d->first)
    d->first = 0; /* entry already held from FindFirstFileA */
  else if (!FindNextFileA(d->h, &d->fd))
    return NULL;
  memset(&d->ent, 0, sizeof d->ent);
  strncpy(d->ent.d_name, d->fd.cFileName, sizeof d->ent.d_name - 1);
  d->ent.d_type =
      (d->fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ? DT_DIR : DT_REG;
  return &d->ent;
}

int closedir(DIR *d)
{
  if (!d)
    return -1;
  int fd = d->fd_of;
  FindClose(d->h);
  free(d);
  if (fd >= 0)
    _close(fd);
  return 0;
}

/* ------------------------------------------------------------------ */
/* dlfcn (shadow src/port/dlfcn.h)                                     */
/* ------------------------------------------------------------------ */

void *dlopen(const char *name, int flags)
{
  (void)flags;
  HMODULE m = LoadLibraryA(name);
  if (!m)
  {
    DWORD e = GetLastError();
    char *msg = NULL;
    FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM,
                   NULL, e, 0, (LPSTR)&msg, 0, NULL);
    /* stashed for dlerror() */
    extern char osmos_dl_err[256];
    _snprintf(osmos_dl_err, sizeof osmos_dl_err, "%s", msg ? msg : "LoadLibrary failed");
    if (msg)
      LocalFree(msg);
  }
  return (void *)m;
}

void *dlsym(void *handle, const char *sym)
{
  return (void *)GetProcAddress((HMODULE)handle, sym);
}

int dlclose(void *handle)
{
  return FreeLibrary((HMODULE)handle) ? 0 : -1;
}

char osmos_dl_err[256] = "";
const char *dlerror(void)
{
  static char last[256];
  if (osmos_dl_err[0])
  {
    strncpy(last, osmos_dl_err, sizeof last - 1);
    last[sizeof last - 1] = 0;
    osmos_dl_err[0] = 0;
    return last;
  }
  return NULL;
}

/* ------------------------------------------------------------------ */
/* sockets (shadow src/port/sys/socket.h)                              */
/* ------------------------------------------------------------------ */

static INIT_ONCE wsa_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK wsa_init(PINIT_ONCE o, PVOID *c, PVOID *r)
{
  (void)o; (void)c; (void)r;
  WSADATA d;
  WSAStartup(MAKEWORD(2, 2), &d);
  return TRUE;
}

#undef socket /* call raw Winsock, not the osmos_socket macro */
SOCKET osmos_socket(int af, int type, int proto)
{
  InitOnceExecuteOnce(&wsa_once, wsa_init, NULL, NULL);
  int nonblock = (type & SOCK_NONBLOCK) != 0;
  type &= ~(SOCK_NONBLOCK | SOCK_CLOEXEC);
  SOCKET s = socket(af, type, proto);
  if (s != INVALID_SOCKET && nonblock)
  {
    u_long one = 1;
    ioctlsocket(s, FIONBIO, &one);
  }
  return s;
}

int accept4(int fd, struct sockaddr *addr, socklen_t *len, int flags)
{
  SOCKET s = accept((SOCKET)fd, addr, len);
  if (s == INVALID_SOCKET)
    return -1;
  if (flags & SOCK_NONBLOCK)
  {
    u_long one = 1;
    ioctlsocket(s, FIONBIO, &one);
  }
  if (!osmos_reg_sock((int)s))
  {
    closesocket(s);
    errno = EMFILE;
    return -1;
  }
  return (int)s;
}

/* ------------------------------------------------------------------ */
/* engine spawn (WIN-6.1)                                              */
/* ------------------------------------------------------------------ */

/* fork() does not exist here: the api launches osmos-serve with CreateProcess and hands the
   two socketpair ends over as env vars (a handle keeps its value across inheritance), which
   keeps serve's poll()/read() on plain socket fds. shortcut: the env vars stay set for the
   process lifetime (serve execs nothing); revisit if that ever changes. */
static void append_arg_quoted(char **dst, const char *s)
{
  *(*dst)++ = '"';
  for (const char *p = s; *p; p++)
  {
    if (*p == '"' || *p == '\\')
      *(*dst)++ = '\\';
    *(*dst)++ = *p;
  }
  *(*dst)++ = '"';
  *(*dst)++ = ' ';
  *(*dst) = '\0';
}

pid_t osmos_win_spawn(char *const argv[], int child_in, int child_out)
{
  InitOnceExecuteOnce(&wsa_once, wsa_init, NULL, NULL);
  size_t len = 1;
  for (char **a = argv; *a; a++)
    len += 2 * strlen(*a) + 4;
  char *cmd = malloc(len);
  if (cmd == NULL)
  {
    errno = ENOMEM;
    return -1;
  }
  cmd[0] = '\0';
  char *p = cmd; /* append_arg_quoted advances p; cmd keeps the head */
  for (char **a = argv; *a; a++)
    append_arg_quoted(&p, *a);
  cmd[strlen(cmd) - 1] = '\0'; /* drop the trailing space */

  char val[32];
  snprintf(val, sizeof val, "%d", child_in);
  SetEnvironmentVariableA("OSMOS_SPAWN_IN", val);
  snprintf(val, sizeof val, "%d", child_out);
  SetEnvironmentVariableA("OSMOS_SPAWN_OUT", val);

  SetHandleInformation((HANDLE)(INT_PTR)child_in, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
  SetHandleInformation((HANDLE)(INT_PTR)child_out, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);

  STARTUPINFOA si;
  PROCESS_INFORMATION pi;
  memset(&si, 0, sizeof si);
  si.cb = sizeof si;
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdInput = (HANDLE)(INT_PTR)child_in;
  si.hStdOutput = (HANDLE)(INT_PTR)child_out;
  si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
  const BOOL ok = CreateProcessA(NULL, cmd, NULL, NULL, TRUE, 0, NULL, NULL, &si, &pi);
  if (!ok)
  {
    fprintf(stderr, "osmos-win-spawn: err=%lu cmd=%s\n", GetLastError(), cmd);
    errno = EIO; /* the error text above carries GetLastError; _dosmaperr is msvcrt-internal (unlinked here) */
    free(cmd);
    return -1;
  }
  free(cmd);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess); /* waitpid()/kill() reopen by pid */
  return (pid_t)pi.dwProcessId;
}

int osmos_stdin_fd(void)
{
  static int cached = -2;
  if (cached == -2)
  {
    const char *v = getenv("OSMOS_SPAWN_IN");
    if (v != NULL && *v != '\0')
    {
      cached = (int)strtol(v, NULL, 10);
      osmos_reg_sock(cached); /* read()/close() take the recv()/closesocket() path */
      fprintf(stderr, "osmos-wiring: child stdin fd=%d\n", cached);
    }
    else
      cached = 0;
  }
  return cached;
}

int osmos_out_fd(void)
{
  static int cached = -2;
  if (cached == -2)
  {
    const char *v = getenv("OSMOS_SPAWN_OUT");
    if (v != NULL && *v != '\0')
    {
      cached = (int)strtol(v, NULL, 10);
      osmos_reg_sock(cached); /* write()/close() take the send()/closesocket() path */
    }
    else
      cached = 1;
  }
  return cached;
}

void osmos_win_child_stdio(void)
{
  osmos_stdin_fd();
  const char *v = getenv("OSMOS_SPAWN_OUT");
  if (v == NULL || *v == '\0')
    return;
  fprintf(stderr, "osmos-wiring: child stdout sock fd=%d\n", osmos_out_fd());
  /* the CRT stdout is dead here: buffered WriteFile on a Winsock handle reports success but
     sends nothing (ferror ends set, EINVAL) — proto.c writes the fd through the registry's
     send() path instead, so nothing may printf protocol bytes to stdout. */
}

ssize_t sendmsg(int fd, const struct msghdr *msg, int flags)
{
  (void)flags;
  WSABUF bufs[16];
  const size_t n = msg->msg_iovlen < 16 ? msg->msg_iovlen : 16;
  for (size_t i = 0; i < n; i++)
  {
    bufs[i].buf = (CHAR *)msg->msg_iov[i].iov_base;
    bufs[i].len = (ULONG)msg->msg_iov[i].iov_len;
  }
  ULONG sent = 0;
  if (WSASend((SOCKET)fd, bufs, (ULONG)n, &sent, 0, NULL, NULL) != 0)
  {
    errno = (WSAGetLastError() == WSAEWOULDBLOCK) ? EWOULDBLOCK : EIO;
    return -1;
  }
  return (ssize_t)sent; /* 16 バッファ超はショートカウントで呼び出し元（send_iov）に回す */
}

/* pipe2 as a loopback socketpair: libevt's poll shim is WSAPoll, which only sees sockets;
   anonymous CreatePipe handles would poll as POLLNVAL (WIN-4.2). fds[0] reads, fds[1] writes. */
int pipe2(int fds[2], int flags)
{
  /* raw socket() above skips osmos_socket's WSAStartup (win6.log: pipe2 fail with errno 0) */
  InitOnceExecuteOnce(&wsa_once, wsa_init, NULL, NULL);
  SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (ls == INVALID_SOCKET)
    return -1;
  struct sockaddr_in a;
  memset(&a, 0, sizeof a);
  a.sin_family = AF_INET;
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  socklen_t alen = (socklen_t)sizeof a;
  SOCKET c = INVALID_SOCKET, r = INVALID_SOCKET;
  if (bind(ls, (struct sockaddr *)&a, sizeof a) != 0 || listen(ls, 1) != 0 ||
      getsockname(ls, (struct sockaddr *)&a, &alen) != 0 ||
      (c = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)) == INVALID_SOCKET ||
      connect(c, (struct sockaddr *)&a, sizeof a) != 0 ||
      (r = accept(ls, NULL, NULL)) == INVALID_SOCKET)
  {
    int wsa = WSAGetLastError();
    if (r != INVALID_SOCKET) closesocket(r);
    if (c != INVALID_SOCKET) closesocket(c);
    closesocket(ls);
    WSASetLastError(wsa);
    errno = EIO;
    return -1;
  }
  closesocket(ls);
  BOOL nodelay = TRUE; /* 小書き込みが Nagle + delayed ACK で数十 ms 並ぶ事因を消す（WP5/L-1） */
  setsockopt(c, IPPROTO_TCP, TCP_NODELAY, (const char *)&nodelay, sizeof nodelay);
  setsockopt(r, IPPROTO_TCP, TCP_NODELAY, (const char *)&nodelay, sizeof nodelay);
  if (flags & O_NONBLOCK)
  {
    u_long one = 1;
    ioctlsocket(c, FIONBIO, &one);
    ioctlsocket(r, FIONBIO, &one);
  }
  fds[0] = (int)r;
  fds[1] = (int)c;
  if (!osmos_reg_sock(fds[0]) || !osmos_reg_sock(fds[1])) /* shortcut: あふれ時は閉じて EMFILE（登録残り 1 枠は枯渇中のみ、実害なし） */
  {
    closesocket(c);
    closesocket(r);
    errno = EMFILE;
    return -1;
  }
  return 0;
}

int socketpair(int domain, int type, int protocol, int fds[2])
{
  (void)domain;
  (void)protocol;
  return pipe2(fds, (type & SOCK_NONBLOCK) ? O_NONBLOCK : 0); /* loopback TCP pair: both ends full duplex */
}

#undef recv /* the sys/socket.h macro would recurse into osmos_recv below */
ssize_t osmos_recv(int fd, void *buf, size_t len, int flags)
{
  int f = flags & ~MSG_DONTWAIT; /* nonblocking is set via ioctlsocket at socket creation */
  if (flags & MSG_PEEK)
    f |= MSG_PEEK;
  ssize_t r = recv((SOCKET)fd, (char *)buf, (int)len, f);
  if (r < 0)
  {
    const int w = WSAGetLastError();
    errno = (w == WSAEWOULDBLOCK) ? EWOULDBLOCK : EIO;
  }
  return r;
}

#undef send /* same for osmos_send below */
ssize_t osmos_send(int fd, const void *buf, size_t len, int flags)
{
  (void)flags; /* MSG_NOSIGNAL has no Winsock meaning */
  const int r = send((SOCKET)fd, (const char *)buf, (int)len, 0);
  if (r < 0)
  {
    const int w = WSAGetLastError();
    errno = (w == WSAEWOULDBLOCK) ? EWOULDBLOCK : EIO;
  }
  return r;
}

/* shortcut: F_*FD are no-ops (handle inheritance is decided at create time here);
   F_SETFL drives real FIONBIO only for registry sockets (WIN-6.1), files ignore it. */
int fcntl(int fd, int cmd, ...)
{
  va_list ap;
  va_start(ap, cmd);
  long arg = va_arg(ap, long);
  va_end(ap);
  switch (cmd)
  {
  case F_DUPFD:
  case F_DUPFD_CLOEXEC:
    return dup(fd);
  case F_SETFD:
  case F_GETFD:
    return 0;
  case F_SETFL:
    if (osmos_is_sock(fd))
    {
      u_long nb = (arg & O_NONBLOCK) ? 1 : 0;
      return ioctlsocket((SOCKET)(INT_PTR)fd, FIONBIO, &nb) == 0 ? 0 : -1;
    }
    return 0;
  case F_GETFL:
    return 0;
  default:
    errno = EINVAL;
    return -1;
  }
}

#ifdef _MSC_VER /* ---- UCRT-absent POSIX surface (WIN-4.2); mingw keeps its own CRT versions ---- */

void *memmem(const void *hay, size_t hn, const void *needle, size_t nn)
{
  if (nn == 0)
    return (void *)hay;
  for (const unsigned char *p = (const unsigned char *)hay; hn >= nn; p++, hn--)
    if (p[0] == ((const unsigned char *)needle)[0] && memcmp(p, needle, nn) == 0)
      return (void *)p;
  return NULL;
}

int unsetenv(const char *name)
{
  return _putenv_s(name, "") == 0 ? 0 : -1;
}

int setenv(const char *name, const char *value, int overwrite)
{
  if (!overwrite && getenv(name))
    return 0;
  return _putenv_s(name, value) == 0 ? 0 : -1;
}

int symlink(const char *oldpath, const char *newpath)
{
  /* UCRT has no _symlink import; Win32 direct. Requires privilege/developer mode at run time (WIN-5.2). */
  return CreateSymbolicLinkA(newpath, oldpath, 0) ? 0 : -1;
}

int mkostemp(char *tmpl, int flags)
{
  (void)flags; /* O_CLOEXEC: _open handles are non-inheritable by default here */
  if (_mktemp_s(tmpl, strlen(tmpl) + 1) != 0)
    return -1;
  return _open(tmpl, _O_CREAT | _O_RDWR | _O_BINARY | _O_EXCL);
}

int mkstemp(char *tmpl)
{
  return mkostemp(tmpl, 0);
}

char *strtok_r(char *str, const char *delim, char **saveptr)
{
  if (str == NULL)
    str = *saveptr;
  str += strspn(str, delim);
  if (*str == '\0')
  {
    *saveptr = str;
    return NULL;
  }
  char *end = strpbrk(str, delim);
  if (end != NULL)
  {
    *end = '\0';
    *saveptr = end + 1;
  }
  else
    *saveptr = str + strlen(str);
  return str;
}

ssize_t readlink(const char *path, char *buf, size_t bufsiz)
{
  if (strcmp(path, "/proc/self/exe") != 0)
  {
    errno = EINVAL; /* only the self-exe link is used (tools/api/main.c) */
    return -1;
  }
  char full[MAX_PATH];
  DWORD n = GetModuleFileNameA(NULL, full, (DWORD)sizeof full);
  if (n == 0 || n >= sizeof full)
    return -1;
  size_t len = strlen(full);
  if (len > bufsiz)
    len = bufsiz;
  memcpy(buf, full, len);
  return (ssize_t)len;
}

/* fork/exec engine spawn lands in WIN-5; engine_start() reports the failure and serve degrades. */
pid_t fork(void)
{
  errno = ENOSYS;
  return -1;
}

int kill(pid_t pid, int sig)
{
  HANDLE h = OpenProcess(PROCESS_TERMINATE, FALSE, (DWORD)pid);
  if (h == NULL)
  {
    errno = ESRCH;
    return -1;
  }
  TerminateProcess(h, (UINT)sig);
  CloseHandle(h);
  return 0;
}

struct osmos_qsort_r_pair
{
  int (*cmp)(const void *, const void *, void *);
  void *arg;
};

static int __cdecl osmos_qsort_r_thunk(void *c, const void *a, const void *b)
{
  struct osmos_qsort_r_pair *p = (struct osmos_qsort_r_pair *)c;
  return p->cmp(a, b, p->arg);
}

void qsort_r(void *base, size_t n, size_t sz,
             int (*cmp)(const void *, const void *, void *), void *arg)
{
  struct osmos_qsort_r_pair p;
  p.cmp = cmp;
  p.arg = arg;
  qsort_s(base, n, sz, osmos_qsort_r_thunk, &p);
}

/* shortcut: libevt scheduler/engine.c is dropped from the api exe link (its run/stop/destroy clash
   LNK2005 with tools/api's own engine), but src/mem/reads.c still needs create/add/pump. These stubs
   cover --help/--version; serve's real engine path is WIN-5 relink. Test builds link the real
   scheduler/engine.c instead (see tools/win/build.py). The engine_create/add/pump stubs that
   lived here (WIN-4.2) are gone: engine.o is in libosmos.a now and lld rejects the pair. */
#ifdef _WIN32
#include <stdbool.h>
/* COFF weak default (lld /alternatename via .drectve): reads.c needs
   create/add/pump even in links that omit engine.o (api exe); links that
   do pull engine.o resolve to the real symbols and never hit these. */
void *port_engine_create(void (*idle_fn)(void *), void *idle_arg, int idle_ms)
{
  (void)idle_fn; (void)idle_arg; (void)idle_ms;
  return NULL;
}

void *port_engine_add(void *engine, void *ctx, int priority)
{
  (void)engine; (void)ctx; (void)priority;
  return NULL;
}

bool port_engine_pump(void *engine, int ms)
{
  (void)engine; (void)ms;
  return false;
}
#pragma comment(linker, "/alternatename:engine_create=port_engine_create")
#pragma comment(linker, "/alternatename:engine_add=port_engine_add")
#pragma comment(linker, "/alternatename:engine_pump=port_engine_pump")
#endif /* _WIN32 */

int __builtin_cpu_init(void) { return 0; }
/* WIN-13.3/S-3: cl lacks the gcc runtime probe; read CPUID here (callers cache via pthread_once). */
int __builtin_cpu_supports(const char *feat)
{
  int r1[4], r7[4];
  __cpuid(r1, 0);
  if (r1[0] < 7)
    return 0;
  __cpuid(r1, 1);
  __cpuidex(r7, 7, 0);
  if (strcmp(feat, "bmi2") == 0)
    return (r7[1] >> 8) & 1;
  if (!((r1[2] >> 27) & 1) || (_xgetbv(0) & 0xE6) != 0xE6)
    return 0; /* OSXSAVE off or OS does not preserve ZMM state */
  static const struct { const char *name; int reg, bit; } t[] = {
      {"avx512f", 1, 16}, {"avx512dq", 1, 17}, {"avx512bw", 1, 30}, {"avx512vl", 1, 31}, {"avx512vbmi", 2, 1}, {"avx512vnni", 2, 11}};
  for (size_t i = 0; i < sizeof t / sizeof t[0]; i++)
    if (strcmp(feat, t[i].name) == 0)
      return (r7[t[i].reg] >> t[i].bit) & 1;
  return 0;
}

#endif /* _MSC_VER */

pid_t waitpid(pid_t pid, int *status, int options)
{
  HANDLE h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD)pid);
  if (h == NULL)
  {
    errno = ECHILD;
    return -1;
  }
  if (options & WNOHANG)
  {
    if (WaitForSingleObject(h, 0) == WAIT_TIMEOUT)
    {
      CloseHandle(h);
      return 0;
    }
  }
  else
    WaitForSingleObject(h, INFINITE);
  DWORD code = 0;
  if (!GetExitCodeProcess(h, &code))
    code = 0xFF;
  CloseHandle(h);
  if (status != NULL)
    *status = (int)(code << 8); /* exit code only; Windows has no WIFSIGNALED-style deaths here */
  return pid;
}

char *realpath(const char *path, char *resolved)
{
  if (resolved == NULL || GetFullPathNameA(path, PATH_MAX, resolved, NULL) == 0)
    return NULL;
  return resolved; /* shortcut: canonical path only, symlinks unresolved; upgrade if R5-A needs it */
}

int mkostemps(char *tmpl, int suffixlen, int flags)
{
  const size_t len = strlen(tmpl);
  if (len < (size_t)suffixlen + 7 || strstr(tmpl, "XXXXXX") == NULL)
    return -1;
  if (_mktemp_s(tmpl, len + 1) != 0)
    return -1; /* _mktemp_s replaces the trailing XXXXXX, matching mkostemps' contract */
  return _open(tmpl, _O_RDWR | _O_CREAT | _O_EXCL | ((flags & O_CLOEXEC) ? _O_NOINHERIT : 0), _S_IREAD | _S_IWRITE);
}

#endif /* _WIN32 */

