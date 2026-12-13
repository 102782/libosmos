/* osmos-serve child process lifecycle, request dispatch (IMG/GEN/STOP), and bounded non-blocking shutdown (api.h) */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "engine_impl.h"
#include "osmos/err.h"

#define ENGINE_QUIT_WRITE_MS 1000 /* bounded write timeout for QUIT\n so a wedged child never deadlocks shutdown */

static MetricFinish finish_bucket(const char *finish)
{
  if (!strcmp(finish, "stop"))
    return METRIC_STOP;
  if (!strcmp(finish, "length"))
    return METRIC_LENGTH;
  if (!strcmp(finish, "cancel"))
    return METRIC_CANCEL;
  return METRIC_ERROR;
}

static MetricVia via_bucket(const char *via)
{
  if (!strcmp(via, "held"))
    return METRIC_VIA_HELD;
  if (!strcmp(via, "rollback"))
    return METRIC_VIA_ROLLBACK;
  if (!strcmp(via, "prompt-point"))
    return METRIC_VIA_PROMPT_POINT;
  if (!strcmp(via, "user-point"))
    return METRIC_VIA_USER_POINT;
  if (!strcmp(via, "slot"))
    return METRIC_VIA_SLOT;
  return METRIC_VIA_NONE;
}

/* lock order: e->mu -> r->mu; accumulates lifetime metrics once when r->done transitions false -> true */
void engine_end_locked(Engine *e, Run *r, const char *finish, const char *why)
{
  pthread_mutex_lock(&r->mu);
  if (!r->done)
  {
    snprintf(r->finish, sizeof r->finish, "%s", finish);
    if (why)
      snprintf(r->err, sizeof r->err, "%s", why);
    r->done = true;
    /* only count runs whose GEN was actually dispatched (not pre-GEN cancelled vision staging runs) */
    if (r->gen_sent)
    {
      e->metrics.prompt_tokens_computed += r->prompt_done;
      e->metrics.prompt_tokens_cached += r->reused;
      e->metrics.generation_tokens += (uint64_t)r->n;
      if (r->prompt_ms > 0.0 && isfinite(r->prompt_ms))
        e->metrics.prompt_seconds += r->prompt_ms / 1e3;
      if (r->decode_ms > 0.0 && isfinite(r->decode_ms))
        e->metrics.decode_seconds += r->decode_ms / 1e3;
      e->metrics.requests[finish_bucket(finish)]++;
      if (r->pp_seq > 0)
        e->metrics.prompt_reuse[via_bucket(r->via)]++;
    }
    if (e->metrics.running > 0)
      e->metrics.running--;
    pthread_cond_broadcast(&r->cv);
  }
  pthread_mutex_unlock(&r->mu);
}

static void end(Engine *e, Run *r, const char *finish, const char *why)
{
  pthread_mutex_lock(&e->mu);
  engine_end_locked(e, r, finish, why);
  pthread_mutex_unlock(&e->mu);
}

Run *engine_find_locked(Engine *e, long long rid)
{
  for (Run *r = e->runs; r; r = r->next)
    if (r->rid == rid)
      return r;
  return NULL;
}

static int64_t now_ms(void)
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (int64_t)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

/* write bytes to child stdin (under wmu); timeout_ms < 0 blocks until done, >= 0 bounds total wait */
static bool send_msg(Engine *e, const char *msg, size_t w, int timeout_ms)
{
  bool ok = true;
  pthread_mutex_lock(&e->wmu);
  ok = e->in_fd >= 0;
  const int64_t deadline = timeout_ms >= 0 ? now_ms() + timeout_ms : 0;
  for (size_t at = 0; ok && at < w;)
  {
    if (timeout_ms >= 0)
    {
      const int64_t rem = deadline - now_ms();
      if (rem <= 0)
      {
        ok = false;
        break;
      }
      struct pollfd p = {e->in_fd, POLLOUT, 0};
      const int pr = poll(&p, 1, (int)rem);
      if (pr <= 0)
      {
        if (pr < 0 && errno == EINTR)
          continue;
        ok = false;
        break;
      }
    }
    ssize_t k;
    do
      k = write(e->in_fd, msg + at, w - at);
    while (k < 0 && errno == EINTR);
    if (k < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
    {
      if (timeout_ms >= 0)
        continue;
      struct pollfd p = {e->in_fd, POLLOUT, 0};
      (void)poll(&p, 1, 100);
      continue;
    }
    ok = k > 0;
    if (k > 0)
      at += (size_t)k;
  }
  pthread_mutex_unlock(&e->wmu);
  return ok;
}

bool engine_start(Engine *e, char *const argv[], bool spec, int wake_fd, char err[OSMOS_ERR])
{
  memset(e, 0, sizeof *e);
  e->in_fd = e->out_fd = -1, e->wake_fd = wake_fd;
  int in[2] = {-1, -1}, out[2] = {-1, -1};
  if (pipe2(in, O_CLOEXEC) || pipe2(out, O_CLOEXEC))
  {
    const int se = errno;
    if (in[0] >= 0)
      close(in[0]), close(in[1]);
    if (out[0] >= 0)
      close(out[0]), close(out[1]);
    return osmos_fail(err, "pipes: %s", strerror(se));
  }
#ifdef F_SETPIPE_SZ
  (void)fcntl(in[1], F_SETPIPE_SZ, 1024 * 1024);
  (void)fcntl(out[1], F_SETPIPE_SZ, 256 * 1024);
#endif
  pthread_mutex_init(&e->mu, NULL);
  pthread_mutex_init(&e->wmu, NULL);
  pthread_cond_init(&e->ready_cv, NULL);
  e->spec = spec, e->next_rid = 1;
  const pid_t ppid = getpid();
  e->pid = fork();
  if (e->pid < 0)
  {
    const int se = errno;
    close(in[0]), close(in[1]), close(out[0]), close(out[1]);
    pthread_mutex_destroy(&e->mu), pthread_mutex_destroy(&e->wmu), pthread_cond_destroy(&e->ready_cv);
    return osmos_fail(err, "fork: %s", strerror(se));
  }
  if (e->pid == 0)
  {
    prctl(PR_SET_PDEATHSIG, SIGTERM);
    if (getppid() != ppid) /* parent died before prctl ran */
      _exit(127);
    if (out[1] == STDIN_FILENO)
    {
      const int moved = fcntl(out[1], F_DUPFD_CLOEXEC, 3);
      if (moved < 0)
        _exit(127);
      out[1] = moved;
    }
    if (in[0] == STDIN_FILENO ? fcntl(STDIN_FILENO, F_SETFD, 0) < 0 : dup2(in[0], STDIN_FILENO) < 0)
      _exit(127);
    if (out[1] == STDOUT_FILENO ? fcntl(STDOUT_FILENO, F_SETFD, 0) < 0 : dup2(out[1], STDOUT_FILENO) < 0)
      _exit(127);
    execv(argv[0], argv);
    fprintf(stderr, "osmos-api: %s: %s\n", argv[0], strerror(errno));
    _exit(127);
  }
  close(in[0]), close(out[1]);
  /* non-blocking write-end so bounded poll() writes in engine_quit never deadlock on a full pipe */
  const int fl = fcntl(in[1], F_GETFL, 0);
  if (fl >= 0)
    (void)fcntl(in[1], F_SETFL, fl | O_NONBLOCK);
  e->in_fd = in[1], e->out_fd = out[0], e->reader_started = false;
  signal(SIGPIPE, SIG_IGN);
  if (pthread_create(&e->reader, NULL, engine_reader_main, e))
  {
    close(e->in_fd), close(e->out_fd), e->in_fd = e->out_fd = -1;
    kill(e->pid, SIGTERM);
    while (waitpid(e->pid, NULL, 0) < 0 && errno == EINTR)
      ;
    e->pid = 0;
    pthread_mutex_destroy(&e->mu), pthread_mutex_destroy(&e->wmu), pthread_cond_destroy(&e->ready_cv);
    return osmos_fail(err, "the engine's reader did not start");
  }
  e->reader_started = true;
  return true;
}

bool engine_ready(Engine *e, unsigned *max_ctx)
{
  pthread_mutex_lock(&e->mu);
  const bool ok = e->ready && !e->dead;
  if (ok && max_ctx)
    *max_ctx = e->max_ctx;
  pthread_mutex_unlock(&e->mu);
  return ok;
}

uint64_t engine_kv_tokens(Engine *e)
{
  pthread_mutex_lock(&e->mu);
  const uint64_t kvt = e->kv_tokens;
  pthread_mutex_unlock(&e->mu);
  return kvt;
}

void engine_metrics(Engine *e, EngineMetrics *out)
{
  pthread_mutex_lock(&e->mu);
  *out = e->metrics;
  pthread_mutex_unlock(&e->mu);
}

void engine_note_stuck(Engine *e)
{
  pthread_mutex_lock(&e->mu);
  e->metrics.loop_stuck++;
  pthread_mutex_unlock(&e->mu);
}

static bool appendf(char *buf, size_t cap, size_t *w, const char *fmt, ...)
{
  if (*w >= cap)
    return false;
  va_list ap;
  va_start(ap, fmt);
  const int n = vsnprintf(buf + *w, cap - *w, fmt, ap);
  va_end(ap);
  if (n < 0 || (size_t)n >= cap - *w)
    return false;
  *w += (size_t)n;
  return true;
}

static bool append_i32(char *buf, size_t cap, size_t *w, bool comma, int32_t v)
{
  char tmp[16];
  int n = 0;
  unsigned int u = v < 0 ? 0u - (unsigned int)v : (unsigned int)v;
  do
    tmp[n++] = (char)('0' + u % 10), u /= 10;
  while (u);
  const size_t need = (size_t)n + (comma ? 1 : 0) + (v < 0 ? 1 : 0);
  if (*w + need >= cap)
    return false;
  char *p = buf + *w;
  if (comma)
    *p++ = ',';
  if (v < 0)
    *p++ = '-';
  while (n)
    *p++ = tmp[--n];
  *w += need;
  return true;
}

Run *engine_open(Engine *e, char err[OSMOS_ERR])
{
  Run *r = calloc(1, sizeof *r);
  if (!r)
    return osmos_fail(err, "out of memory"), NULL;
  pthread_mutex_init(&r->mu, NULL);
  pthread_condattr_t cattr;
  pthread_condattr_init(&cattr);
  pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
  pthread_cond_init(&r->cv, &cattr);
  pthread_condattr_destroy(&cattr);
  pthread_mutex_lock(&e->mu);
  if (!e->ready || e->dead)
  {
    const bool dead = e->dead;
    pthread_mutex_unlock(&e->mu);
    pthread_mutex_destroy(&r->mu), pthread_cond_destroy(&r->cv);
    return free(r), osmos_fail(err, "%s", dead ? "the engine exited" : "the engine is not ready (loading)"), NULL;
  }
  r->rid = e->next_rid++;
  r->next = e->runs, e->runs = r;
  e->metrics.running++;
  pthread_mutex_unlock(&e->mu);
  return r;
}

bool engine_image(Engine *e, Run *r, uint64_t hash, const char *path, unsigned grid[3], bool *server_err,
                  char err[OSMOS_ERR])
{
  if (server_err)
    *server_err = false;
  char msg[PATH_MAX + 96];
  const int w = snprintf(msg, sizeof msg, "IMG rid=%lld %016llx %s\n", r->rid, (unsigned long long)hash, path);
  pthread_mutex_lock(&r->mu);
  const unsigned before = r->imgs;
  pthread_mutex_unlock(&r->mu);
  if (w <= 0 || (size_t)w >= sizeof msg || strpbrk(path, "\r\n") || !send_msg(e, msg, (size_t)w, -1))
  {
    if (server_err)
      *server_err = true;
    end(e, r, "error", "the engine's input closed (an image)");
    return osmos_fail(err, "the engine's input closed");
  }
  pthread_mutex_lock(&r->mu);
  while (r->imgs == before && !r->done)
    pthread_cond_wait(&r->cv, &r->mu);
  const bool ok = r->imgs > before;
  if (ok)
    memcpy(grid, r->img_grid, sizeof r->img_grid);
  else
  {
    osmos_fail(err, "%s", r->err[0] ? r->err : "the engine refused the image");
    if (server_err && (!strcmp(err, "the engine exited") || !strcmp(err, "out of memory")))
      *server_err = true;
  }
  pthread_mutex_unlock(&r->mu);
  return ok;
}

void engine_gen(Engine *e, Run *r, const int32_t *ids, size_t n, unsigned max_new, unsigned mark, const Sampling *s,
                const GenImg *img, size_t k)
{
  pthread_mutex_lock(&r->mu);
  r->gen_sent = true;
  pthread_mutex_unlock(&r->mu);
  const size_t cap = 256 + 12 * n + 32 * k;
  char *msg = malloc(cap);
  if (!msg)
    return end(e, r, "error", "out of memory");
  size_t w = 0;
  bool fmt_ok = appendf(msg, cap, &w, "GEN %u rid=%lld spec=%d ", max_new, r->rid, e->spec ? 1 : 0);
  if (fmt_ok && mark)
    fmt_ok = appendf(msg, cap, &w, "mark=%u ", mark);
  if (fmt_ok && s && s->temperature > 0)
  {
    fmt_ok = appendf(msg, cap, &w, "temp=%.9g top_p=%.9g seed=%llu ", s->temperature, s->top_p, s->seed);
    if (fmt_ok && s->top_k)
      fmt_ok = appendf(msg, cap, &w, "top_k=%u ", s->top_k);
  }
  for (size_t i = 0; fmt_ok && i < k; i++)
    fmt_ok = appendf(msg, cap, &w, "%s%u:%016llx%s", i ? "" : "img=", img[i].at, (unsigned long long)img[i].hash,
                     i + 1 < k ? "," : " ");
  for (size_t i = 0; fmt_ok && i < n; i++)
    fmt_ok = append_i32(msg, cap, &w, i != 0, ids[i]);
  fmt_ok = fmt_ok && w + 1 < cap;
  if (fmt_ok)
    msg[w++] = '\n';
  const bool ok = fmt_ok && send_msg(e, msg, w, -1);
  free(msg);
  if (!ok)
    end(e, r, "error", fmt_ok ? "the engine's input closed" : "GEN message buffer overflow");
}

Run *engine_run(Engine *e, const int32_t *ids, size_t n, unsigned max_new, unsigned mark, const Sampling *s,
                char err[OSMOS_ERR])
{
  Run *r = engine_open(e, err);
  if (r)
    engine_gen(e, r, ids, n, max_new, mark, s, NULL, 0);
  return r;
}

void engine_stop(Engine *e, Run *r)
{
  char msg[64];
  const int n = snprintf(msg, sizeof msg, "STOP %lld\n", r->rid);
  pthread_mutex_lock(&e->mu);
  const bool dead = e->dead;
  pthread_mutex_unlock(&e->mu);
  if (!dead && n > 0 && !send_msg(e, msg, (size_t)n, ENGINE_QUIT_WRITE_MS))
    fprintf(stderr, "osmos-api: STOP %lld not sent\n", r->rid);
}

void engine_release(Engine *e, Run *r)
{
  pthread_mutex_lock(&e->mu);
  engine_end_locked(e, r, "cancel", NULL);
  for (Run **p = &e->runs; *p; p = &(*p)->next)
    if (*p == r)
    {
      *p = r->next;
      break;
    }
  pthread_mutex_unlock(&e->mu);
  free(r->tok);
  pthread_mutex_destroy(&r->mu), pthread_cond_destroy(&r->cv);
  free(r);
}

static void log_child_status(int st)
{
  if (WIFEXITED(st))
  {
    const int code = WEXITSTATUS(st);
    if (code != 0)
      fprintf(stderr, "osmos-api: engine exited with status %d\n", code);
  }
  else if (WIFSIGNALED(st))
  {
    const int sig = WTERMSIG(st);
    fprintf(stderr, "osmos-api: engine killed by signal %d (%s)%s\n", sig, strsignal(sig),
            sig == SIGKILL ? " — check dmesg/OOM" : "");
  }
}

/* graceful shutdown: bounded non-blocking QUIT\n (never deadlocks if child wedged), close stdin, SIGTERM if loading,
   then waitpid up to wait_s before SIGKILL - sooner once *stops reaches 2 (a second SIGTERM / SIGINT while waiting:
   the operator's forced stop); returns true if child exited without SIGKILL */
bool engine_quit(Engine *e, int wait_s, const volatile sig_atomic_t *stops)
{
  pthread_mutex_lock(&e->mu);
  const bool ready = e->ready, dead = e->dead;
  pthread_mutex_unlock(&e->mu);
  if (ready && !dead)
    (void)send_msg(e, "QUIT\n", 5, ENGINE_QUIT_WRITE_MS);
  pthread_mutex_lock(&e->wmu);
  if (e->in_fd >= 0)
    close(e->in_fd), e->in_fd = -1;
  pthread_mutex_unlock(&e->wmu);
  if (!ready && !dead && e->pid > 0)
    kill(e->pid, SIGTERM);
  bool clean = true;
  if (e->pid > 0)
  {
    const int limit = wait_s <= 0 ? 1 : (dead ? 30 : ready ? wait_s * 10 : 30);
    bool reaped = false;
    int st = 0;
    for (int i = 0; i < limit && !(i && stops && *stops >= 2); i++)
    {
      const pid_t w = waitpid(e->pid, &st, WNOHANG);
      if (w == e->pid)
      {
        reaped = true;
        log_child_status(st);
        break;
      }
      if (w < 0 && errno == ECHILD)
      {
        reaped = true;
        break;
      }
      usleep(100 * 1000);
    }
    if (!reaped)
    {
      kill(e->pid, SIGKILL);
      while (waitpid(e->pid, &st, 0) < 0 && errno == EINTR)
        ;
      clean = false;
    }
    e->pid = 0;
  }
  if (e->reader_started)
  {
    pthread_join(e->reader, NULL);
    e->reader_started = false;
  }
  return clean;
}

void engine_destroy(Engine *e)
{
  if (!e)
    return;
  if (e->in_fd >= 0)
    close(e->in_fd), e->in_fd = -1;
  if (e->out_fd >= 0)
    close(e->out_fd), e->out_fd = -1;
  pthread_mutex_destroy(&e->mu);
  pthread_mutex_destroy(&e->wmu);
  pthread_cond_destroy(&e->ready_cv);
}
