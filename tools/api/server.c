/* HTTP listener, accept loop, active connection tracking, Host/Origin/Bearer-auth checks, and routing (server.h) */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "osmos/err.h"
#include "server.h"

/* minimal async-signal-safe bridge for SIGTERM/SIGINT -> self-pipe wakeup */
static volatile sig_atomic_t g_stop_count;
static int g_wake_fd = -1;

static void on_stop(int sig)
{
  (void)sig;
  g_stop_count++;
  const int fd = g_wake_fd;
  if (fd >= 0)
  {
    const char b = 's';
    const ssize_t wr = write(fd, &b, 1);
    (void)wr;
  }
}

/* strict origin validator: http(s)://host[:port] with no path, query, fragment, trailing '/', control chars, or '*' */
bool server_valid_origin(const char *s)
{
  if (!s || !s[0] || strlen(s) >= 256)
    return false;
  const char *p = NULL;
  if (!strncmp(s, "http://", 7))
    p = s + 7;
  else if (!strncmp(s, "https://", 8))
    p = s + 8;
  else
    return false;
  if (!*p)
    return false;
  if (*p == '[')
  {
    p++;
    const char *start = p;
    while (*p && *p != ']')
    {
      const unsigned char c = (unsigned char)*p;
      if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F') || c == ':'))
        return false;
      p++;
    }
    if (p == start || *p != ']')
      return false;
    p++;
  }
  else
  {
    const char *start = p;
    while (*p && *p != ':')
    {
      const unsigned char c = (unsigned char)*p;
      if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '.'))
        return false;
      p++;
    }
    if (p == start)
      return false;
  }
  if (*p == ':')
  {
    p++;
    if (*p < '0' || *p > '9')
      return false;
    unsigned long port = 0;
    while (*p >= '0' && *p <= '9')
    {
      port = port * 10 + (unsigned long)(*p - '0');
      if (port > 65535)
        return false;
      p++;
    }
    if (port < 1)
      return false;
  }
  return *p == '\0';
}

/* bind IPv4 / IPv6 / localhost non-blocking listening socket; supports port == 0 (OS ephemeral port) */
int server_listen(const char *host, int port, int backlog, int *port_out, bool *loopback_out, char host_out[64],
                  char err[OSMOS_ERR])
{
  const char *addr_s = !strcmp(host, "localhost") ? "127.0.0.1" : host;
  char stripped[64];
  const size_t alen = strlen(addr_s);
  if (alen >= 2 && addr_s[0] == '[' && addr_s[alen - 1] == ']' && alen - 2 < sizeof stripped)
  {
    memcpy(stripped, addr_s + 1, alen - 2);
    stripped[alen - 2] = 0;
    addr_s = stripped;
  }
  struct sockaddr_storage ss;
  memset(&ss, 0, sizeof ss);
  socklen_t slen = 0;
  int family = AF_INET;
  bool is_loop = false;
  struct sockaddr_in *a4 = (struct sockaddr_in *)&ss;
  struct sockaddr_in6 *a6 = (struct sockaddr_in6 *)&ss;
  if (inet_pton(AF_INET, addr_s, &a4->sin_addr) == 1)
  {
    a4->sin_family = AF_INET, a4->sin_port = htons((uint16_t)port);
    slen = sizeof *a4, family = AF_INET;
    is_loop = (ntohl(a4->sin_addr.s_addr) >> 24) == 127u;
    snprintf(host_out, 64, "%s", addr_s);
  }
  else if (inet_pton(AF_INET6, addr_s, &a6->sin6_addr) == 1)
  {
    a6->sin6_family = AF_INET6, a6->sin6_port = htons((uint16_t)port);
    slen = sizeof *a6, family = AF_INET6;
    is_loop = IN6_IS_ADDR_LOOPBACK(&a6->sin6_addr) != 0;
    snprintf(host_out, 64, "[%.60s]", addr_s);
  }
  else
  {
    osmos_fail(err, "--host %.64s: not localhost, an IPv4 address, or an IPv6 address", host);
    return -1;
  }
  const int fd = socket(family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0), one = 1;
  if (fd < 0)
  {
    osmos_fail(err, "socket(%s): %s", host, strerror(errno));
    return -1;
  }
  if (family == AF_INET6)
    (void)setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &one, sizeof one);
  if (setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one) || bind(fd, (struct sockaddr *)&ss, slen) ||
      listen(fd, backlog))
  {
    const int se = errno;
    close(fd);
    if (se == EADDRINUSE)
      osmos_fail(err, "port %d on %s is in use (another osmos-api, or rig's: --port another)", port, host);
    else if (se == EACCES)
      osmos_fail(err, "port %d on %s: not permitted (a port under 1024 needs root)", port, host);
    else
      osmos_fail(err, "could not listen on %s:%d (%s)", host, port, strerror(se));
    return -1;
  }
  (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  struct sockaddr_storage bound;
  socklen_t blen = sizeof bound;
  if (getsockname(fd, (struct sockaddr *)&bound, &blen) == 0)
    *port_out = bound.ss_family == AF_INET6 ? (int)ntohs(((struct sockaddr_in6 *)&bound)->sin6_port)
                                            : (int)ntohs(((struct sockaddr_in *)&bound)->sin_port);
  else
    *port_out = port;
  *loopback_out = is_loop;
  return fd;
}

static bool host_ours(const Api *a, const char *host)
{
  const char *names[4] = {"localhost", "127.0.0.1", "[::1]", a->host_bound[0] ? a->host_bound : NULL};
  for (size_t i = 0; i < sizeof names / sizeof *names; i++)
  {
    if (!names[i])
      continue;
    const size_t n = strlen(names[i]);
    if (strncasecmp(host, names[i], n))
      continue;
    if (!host[n])
      return true;
    char *e = NULL;
    if (host[n] == ':' && host[n + 1] >= '0' && host[n + 1] <= '9' && strtol(host + n + 1, &e, 10) == a->port_bound &&
        !*e)
      return true;
  }
  return false;
}

static bool auth_ok(const Api *a, const Http *h)
{
  if (!a->api_key[0])
    return true;
  if (strncasecmp(h->auth, "Bearer ", 7) != 0)
    return false;
  const char *got = h->auth + 7;
  const size_t glen = strlen(got), klen = strlen(a->api_key);
  if (glen != klen)
    return false;
  volatile unsigned char diff = 0;
  for (size_t i = 0; i < klen; i++)
    diff |= (unsigned char)(got[i] ^ a->api_key[i]);
  return diff == 0;
}

static void answer(Api *a, Http *h)
{
  char err[OSMOS_ERR] = "";
  HttpHead rd;
  int status = http_read_head(h, &rd, err);
  if (status < 0)
  {
    http_head_free(&rd);
    return; /* silent clean 0-byte EOF */
  }
  if (status)
  {
    http_error(h, status, err);
    if (rd.any_bytes && status != 408)
      http_linger(h->fd, true);
    http_head_free(&rd);
    return;
  }
  if (!h->host[0])
  {
    http_error(h, 400, "no Host header (HTTP/1.1 requires one)");
    http_linger(h->fd, true), http_head_free(&rd);
    return;
  }
  if (a->loopback && !host_ours(a, h->host))
  {
    http_error(h, 403, "a Host not this server's (localhost, 127.0.0.1 or [::1], its port): refused");
    http_linger(h->fd, true), http_head_free(&rd);
    return;
  }
  if (h->origin[0] || h->origin_invalid)
  {
    bool allowed = false;
    if (!h->origin_invalid)
      for (int i = 0; !allowed && i < a->n_allow; i++)
        allowed = !strcmp(h->origin, a->allow[i]);
    if (!allowed)
    {
      http_error(h, 403,
                 "a browser's request (an Origin header): osmos-api serves local clients and the origins "
                 "--allow-origin names, not this page");
      http_linger(h->fd, true), http_head_free(&rd);
      return;
    }
    snprintf(h->cors, sizeof h->cors,
             "Access-Control-Allow-Origin: %s\r\n"
             "Access-Control-Expose-Headers: x-osmos-loop, x-osmos-seed, x-osmos-prompt, x-should-retry\r\n"
             "Vary: Origin\r\n",
             h->origin);
    if (!strcmp(h->method, "OPTIONS"))
    {
      http_preflight(h), http_head_free(&rd);
      return;
    }
  }
  char path[sizeof h->path];
  snprintf(path, sizeof path, "%s", h->path);
  char *q = strchr(path, '?');
  if (q)
    *q = 0;
  const bool get = !strcmp(h->method, "GET"), head = !strcmp(h->method, "HEAD"), post = !strcmp(h->method, "POST");
  /* check optional Bearer auth BEFORE body allocation (exempting /health probes) */
  if (strcmp(path, "/health") != 0 && !auth_ok(a, h))
  {
    http_error_head(h, 401, "missing or invalid API key (Authorization: Bearer <key>)", NULL, "invalid_api_key",
                    "WWW-Authenticate: Bearer\r\n");
    http_linger(h->fd, true), http_head_free(&rd);
    return;
  }
  /* /health answers anyone (no key): it reads no body - one declared is refused, never buffered (an unauthenticated
     client could otherwise hold max_conns x --max-body-mb of this server's memory) */
  if (!strcmp(path, "/health") && (rd.chunked || rd.content_len))
  {
    http_error_head(h, 400, "/health takes no request body", NULL, NULL, NULL);
    http_linger(h->fd, true), http_head_free(&rd);
    return;
  }
  status = http_read_body(h, &rd, err);
  if (status)
  {
    http_error(h, status, err);
    if (status != 408)
      http_linger(h->fd, true);
    return;
  }
  if (!strcmp(path, "/health"))
  {
    if (!get && !head)
      http_error_head(h, 405, "method not allowed", NULL, NULL, "Allow: GET, HEAD\r\n");
    else
    {
      const bool ready = engine_ready(&a->engine, NULL);
      const char *b = ready ? "{\"status\": \"ok\"}" : "{\"status\": \"loading\"}";
      const char *hdr = ready ? NULL : "Retry-After: 5\r\n";
      if (head)
        http_send_head(h, ready ? 200 : 503, "application/json", strlen(b), hdr);
      else
        http_send_h(h, ready ? 200 : 503, "application/json", b, strlen(b), hdr);
    }
  }
  else if (!strcmp(path, "/v1/models"))
  {
    if (get || head)
      api_models(a, h, head);
    else
      http_error_head(h, 405, "method not allowed", NULL, NULL, "Allow: GET, HEAD\r\n");
  }
  else if (!strncmp(path, "/v1/models/", 11) && path[11]) /* (an id may hold '/': org/model) */
  {
    if (get || head)
      api_model_one(a, h, path + 11, head);
    else
      http_error_head(h, 405, "method not allowed", NULL, NULL, "Allow: GET, HEAD\r\n");
  }
  else if (!strcmp(path, "/metrics"))
  {
    if (get || head)
      api_metrics(a, h, head);
    else
      http_error_head(h, 405, "method not allowed", NULL, NULL, "Allow: GET, HEAD\r\n");
  }
  else if (!strcmp(path, "/v1/chat/completions"))
  {
    if (post)
      api_chat(a, h);
    else
      http_error_head(h, 405, "method not allowed", NULL, NULL, "Allow: POST\r\n");
  }
  else
    http_error(h, 404, "not found (POST /v1/chat/completions, GET /v1/models, GET /v1/models/<id>, GET /health, GET /metrics)");
}

typedef struct ConnSlot
{
  Api *a;
  int fd;
  int idx;
} ConnSlot;

static void *conn_worker(void *arg)
{
  ConnSlot *slot = arg;
  Api *a = slot->a;
  const int fd = slot->fd, idx = slot->idx;
  Http h = {.fd = fd, .body_max = a->body_max};
  const int one = 1;
  const struct timeval idle = {API_IDLE_S, 0}, stall = {API_STALL_S, 0};
  (void)setsockopt(h.fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  (void)setsockopt(h.fd, SOL_SOCKET, SO_RCVTIMEO, &idle, sizeof idle);
  (void)setsockopt(h.fd, SOL_SOCKET, SO_SNDTIMEO, &stall, sizeof stall);
  answer(a, &h);
  free(h.body);
  pthread_mutex_lock(&a->conn_mu);
  a->conn_fds[idx] = -1;
  close(fd);
  a->conns--;
  if (a->conns == 0)
    pthread_cond_broadcast(&a->conn_cv);
  pthread_mutex_unlock(&a->conn_mu);
  return NULL;
}

static void shutdown_active_conns(Api *a)
{
  pthread_mutex_lock(&a->conn_mu);
  for (int i = 0; i < API_CONNS_MAX; i++)
    if (a->conn_fds[i] >= 0)
      (void)shutdown(a->conn_fds[i], SHUT_RDWR);
  pthread_mutex_unlock(&a->conn_mu);
}

static bool drain_conns(Api *a, int wait_s)
{
  struct timespec dl;
  clock_gettime(CLOCK_MONOTONIC, &dl);
  dl.tv_sec += wait_s;
  pthread_mutex_lock(&a->conn_mu);
  while (a->conns > 0)
    if (pthread_cond_timedwait(&a->conn_cv, &a->conn_mu, &dl) == ETIMEDOUT)
      break;
  const bool empty = a->conns == 0;
  pthread_mutex_unlock(&a->conn_mu);
  return empty;
}

static void finish_active_conns(Api *a)
{
  /* let in-flight workers finish writing their 500/503 responses first; force-close only sockets still waiting */
  if (!drain_conns(a, 2))
  {
    shutdown_active_conns(a);
    (void)drain_conns(a, 3);
  }
}

static void reject_fast(int fd, const char *msg)
{
  const struct timeval quick = {0, 50000}; /* 50ms: never stall accept loop */
  (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &quick, sizeof quick);
  http_error_head(&(Http){.fd = fd}, 503, msg, NULL, NULL, "Retry-After: 1\r\n");
  http_linger(fd, false);
  close(fd);
}

int server_run(Api *a, int lfd)
{
  ConnSlot slots[API_CONNS_MAX];
  for (int i = 0; i < API_CONNS_MAX; i++)
    a->conn_fds[i] = -1, slots[i] = (ConnSlot){a, -1, i};
  g_stop_count = 0;
  g_wake_fd = a->wake_wfd;
  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_handler = on_stop;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGTERM, &sa, NULL), sigaction(SIGINT, &sa, NULL);
  int exit_code = 0;
  for (;;)
  {
    if (g_stop_count)
    {
      close(lfd);
      const bool was_ready = engine_ready(&a->engine, NULL);
      const bool force = g_stop_count >= 2;
      fprintf(stderr, "osmos-api: %s\n",
              force       ? "forced stop (second signal): terminating engine immediately"
              : was_ready ? "stopping: the engine's conversations set aside"
                          : "stopping while engine is loading");
      const bool clean = engine_quit(&a->engine, force ? 0 : API_QUIT_S, &g_stop_count);
      finish_active_conns(a);
      fprintf(stderr, "osmos-api: %s\n", clean ? "the engine ended" : "the engine killed (it did not end in time)");
      exit_code = clean ? 0 : 1;
      break;
    }
    pthread_mutex_lock(&a->engine.mu);
    const bool dead = a->engine.dead;
    pthread_mutex_unlock(&a->engine.mu);
    if (dead)
    {
      close(lfd);
      (void)engine_quit(&a->engine, 2, &g_stop_count);
      finish_active_conns(a);
      fprintf(stderr, "osmos-api: the engine exited: this server with it\n");
      exit_code = 1;
      break;
    }
    struct pollfd pfds[2] = {{.fd = lfd, .events = POLLIN}, {.fd = a->wake_rfd, .events = POLLIN}};
    const int pr = poll(pfds, a->wake_rfd >= 0 ? 2 : 1, API_POLL_MS);
    if (pr <= 0)
      continue;
    if (a->wake_rfd >= 0 && (pfds[1].revents & POLLIN))
    {
      char drain[64];
      while (read(a->wake_rfd, drain, sizeof drain) > 0)
        ;
    }
    if (!(pfds[0].revents & POLLIN))
      continue;
    for (;;)
    {
      const int fd = accept4(lfd, NULL, NULL, SOCK_CLOEXEC);
      if (fd < 0)
      {
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)
          break;
        if (errno == EMFILE || errno == ENFILE)
        {
          fprintf(stderr, "osmos-api: accept4: %s (backing off)\n", strerror(errno));
          usleep(20 * 1000);
        }
        break;
      }
      int slot = -1;
      pthread_mutex_lock(&a->conn_mu);
      if (a->conns < a->max_conns)
      {
        for (int i = 0; i < API_CONNS_MAX; i++)
          if (a->conn_fds[i] < 0)
          {
            slot = i, a->conn_fds[i] = fd, a->conns++;
            break;
          }
      }
      if (slot < 0)
        a->conns_rejected++;
      pthread_mutex_unlock(&a->conn_mu);
      if (slot < 0)
      {
        reject_fast(fd, "too many connections");
        continue;
      }
      slots[slot].fd = fd;
      pthread_t t;
      if (pthread_create(&t, NULL, conn_worker, &slots[slot]))
      {
        pthread_mutex_lock(&a->conn_mu);
        a->conn_fds[slot] = -1, a->conns--, a->conns_rejected++;
        if (a->conns == 0)
          pthread_cond_broadcast(&a->conn_cv);
        pthread_mutex_unlock(&a->conn_mu);
        reject_fast(fd, "no thread for it");
        continue;
      }
      pthread_detach(t);
    }
  }
  g_wake_fd = -1;
  return exit_code;
}
