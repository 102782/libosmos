/* HTTP/1.1 request reader (api.h): strict RFC 9112 header syntax, EINTR-safe non-blocking deadline reads,
   Content-Length and Transfer-Encoding: chunked body reading, Expect: 100-continue / 417 handling */
#define _GNU_SOURCE
#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <time.h>

#include "api.h"
#include "osmos/err.h"

static double now_s(void)
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static bool send_100_continue(int fd)
{
  const char *p = "HTTP/1.1 100 Continue\r\n\r\n";
  size_t n = 25;
  while (n)
  {
    ssize_t k;
    do
      k = send(fd, p, n, MSG_NOSIGNAL);
    while (k < 0 && errno == EINTR);
    if (k <= 0)
      return false;
    p += k, n -= (size_t)k;
  }
  return true;
}

/* EINTR-safe deadline recv: >0 bytes read, 0 EOF, -1 error, -2 deadline passed */
static ssize_t recv_by(int fd, void *p, size_t n, double deadline)
{
  for (;;)
  {
    const double left = deadline - now_s();
    if (left <= 0)
      return -2;
    struct pollfd q = {fd, POLLIN, 0};
    const int ms = (int)(left * 1000.0) + 1;
    const int r = poll(&q, 1, ms > 0 ? ms : 1);
    if (r == 0)
      return -2;
    if (r < 0)
    {
      if (errno == EINTR)
        continue;
      return -1;
    }
    ssize_t k;
    do
      k = recv(fd, p, n, MSG_DONTWAIT);
    while (k < 0 && errno == EINTR);
    if (k < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
      continue; /* spurious poll wakeup: loop and recheck deadline */
    return k;
  }
}

/* RFC 9110 tchar: token characters permitted in HTTP method and header field names */
static bool is_tchar(unsigned char c)
{
  if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'))
    return true;
  return c == '!' || c == '#' || c == '$' || c == '%' || c == '&' || c == '\'' || c == '*' || c == '+' || c == '-' ||
         c == '.' || c == '^' || c == '_' || c == '`' || c == '|' || c == '~';
}

static bool valid_token(const char *s, size_t n)
{
  if (!n)
    return false;
  for (size_t i = 0; i < n; i++)
    if (!is_tchar((unsigned char)s[i]))
      return false;
  return true;
}

static bool valid_header_list(const char *v, size_t n)
{
  for (size_t i = 0; i < n; i++)
  {
    const unsigned char c = (unsigned char)v[i];
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' ||
                    c == '_' || c == '.' || c == ',' || c == ' ' || c == '\t';
    if (!ok)
      return false;
  }
  return n > 0;
}

static void trim_ows(const char **v, const char **e)
{
  while (*v < *e && (**v == ' ' || **v == '\t'))
    (*v)++;
  while (*e > *v && ((*e)[-1] == ' ' || (*e)[-1] == '\t'))
    (*e)--;
}

static bool hdr_is(const char *name, size_t nlen, const char *lit)
{
  const size_t n = strlen(lit);
  return nlen == n && !strncasecmp(name, lit, n);
}

static int hex_val(unsigned char c)
{
  if (c >= '0' && c <= '9')
    return c - '0';
  if (c >= 'a' && c <= 'f')
    return c - 'a' + 10;
  if (c >= 'A' && c <= 'F')
    return c - 'A' + 10;
  return -1;
}

void http_head_free(HttpHead *rd)
{
  free(rd->buf);
  rd->buf = NULL;
}

/* read and validate headers: 0 ok, -1 clean 0-byte EOF (caller closes silently), else HTTP status (err why) */
int http_read_head(Http *h, HttpHead *rd, char err[OSMOS_ERR])
{
  memset(rd, 0, sizeof *rd);
  const size_t body_max = h->body_max ? h->body_max : API_BODY_MAX;
  char *head = malloc(API_HEAD_MAX + 1);
  if (!head)
    return osmos_fail(err, "out of memory"), 500;
  size_t n = 0;
  char *end = NULL;
  double deadline = now_s() + API_REQUEST_S;
  while (!end)
  {
    if (n == API_HEAD_MAX)
      return free(head), osmos_fail(err, "headers past %u bytes", API_HEAD_MAX), 431;
    const ssize_t k = recv_by(h->fd, head + n, API_HEAD_MAX - n, deadline);
    if (k == -2)
      return free(head), osmos_fail(err, "the request's headers not whole within %d s", API_REQUEST_S), 408;
    if (k <= 0)
    {
      free(head);
      if (!n && k == 0)
        return -1; /* idle peer closed cleanly without sending bytes */
      return osmos_fail(err, "the connection closed in the headers"), 400;
    }
    if (!n)
      deadline = now_s() + API_REQUEST_S, rd->any_bytes = true;
    n += (size_t)k, head[n] = 0;
    end = memmem(head, n, "\r\n\r\n", 4);
  }
  const size_t head_len = (size_t)(end + 2 - head);
  if (memchr(head, 0, head_len))
    return free(head), osmos_fail(err, "NUL byte in HTTP headers"), 400;
  for (const char *p = head; p < head + head_len; p++)
    if (*p == '\r')
    {
      if (p + 1 >= head + head_len || p[1] != '\n')
        return free(head), osmos_fail(err, "bare CR in HTTP headers"), 400;
      p++;
    }
    else if (*p == '\n')
      return free(head), osmos_fail(err, "bare LF in HTTP headers"), 400;
  const char *rl_end = memmem(head, head_len, "\r\n", 2);
  const char *sp1 = rl_end ? memchr(head, ' ', (size_t)(rl_end - head)) : NULL;
  const char *sp2 = sp1 ? memchr(sp1 + 1, ' ', (size_t)(rl_end - (sp1 + 1))) : NULL;
  const size_t mlen = sp1 ? (size_t)(sp1 - head) : 0;
  const size_t plen = sp2 ? (size_t)(sp2 - (sp1 + 1)) : 0;
  const size_t vlen = sp2 ? (size_t)(rl_end - (sp2 + 1)) : 0;
  if (!sp1 || !sp2 || !valid_token(head, mlen) || mlen >= sizeof h->method || !plen || vlen != 8 ||
      memcmp(sp2 + 1, "HTTP/1.", 7) || (sp2[8] != '0' && sp2[8] != '1') || memchr(sp2 + 1, ' ', vlen))
    return free(head), osmos_fail(err, "not an HTTP/1.x request line"), 400;
  if (plen >= sizeof h->path)
    return free(head), osmos_fail(err, "request URI too long"), 414;
  memcpy(h->method, head, mlen), h->method[mlen] = 0;
  memcpy(h->path, sp1 + 1, plen), h->path[plen] = 0;
  rd->http10 = (sp2[8] == '0');
  size_t length = 0;
  bool has_length = false, has_te = false, has_origin = false, has_host = false, has_auth = false, cont = false;
  for (char *l = (char *)rl_end + 2; l < end;)
  {
    char *le = memmem(l, (size_t)(end + 2 - l), "\r\n", 2);
    if (!le)
      break;
    if (*l == ' ' || *l == '\t')
      return free(head), osmos_fail(err, "obsolete line folding in HTTP headers"), 400;
    const char *colon = memchr(l, ':', (size_t)(le - l));
    if (!colon || !valid_token(l, (size_t)(colon - l)))
      return free(head), osmos_fail(err, "malformed HTTP header line"), 400;
    const size_t nlen = (size_t)(colon - l);
    const char *v = colon + 1, *e = le;
    trim_ows(&v, &e);
    const size_t vn = (size_t)(e - v);
    if (hdr_is(l, nlen, "Content-Length"))
    {
      char *endp = NULL;
      errno = 0;
      const unsigned long long cl = vn && *v >= '0' && *v <= '9' ? strtoull(v, &endp, 10) : 0;
      if (!vn || *v < '0' || *v > '9' || endp != e)
        return free(head), osmos_fail(err, "a Content-Length not one number of bytes"), 400;
      if (errno == ERANGE || cl > body_max)
        return free(head), osmos_fail(err, "a body past %zu bytes", body_max), 413;
      if (has_length && cl != length)
        return free(head), osmos_fail(err, "a Content-Length not one number of bytes"), 400;
      length = (size_t)cl, has_length = true;
    }
    else if (hdr_is(l, nlen, "Transfer-Encoding"))
    {
      if (has_te || vn != 7 || strncasecmp(v, "chunked", 7))
        return free(head), osmos_fail(err, "unsupported Transfer-Encoding (chunked only)"), 400;
      has_te = true;
    }
    else if (hdr_is(l, nlen, "Origin"))
    {
      if (has_origin)
        return free(head), osmos_fail(err, "two Origin headers"), 400;
      has_origin = true;
      if (!vn || vn >= sizeof h->origin)
        h->origin_invalid = true, h->origin[0] = 0;
      else
        memcpy(h->origin, v, vn), h->origin[vn] = 0;
    }
    else if (hdr_is(l, nlen, "Host"))
    {
      if (has_host || vn >= sizeof h->host)
        return free(head), osmos_fail(err, "a Host header too long, or two"), 400;
      has_host = true;
      memcpy(h->host, v, vn), h->host[vn] = 0;
    }
    else if (hdr_is(l, nlen, "Authorization"))
    {
      if (has_auth || vn >= sizeof h->auth)
        h->auth[0] = '\x01', h->auth[1] = 0; /* unmatchable invalid auth marker */
      else
        memcpy(h->auth, v, vn), h->auth[vn] = 0;
      has_auth = true;
    }
    else if (hdr_is(l, nlen, "Access-Control-Request-Headers"))
    {
      if (vn && valid_header_list(v, vn))
      {
        const size_t cur = strlen(h->req_headers);
        if (!cur && vn < sizeof h->req_headers)
          memcpy(h->req_headers, v, vn), h->req_headers[vn] = 0;
        else if (cur && cur + 2 + vn < sizeof h->req_headers)
          memcpy(h->req_headers + cur, ", ", 2), memcpy(h->req_headers + cur + 2, v, vn),
              h->req_headers[cur + 2 + vn] = 0;
      }
    }
    else if (hdr_is(l, nlen, "Expect"))
    {
      if (vn != 12 || strncasecmp(v, "100-continue", 12))
        return free(head), osmos_fail(err, "unsupported Expect header (100-continue only)"), 417;
      if (!rd->http10)
        cont = true;
    }
    l = le + 2;
  }
  if (has_te && has_length)
    return free(head), osmos_fail(err, "both Content-Length and Transfer-Encoding"), 400;
  if (!strcmp(h->method, "POST") && !has_length && !has_te)
    return free(head), osmos_fail(err, "a POST without Content-Length"), 411;
  rd->buf = head, rd->len = n, rd->body_off = (size_t)(end + 4 - head);
  rd->content_len = length, rd->chunked = has_te, rd->cont = cont, rd->deadline = deadline;
  return 0;
}

static int chunk_fill(int fd, char *buf, size_t cap, size_t *at, size_t *len, double deadline, char err[OSMOS_ERR])
{
  if (*at > 0)
  {
    const size_t rem = *len - *at;
    if (rem)
      memmove(buf, buf + *at, rem);
    *len = rem, *at = 0;
  }
  if (*len >= cap)
    return osmos_fail(err, "chunk header too long"), 400;
  const ssize_t k = recv_by(fd, buf + *len, cap - *len, deadline);
  if (k == -2)
    return osmos_fail(err, "the request's body not whole within its deadline (%d s and %d s a MB)", API_REQUEST_S,
                      API_BODY_S_MB),
           408;
  if (k <= 0)
    return osmos_fail(err, "the connection closed in the body"), 400;
  *len += (size_t)k;
  return 0;
}

static int read_chunked_body(Http *h, HttpHead *rd, char err[OSMOS_ERR])
{
  const size_t body_max = h->body_max ? h->body_max : API_BODY_MAX;
  char *buf = rd->buf;
  size_t at = rd->body_off, len = rd->len;
  const size_t cap = API_HEAD_MAX;
  if (rd->cont && at == len)
    send_100_continue(h->fd);
  char *out = NULL;
  size_t out_n = 0, out_cap = 0;
  for (;;)
  {
    const double deadline = rd->deadline + (double)API_BODY_S_MB * ((double)out_n / (1u << 20));
    char *le = NULL;
    while (!(le = memmem(buf + at, len - at, "\r\n", 2)))
    {
      if (len - at >= 1024)
        return free(out), http_head_free(rd), osmos_fail(err, "chunk header too long"), 400;
      const int st = chunk_fill(h->fd, buf, cap, &at, &len, deadline, err);
      if (st)
        return free(out), http_head_free(rd), st;
    }
    const size_t llen = (size_t)(le - (buf + at));
    if (!llen || llen >= 1024 || memchr(buf + at, '\n', llen) || memchr(buf + at, '\r', llen) ||
        memchr(buf + at, 0, llen))
      return free(out), http_head_free(rd), osmos_fail(err, "malformed chunk header"), 400;
    size_t sz = 0, i = 0;
    int hv;
    while (i < llen && (hv = hex_val((unsigned char)buf[at + i])) >= 0)
    {
      if (sz > (body_max - (size_t)hv) / 16)
        return free(out), http_head_free(rd), osmos_fail(err, "a body past %zu bytes", body_max), 413;
      sz = sz * 16 + (size_t)hv;
      i++;
    }
    if (!i)
      return free(out), http_head_free(rd), osmos_fail(err, "malformed chunk size"), 400;
    while (i < llen && (buf[at + i] == ' ' || buf[at + i] == '\t'))
      i++;
    if (i < llen && buf[at + i] != ';')
      return free(out), http_head_free(rd), osmos_fail(err, "malformed chunk header"), 400;
    at = (size_t)(le + 2 - buf);
    if (!sz)
    {
      size_t tbytes = 0;
      for (;;)
      {
        char *te = NULL;
        while (!(te = memmem(buf + at, len - at, "\r\n", 2)))
        {
          if (tbytes + (len - at) >= API_HEAD_MAX)
            return free(out), http_head_free(rd), osmos_fail(err, "chunk trailers too large"), 431;
          const int st = chunk_fill(h->fd, buf, cap, &at, &len, deadline, err);
          if (st)
            return free(out), http_head_free(rd), st;
        }
        const size_t tl = (size_t)(te - (buf + at));
        if (memchr(buf + at, '\n', tl) || memchr(buf + at, '\r', tl) || memchr(buf + at, 0, tl))
          return free(out), http_head_free(rd), osmos_fail(err, "malformed chunk trailer"), 400;
        at = (size_t)(te + 2 - buf);
        tbytes += tl + 2;
        if (!tl)
          break;
        if (tbytes >= API_HEAD_MAX)
          return free(out), http_head_free(rd), osmos_fail(err, "chunk trailers too large"), 431;
      }
      if (!out && !(out = malloc(1)))
        return http_head_free(rd), osmos_fail(err, "out of memory"), 500;
      out[out_n] = 0;
      h->body = out, h->body_n = out_n;
      http_head_free(rd);
      return 0;
    }
    if (sz > body_max - out_n)
      return free(out), http_head_free(rd), osmos_fail(err, "a body past %zu bytes", body_max), 413;
    const size_t need = out_n + sz + 1;
    if (need > out_cap)
    {
      size_t nc = out_cap ? out_cap : 4096;
      while (nc < need)
        nc = nc > (body_max + 1) / 2 ? body_max + 1 : nc * 2;
      char *no = realloc(out, nc);
      if (!no)
        return free(out), http_head_free(rd), osmos_fail(err, "out of memory"), 500;
      out = no, out_cap = nc;
    }
    size_t got = 0;
    while (got < sz)
    {
      if (at < len)
      {
        const size_t take = (len - at) < (sz - got) ? (len - at) : (sz - got);
        memcpy(out + out_n, buf + at, take);
        out_n += take, got += take, at += take;
      }
      else
      {
        const double dl = rd->deadline + (double)API_BODY_S_MB * ((double)out_n / (1u << 20));
        const int st = chunk_fill(h->fd, buf, cap, &at, &len, dl, err);
        if (st)
          return free(out), http_head_free(rd), st;
      }
    }
    while (len - at < 2)
    {
      const double dl = rd->deadline + (double)API_BODY_S_MB * ((double)out_n / (1u << 20));
      const int st = chunk_fill(h->fd, buf, cap, &at, &len, dl, err);
      if (st)
        return free(out), http_head_free(rd), st;
    }
    if (buf[at] != '\r' || buf[at + 1] != '\n')
      return free(out), http_head_free(rd), osmos_fail(err, "malformed chunked body"), 400;
    at += 2;
  }
}

int http_read_body(Http *h, HttpHead *rd, char err[OSMOS_ERR])
{
  if (rd->chunked)
    return read_chunked_body(h, rd, err);
  const size_t length = rd->content_len;
  char *body = malloc(length + 1);
  if (!body)
    return http_head_free(rd), osmos_fail(err, "out of memory"), 500;
  const size_t have = rd->len - rd->body_off;
  size_t got = have < length ? have : length;
  if (got)
    memcpy(body, rd->buf + rd->body_off, got);
  http_head_free(rd);
  if (rd->cont && got < length)
    send_100_continue(h->fd);
  const double deadline = rd->deadline + (double)API_BODY_S_MB * ((double)length / (1u << 20));
  while (got < length)
  {
    const ssize_t k = recv_by(h->fd, body + got, length - got, deadline);
    if (k == -2)
      return free(body),
             osmos_fail(err, "the request's body not whole within its deadline (%d s and %d s a MB)", API_REQUEST_S,
                        API_BODY_S_MB),
             408;
    if (k <= 0)
      return free(body), osmos_fail(err, "the connection closed in the body"), 400;
    got += (size_t)k;
  }
  body[got] = 0;
  h->body = body, h->body_n = got;
  return 0;
}
