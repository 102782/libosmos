/* POST /v1/chat/completions response assembly (reply.h): streaming & whole replies, safe OOM parser fallback (A1),
   accurate SSE keep-alives + disconnect detection during tool calls (A3), reasoning_tokens usage, and typed errors */
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>

#include "answer.h"
#include "api.h"
#include "osmos/err.h"
#include "osmos/text/chat_qwen.h"
#include "reply.h"

void reply_make_boot_tag(char out[16])
{
  unsigned long long t = (unsigned long long)time(NULL);
  char rev[16];
  int n = 0;
  do
    rev[n++] = "0123456789abcdefghijklmnopqrstuvwxyz"[t % 36], t /= 36;
  while (t && n < 12);
  for (int k = 0; k < n; k++)
    out[k] = rev[n - 1 - k];
  out[n] = '-', out[n + 1] = 0;
}

static bool closed(int fd)
{
  char c;
  ssize_t k;
  do
    k = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
  while (k < 0 && errno == EINTR);
  return k == 0 || (k < 0 && errno != EAGAIN && errno != EWOULDBLOCK);
}

static int64_t now_ms(void)
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (int64_t)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

/* fetch tokens since *seen; keepalive timer advances ONLY on actual bytes flushed to s->fd (A3) */
bool reply_more(Api *a, Run *r, size_t *seen, Answer *s)
{
  if (!s->last_emit_ms)
    s->last_emit_ms = now_ms();
  if (s->wrote_any)
    s->last_emit_ms = now_ms(), s->wrote_any = false;
  bool ping = false, pp_prog = false;
  char pp_via[16] = "none";
  unsigned pp_reused = 0, pp_done = 0, pp_total = 0;
  double pp_ms = 0.0;
  pthread_mutex_lock(&r->mu);
  while (*seen == r->n && !r->done)
  {
    if (r->local_oom && !s->gone)
      break;
    if (s->stream && !s->gone && r->pp_seq != s->pp_seen)
    {
      s->pp_seen = r->pp_seq;
      if (r->pp_held < r->prompt_n)
      {
        pp_prog = true;
        snprintf(pp_via, sizeof pp_via, "%s", r->via[0] ? r->via : "none");
        pp_reused = r->reused, pp_done = r->prompt_done, pp_total = r->prompt_n, pp_ms = r->prompt_ms;
        break;
      }
    }
    int64_t wait_ms = WAIT_MS;
    if (s->stream && !s->gone)
    {
      const int64_t elapsed = now_ms() - s->last_emit_ms;
      if (elapsed >= (int64_t)s->keepalive_ms)
      {
        ping = true;
        break;
      }
      const int64_t rem = (int64_t)s->keepalive_ms - elapsed;
      if (rem < wait_ms)
        wait_ms = rem > 0 ? rem : 1;
    }
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    t.tv_sec += wait_ms / 1000;
    t.tv_nsec += (wait_ms % 1000) * 1000000L;
    t.tv_sec += t.tv_nsec / 1000000000L, t.tv_nsec %= 1000000000L;
    pthread_cond_timedwait(&r->cv, &r->mu, &t);
    if (*seen == r->n && !r->done && !s->gone && closed(s->fd))
    {
      s->gone = true;
      break;
    }
  }
  if (r->local_oom)
    s->gone = s->oom = true;
  const size_t from = *seen, to = r->n;
  if (s->gone)
  {
    const bool done = r->done;
    pthread_mutex_unlock(&r->mu);
    *seen = to;
    return !done;
  }
  int32_t stk[64];
  const size_t count = to - from;
  int32_t *tok = count == 0 ? NULL : count <= sizeof stk / sizeof *stk ? stk : malloc(count * sizeof *tok);
  if (tok)
    memcpy(tok, r->tok + from, count * sizeof *tok);
  const bool done = r->done && (tok || count == 0);
  pthread_mutex_unlock(&r->mu);
  const int64_t now = now_ms();
  /* check keepalive even when tokens are arriving (e.g. during PHASE_DONE tool calls or held whitespace) */
  if (!ping && !pp_prog && s->stream && !s->gone && now - s->last_emit_ms >= (int64_t)s->keepalive_ms)
    ping = true;
  if (pp_prog)
  {
    char msg[160];
    snprintf(msg, sizeof msg, "osmos-prefill via=%s reused=%u done=%u total=%u ms=%.0f", pp_via, pp_reused, pp_done,
             pp_total, pp_ms);
    s->last_emit_ms = now, s->gone = s->gone || !http_stream_comment_text(s->fd, msg);
  }
  else if (ping)
    s->last_emit_ms = now, s->gone = s->gone || !http_stream_comment(s->fd);
  if (count && !tok)
    return s->gone = s->oom = true, false;
  for (size_t i = 0; i < count; i++)
    if (!answer_take(s, a->tok, tok[i]))
      return (tok != stk ? free(tok) : (void)0), s->gone = s->oom = true, false;
  if (tok != stk)
    free(tok);
  *seen = to;
  /* check client disconnect periodically when nothing has been written recently (both non-stream and quiet stream) */
  if (!done && !s->gone && now - s->last_closed_ms >= 100 && (!s->stream || now - s->last_emit_ms >= 100))
  {
    s->last_closed_ms = now;
    if (closed(s->fd))
      s->gone = true;
  }
  return !done;
}

Json *reply_message(const Answer *s, const Request *rq, const char *boot_tag, long long rid, bool *parsed,
                    char err[OSMOS_ERR])
{
  char jerr[OSMOS_ERR] = "";
  JsonBuf b = {0};
  const ChatMode mode = rq->mode;
  const size_t budget = rq->tree_budget ? rq->tree_budget : API_TREE_MAX;
  const char *tag = boot_tag ? boot_tag : "";
  if ((*parsed = s->d->parse(s->d, rq, s->text.p ? s->text.p : "", s->shape.p ? s->shape.p : "", s->text.n, &b, err)))
  {
    Json *m = b.oom ? NULL : json_parse_within(b.p, b.n, budget, NULL, jerr);
    free(b.p);
    const Json *calls = json_get(m, "tool_calls");
    for (size_t i = 0; calls && i < calls->n; i++)
    {
      Json *c = calls->item[i];
      Json **item = realloc(c->item, (c->n + 1) * sizeof *item);
      char **key = realloc(c->key, (c->n + 1) * sizeof *key);
      size_t *klen = realloc(c->klen, (c->n + 1) * sizeof *klen);
      Json *id = calloc(1, sizeof *id);
      if (item)
        c->item = item;
      if (key)
        c->key = key;
      if (klen)
        c->klen = klen;
      if (!item || !key || !klen || !id || !(id->s = malloc(48)) || !(c->key[c->n] = strdup("id")))
        return free(id ? id->s : NULL), free(id), json_free(m), NULL;
      const int idn = snprintf(id->s, 48, "call_%s%lld_%zu", tag, rid, i);
      id->type = JSON_STRING;
      id->len = idn < 0 ? 0 : (size_t)(idn >= 48 ? 47 : idn);
      c->item[c->n] = id, c->klen[c->n] = 2, c->n++;
    }
    return m;
  }
  free(b.p);
  b = (JsonBuf){0}; /* A1: reset freed buffer before fallback writes */
  if (s->d->loose)
  {
    JsonBuf l = {0};
    s->d->loose(s->text.p ? s->text.p : "", s->shape.p ? s->shape.p : "", s->text.n, &l);
    Json *m = l.oom ? NULL : json_parse_within(l.p, l.n, budget, NULL, jerr);
    free(l.p);
    return m;
  }
  const char *p = s->text.p ? s->text.p : "", *sh = s->shape.p ? s->shape.p : "";
  size_t n = s->text.n;
  const char *eos_text = s->d->eos, *think_end = s->d->think_end;
  const size_t eos = strlen(eos_text);
  if (n >= eos && !memcmp(sh + n - eos, eos_text, eos))
    n -= eos;
  const char *end = mode == CHAT_THINKING ? memmem(sh, n, think_end, strlen(think_end)) : NULL;
  size_t rn = mode != CHAT_THINKING ? 0 : end ? (size_t)(end - sh) : n;
  size_t c0 = mode != CHAT_THINKING ? 0 : end ? rn + strlen(think_end) : n, r0 = 0;
  if (s->d->trims)
  {
    r0 = qchat_space_lead(sh, rn), c0 += qchat_space_lead(sh + c0, n - c0);
    if (end)
      rn -= qchat_space_trail(sh + r0, rn - r0);
  }
  json_puts(&b, "{\"role\": \"assistant\", \"content\": "), json_dump_string(&b, p + c0, n - c0);
  json_puts(&b, ", \"reasoning_content\": "), json_dump_string(&b, p + r0, rn - r0);
  json_puts(&b, ", \"tool_calls\": []}");
  Json *m = b.oom ? NULL : json_parse_within(b.p, b.n, budget, NULL, jerr);
  free(b.p);
  return m;
}

void reply_fail_at(const Http *h, int status, bool stream, const char *why, const char *param, const char *code,
                   const JsonBuf *completion, const char *eos)
{
  JsonBuf e = {0};
  json_puts(&e, "{\"error\": {\"message\": "), json_dump_string(&e, why, strlen(why));
  json_puts(&e, status >= 500 ? ", \"type\": \"server_error\"" : ", \"type\": \"invalid_request_error\"");
  if (param)
    json_puts(&e, ", \"param\": "), json_dump_string(&e, param, strlen(param));
  if (code)
    json_puts(&e, ", \"code\": "), json_dump_string(&e, code, strlen(code));
  if (completion && eos)
  {
    size_t n = completion->n;
    const size_t elen = strlen(eos);
    if (n >= elen && !memcmp(completion->p + n - elen, eos, elen))
      n -= elen;
    json_puts(&e, ", \"completion\": "), json_dump_string(&e, n ? completion->p : "", n);
  }
  json_puts(&e, "}}");
  if (e.oom)
  {
    if (!stream)
      http_error_code(h, status, why, param, code);
  }
  else if (stream)
    http_stream_event(h->fd, e.p, e.n);
  else
    http_send_h(h, status, "application/json", e.p, e.n, completion ? "x-should-retry: false\r\n" : NULL);
  free(e.p);
}

void reply_fail(const Http *h, bool stream, const char *why, const JsonBuf *completion, const char *eos)
{
  reply_fail_at(h, 500, stream, why, NULL, NULL, completion, eos);
}

void reply_loop_head(char *out, size_t cap, const Answer *s)
{
  char v[512];
  loop_header(v, sizeof v, s->loop);
  const int w = snprintf(out, cap, "x-osmos-loop: %s\r\n", v);
  if (s->sampled && w > 0 && (size_t)w < cap)
    snprintf(out + w, cap - (size_t)w, "x-osmos-seed: %llu\r\n", s->seed);
}

static void osmos_json(JsonBuf *b, const Loop *l, const Run *r, size_t prompt_n)
{
  const char *via = r->via[0] ? r->via : "none";
  char t[160];
  json_puts(b, ", \"osmos\": {\"loop\": ");
  loop_json_obj(b, l);
  json_puts(b, ", \"prompt\": {\"via\": ");
  json_dump_string(b, via, strlen(via));
  snprintf(t, sizeof t, ", \"reused\": %u, \"prompt_tokens\": %zu, \"computed\": %u}}", r->reused, prompt_n,
           r->prompt_done);
  json_puts(b, t);
}

static double safe_f(double v) { return isfinite(v) && v >= 0.0 ? v : 0.0; }

static void usage(JsonBuf *b, const Run *r, size_t prompt_n, size_t reasoning_tokens)
{
  char t[640];
  const size_t computed = prompt_n > r->reused ? prompt_n - r->reused : 0;
  const double pms = safe_f(r->prompt_ms), dms = safe_f(r->decode_ms);
  const double pps = pms > 0.0 ? safe_f(1e3 * (double)computed / pms) : 0.0;
  const double dps = dms > 0.0 ? safe_f(1e3 * (double)r->n / dms) : 0.0;
  snprintf(t, sizeof t,
           ", \"usage\": {\"prompt_tokens\": %zu, \"completion_tokens\": %zu, \"total_tokens\": %zu, "
           "\"prompt_tokens_details\": {\"cached_tokens\": %u}, "
           "\"completion_tokens_details\": {\"reasoning_tokens\": %zu}}, "
           "\"timings\": {\"prompt_n\": %zu, \"prompt_ms\": %.3f, \"prompt_per_second\": %.3f, "
           "\"predicted_n\": %zu, \"predicted_ms\": %.3f, \"predicted_per_second\": %.3f}",
           prompt_n, r->n, prompt_n + r->n, r->reused, reasoning_tokens, prompt_n, pms, pps, r->n, dms, dps);
  json_puts(b, t);
}

static const char *finish_of(const Run *r, const Json *m)
{
  const Json *calls = json_get(m, "tool_calls");
  if (calls && calls->n)
    return "tool_calls";
  return !strcmp(r->finish, "length") ? "length" : "stop";
}

void reply_stream_end(Answer *s, const Request *rq, const Run *r, const Json *m, size_t prompt_n)
{
  const Json *calls = json_get(m, "tool_calls");
  if (calls && calls->n)
  {
    JsonBuf d = {0};
    json_puts(&d, "{\"tool_calls\": [");
    for (size_t i = 0; i < calls->n; i++)
    {
      char ix[48];
      snprintf(ix, sizeof ix, "%s{\"index\": %zu", i ? ", " : "", i);
      json_puts(&d, ix);
      for (size_t k = 0; k < calls->item[i]->n; k++)
        json_puts(&d, ", "), json_dump_string(&d, calls->item[i]->key[k], calls->item[i]->klen[k]),
            json_puts(&d, ": "), json_dump(&d, calls->item[i]->item[k]);
      json_puts(&d, "}");
    }
    json_puts(&d, "]}");
    if (d.oom)
    {
      s->gone = s->oom = true;
      free(d.p);
      return;
    }
    answer_chunk(s, d.p, NULL, "");
    free(d.p);
  }
  JsonBuf u = {0};
  if (rq->usage)
    usage(&u, r, prompt_n, s->reasoning_tokens);
  osmos_json(&u, &rq->loop, r, prompt_n);
  if (u.oom)
    s->gone = s->oom = true;
  else
    answer_chunk(s, "{}", finish_of(r, m), u.p ? u.p : "");
  free(u.p);
  if (!s->gone)
    s->gone = !http_stream_event(s->fd, "[DONE]", 6);
}

void reply_whole(Answer *s, const Run *r, const Json *m, size_t prompt_n)
{
  JsonBuf b = {0};
  char t[128];
  json_puts(&b, "{\"id\": \""), json_puts(&b, s->id), json_puts(&b, "\", \"object\": \"chat.completion\"");
  snprintf(t, sizeof t, ", \"created\": %lld, \"model\": ", s->created);
  json_puts(&b, t), json_dump_string(&b, s->model, strlen(s->model));
  json_puts(&b, ", \"choices\": [{\"index\": 0, \"message\": {\"role\": \"assistant\"");
  for (size_t k = 0; k < m->n; k++)
  {
    const Json *v = m->item[k];
    if (!strcmp(m->key[k], "role") || (v->type == JSON_ARRAY && !v->n) ||
        (!strcmp(m->key[k], "reasoning_content") && !v->len))
      continue;
    json_puts(&b, ", "), json_dump_string(&b, m->key[k], m->klen[k]), json_puts(&b, ": "), json_dump(&b, v);
  }
  json_puts(&b, "}, \"finish_reason\": "), json_dump_string(&b, finish_of(r, m), strlen(finish_of(r, m)));
  json_puts(&b, "}]");
  usage(&b, r, prompt_n, s->reasoning_tokens);
  osmos_json(&b, s->loop, r, prompt_n);
  json_puts(&b, "}");
  char head[768];
  reply_loop_head(head, sizeof head, s);
  const size_t hl = strlen(head);
  const char *via = r->via[0] ? r->via : "none";
  if (hl < sizeof head)
    snprintf(head + hl, sizeof head - hl, "x-osmos-prompt: via=%s; reused=%u; prompt=%zu; computed=%u\r\n", via,
             r->reused, prompt_n, r->prompt_done);
  if (b.oom)
    http_error(s->http, 500, "out of memory");
  else
    http_send_h(s->http, 200, "application/json", b.p, b.n, head);
  free(b.p);
}
