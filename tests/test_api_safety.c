/* Part 2 (API) Wave 1 safety & correctness unit tests (links tools/api objects under make tests / asan / tsan) */
#define _GNU_SOURCE
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "answer.h"
#include "api.h"
#include "config.h"
#include "dialect.h"
#include "image.h"
#include "loop.h"
#include "reply.h"
#include "request.h"

#define CHECK(x)                                                               \
  do                                                                           \
  {                                                                            \
    if (!(x))                                                                  \
    {                                                                          \
      fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x);    \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

/* A1: reply_message() UAF + double-free when parser allocates out before returning false (e.g. calls.oom) */
static bool fake_oom_parse(const Dialect *d, const Request *r, const char *text, const char *shape, size_t n,
                           JsonBuf *out, char *err)
{
  (void)d, (void)r, (void)text, (void)shape, (void)n;
  json_puts(out, "{\"role\":\"assistant\",\"content\":\"partial\"}");
  osmos_fail(err, "simulated parser oom");
  return false;
}

static void test_a1_reply_message_oom_no_uaf(void)
{
  static const char *const no_refused[] = {NULL};
  Dialect d = {0};
  d.eos = "<eos>", d.think_end = "</think>", d.calls_open = "<calls>", d.refused = no_refused;
  d.parse = fake_oom_parse;
  Answer s = {0};
  s.d = &d;
  json_puts(&s.text, "hello<eos>");
  json_puts(&s.shape, "hello<eos>");
  Request rq = {0};
  rq.mode = CHAT_PLAIN;
  bool parsed = true;
  char err[OSMOS_ERR] = "";
  Json *m = reply_message(&s, &rq, "t-", 7, &parsed, err);
  CHECK(!parsed);
  CHECK(m != NULL);
  const Json *content = json_get(m, "content");
  CHECK(content && content->type == JSON_STRING && !strcmp(content->s, "hello"));
  json_free(m);
  answer_free(&s);
  printf("  A1 reply_message OOM no UAF/double-free ok\n");
}

/* A4: http_linger(fd, false) must be bounded even if peer streams bytes continuously */
typedef struct PumpArg
{
  int fd;
  atomic_bool stop;
} PumpArg;

static void *pump_thread(void *arg)
{
  PumpArg *p = arg;
  char buf[16384];
  memset(buf, 'A', sizeof buf);
  while (!atomic_load(&p->stop))
  {
    ssize_t k = send(p->fd, buf, sizeof buf, MSG_NOSIGNAL | MSG_DONTWAIT);
    if (k <= 0)
      usleep(1000);
  }
  return NULL;
}

static void test_a4_linger_nonblock_bounded(void)
{
  int sv[2];
  CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
  PumpArg pa = {sv[1], false};
  pthread_t th;
  CHECK(pthread_create(&th, NULL, pump_thread, &pa) == 0);
  usleep(20 * 1000); /* fill socket buffer */
  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  http_linger(sv[0], false);
  clock_gettime(CLOCK_MONOTONIC, &t1);
  atomic_store(&pa.stop, true);
  close(sv[0]);
  pthread_join(th, NULL);
  close(sv[1]);
  const double ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
  CHECK(ms < 500.0);
  printf("  A4 http_linger(false) bounded (%.2f ms) ok\n", ms);
}

/* A8: HTTP header syntax, Expect: 100-continue (417 / HTTP/1.0), and Origin sentinel */
static int send_req_and_read_head(const char *raw, Http *h, HttpHead *rd, char err[OSMOS_ERR], char *peer_out,
                                  size_t peer_cap)
{
  int sv[2];
  CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
  const size_t n = strlen(raw);
  CHECK(send(sv[1], raw, n, 0) == (ssize_t)n);
  shutdown(sv[1], SHUT_WR);
  memset(h, 0, sizeof *h);
  h->fd = sv[0];
  memset(rd, 0, sizeof *rd);
  const int st = http_read_head(h, rd, err);
  if (peer_out && peer_cap)
  {
    ssize_t k = recv(sv[1], peer_out, peer_cap - 1, MSG_DONTWAIT);
    peer_out[k > 0 ? k : 0] = '\0';
  }
  close(sv[0]);
  close(sv[1]);
  return st;
}

static void test_a8_http_head_hardening(void)
{
  Http h;
  HttpHead rd;
  char err[OSMOS_ERR], peer[256];

  /* Obs-fold & space before colon & missing colon must return 400 */
  CHECK(send_req_and_read_head("GET /health HTTP/1.1\r\nHost: localhost\r\n folded: 1\r\n\r\n", &h, &rd, err, NULL, 0) == 400);
  http_head_free(&rd);
  CHECK(send_req_and_read_head("GET /health HTTP/1.1\r\nHost : localhost\r\n\r\n", &h, &rd, err, NULL, 0) == 400);
  http_head_free(&rd);
  CHECK(send_req_and_read_head("GET /health HTTP/1.1\r\nBadHeaderNoColon\r\n\r\n", &h, &rd, err, NULL, 0) == 400);
  http_head_free(&rd);

  /* Unknown Expect value -> 417 Expectation Failed */
  CHECK(send_req_and_read_head("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n"
                               "Expect: not-100-continue\r\n\r\n{}",
                               &h, &rd, err, NULL, 0) == 417);
  http_head_free(&rd);

  /* HTTP/1.0 with Expect: 100-continue must NOT set rd.cont (no 100 Continue on HTTP/1.0) */
  CHECK(send_req_and_read_head("POST /v1/chat/completions HTTP/1.0\r\nHost: localhost\r\nContent-Length: 2\r\n"
                               "Expect: 100-continue\r\n\r\n",
                               &h, &rd, err, peer, sizeof peer) == 0);
  CHECK(!rd.cont);
  http_head_free(&rd);

  /* Empty Origin must NOT alias literal "?" and must set origin_invalid */
  CHECK(send_req_and_read_head("GET /health HTTP/1.1\r\nHost: localhost\r\nOrigin:\r\n\r\n", &h, &rd, err, NULL, 0) == 0);
  CHECK(strcmp(h.origin, "?") != 0);
  CHECK(h.origin_invalid);
  http_head_free(&rd);

  printf("  A8 HTTP header syntax, 417 Expect, HTTP/1.0 & Origin sentinel ok\n");
}

/* A9: config_read NUL, duplicate keys, directory auto-resolve, upfront validation & drafted budget fallback */
static void test_a9_config_hardening(void)
{
  char dir[] = "/tmp/osmos-api-safety-XXXXXX";
  CHECK(mkdtemp(dir) != NULL);
  char path[PATH_MAX], err[OSMOS_ERR];
  Config c;

  /* Directory without osmos.json -> clear error, not "not a JSON object" */
  CHECK(!config_read(dir, &c, err));
  CHECK(strstr(err, "not a JSON object") == NULL);

  /* Embedded NUL in string value refused */
  snprintf(path, sizeof path, "%s/nul.json", dir);
  FILE *f = fopen(path, "w");
  CHECK(f != NULL);
  fputs("{\"pack\":\"test\",\"model\":\"\\u0000/a\",\"max_context\":4096}", f);
  fclose(f);
  CHECK(!config_read(path, &c, err));
  unlink(path);

  /* Duplicate keys refused */
  snprintf(path, sizeof path, "%s/dup.json", dir);
  f = fopen(path, "w");
  CHECK(f != NULL);
  fputs("{\"pack\":\"a\",\"pack\":\"b\",\"model\":\"/m\",\"max_context\":4096}", f);
  fclose(f);
  CHECK(!config_read(path, &c, err));
  unlink(path);

  /* keep without picks refused upfront */
  snprintf(path, sizeof path, "%s/keep.json", dir);
  f = fopen(path, "w");
  CHECK(f != NULL);
  fputs("{\"pack\":\"a\",\"model\":\"/m\",\"max_context\":4096,\"keep\":16}", f);
  fclose(f);
  CHECK(!config_read(path, &c, err));
  unlink(path);

  /* recur.passes > 8 refused upfront */
  snprintf(path, sizeof path, "%s/rec.json", dir);
  f = fopen(path, "w");
  CHECK(f != NULL);
  fputs("{\"pack\":\"a\",\"model\":\"/m\",\"max_context\":4096,\"recur\":{\"path\":\"/r\",\"passes\":99}}", f);
  fclose(f);
  CHECK(!config_read(path, &c, err));
  unlink(path);

  /* Directory with osmos.json auto-resolved + k/m suffixes + drafted budget fallback + max_body_mb */
  snprintf(path, sizeof path, "%s/osmos.json", dir);
  f = fopen(path, "w");
  CHECK(f != NULL);
  fputs("{\"pack\":\"p\",\"model\":\"/m.gguf\",\"drafter\":\"/d.gguf\",\"budget_gib\":12,\"max_context\":\"64k\","
        "\"kv_tokens\":\"16k\",\"max_body_mb\":64}",
        f);
  fclose(f);
  CHECK(config_read(dir, &c, err));
  CHECK(c.max_context == 65536u && c.kv_tokens == 16384u);
  char *argv[CONFIG_ARGS_MAX];
  CHECK(config_argv(&c, "/bin/true", 1, NULL, argv, err));
  bool saw_budget_12 = false;
  for (int i = 0; argv[i]; i++)
    if (!strcmp(argv[i], "--budget") && argv[i + 1] && !strcmp(argv[i + 1], "12"))
      saw_budget_12 = true;
  CHECK(saw_budget_12);
  unlink(path);
  rmdir(dir);
  printf("  A9 config_read NUL, duplicate, dir-resolve, k/m suffixes & drafted budget fallback ok\n");
}

/* A9: request validation (embedded NUL in reasoning_effort, DS messages[*].tools, unknown nested keys, preserve alias) */
static void test_a9_request_hardening(void)
{
  char err[OSMOS_ERR] = "";
  const Dialect *dq = dialect_of("qwen4exp", "qwen4", NULL);
  const Dialect *dd = dialect_of("deepseek41", NULL, NULL);
  CHECK(dq && dd);
  Request r;

  /* Embedded NUL in reasoning_effort must be refused */
  const char *nul_eff = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"high\\u0000x\"}";
  Json *j = json_parse(nul_eff, strlen(nul_eff), err);
  CHECK(j != NULL);
  CHECK(!request_read(j, dq, false, true, 0.0, 1.0, 0, NULL, &r, err));
  json_free(j);

  /* DeepSeek messages[0].tools without top-level tools must NOT pass unvalidated through */
  const char *ds_msg_tools =
      "{\"messages\":[{\"role\":\"system\",\"content\":\"s\",\"tools\":\"evil\"},{\"role\":\"user\",\"content\":\"hi\"}]}";
  j = json_parse(ds_msg_tools, strlen(ds_msg_tools), err);
  CHECK(j != NULL);
  if (request_read(j, dd, false, true, 0.0, 1.0, 0, NULL, &r, err))
  {
    CHECK(json_get(r.messages->item[0], "tools") == NULL);
    request_free(&r);
  }
  json_free(j);

  /* Unknown subkey in thinking / stream_options must be refused */
  const char *bad_so = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream_options\":{\"bogus\":true}}";
  j = json_parse(bad_so, strlen(bad_so), err);
  CHECK(j != NULL);
  CHECK(!request_read(j, dq, false, true, 0.0, 1.0, 0, NULL, &r, err));
  json_free(j);

  /* max_tokens validated even when max_completion_tokens is also provided */
  const char *bad_mt =
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":-5,\"max_completion_tokens\":10}";
  j = json_parse(bad_mt, strlen(bad_mt), err);
  CHECK(j != NULL);
  CHECK(!request_read(j, dq, false, true, 0.0, 1.0, 0, NULL, &r, err));
  json_free(j);

  /* preserved_thinking alias works on Qwen4/LFM3 (and preserve_thinking on Hy4) */
  const Dialect *dl = dialect_of("lfm3", NULL, NULL);
  CHECK(dl != NULL);
  const char *pt_alias =
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"chat_template_kwargs\":{\"preserved_thinking\":true}}";
  j = json_parse(pt_alias, strlen(pt_alias), err);
  CHECK(j != NULL);
  CHECK(request_read(j, dl, false, false, 0.0, 1.0, 0, NULL, &r, err));
  CHECK(r.preserve == true && r.preserve_given == true);
  request_free(&r);
  json_free(j);

  /* Unknown field refusal hints ignore_fields */
  const char *unk = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"service_tier\":\"auto\"}";
  j = json_parse(unk, strlen(unk), err);
  CHECK(j != NULL);
  CHECK(!request_read(j, dq, false, true, 0.0, 1.0, 0, NULL, &r, err));
  CHECK(strstr(err, "ignore_fields") != NULL);
  json_free(j);

  printf("  A9 request NUL, DS message tools, nested subkeys, preserve alias & ignore_fields hint ok\n");
}

/* A10: image.c JSON_NULL, base64 whitespace, RFC 2397 data: params, role:"tool" images */
static void test_a10_image_ergonomics(void)
{
  /* Minimal valid 1x1 PNG (67 bytes), base64 with embedded newline and RFC 2397 charset param */
  static const char b64_png_nl[] =
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB\n"
      "CAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
  ApiVision cfg = {0};
  cfg.on = true, cfg.max_images = 4, cfg.max_bytes = 65536, cfg.max_pixels = API_IMAGE_PIXELS;
  char err[OSMOS_ERR] = "";

  /* 1. Text part with "image_url": null must NOT be treated as an image (even when vision is off!) */
  ApiVision off = {0};
  const char *null_img =
      "[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hi\",\"image_url\":null,\"image\":null}]}]";
  Json *msgs = json_parse(null_img, strlen(null_img), err);
  CHECK(msgs != NULL);
  ApiImages im = {0};
  CHECK(api_images_read(&off, msgs, &im, err));
  CHECK(im.n == 0);
  api_images_free(&im);
  json_free(msgs);

  /* 2. Whitespace/newlines in base64 + case-insensitive RFC 2397 data: URL + role:"tool" message */
  char buf[512];
  snprintf(buf, sizeof buf,
           "[{\"role\":\"tool\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":"
           "\"DATA:IMAGE/PNG;charset=utf-8;base64,%s\"}}]}]",
           b64_png_nl);
  /* JSON-escape the newline in b64_png_nl */
  JsonBuf jb = {0};
  json_puts(&jb, "[{\"role\":\"tool\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":");
  char url[256];
  snprintf(url, sizeof url, "DATA:IMAGE/PNG;charset=utf-8;base64,%s", b64_png_nl);
  json_dump_string(&jb, url, strlen(url));
  json_puts(&jb, "}}]}]");
  (void)buf;
  msgs = json_parse(jb.p, jb.n, err);
  free(jb.p);
  CHECK(msgs != NULL);
  CHECK(api_images_read(&cfg, msgs, &im, err));
  CHECK(im.n == 1 && im.v[0].width == 1 && im.v[0].height == 1);
  api_images_free(&im);
  json_free(msgs);

  printf("  A10 image JSON_NULL, base64 whitespace, RFC 2397 data: params & tool-role image ok\n");
}

/* A10: loop_read non-tool 4-turn chat must NOT be stuck, and >256 tool calls must not false-flag orphans */
static void test_a10_loop_hardening(void)
{
  char err[OSMOS_ERR] = "";
  const char *plain_chat =
      "[{\"role\":\"user\",\"content\":\"hi 1\"},{\"role\":\"assistant\",\"content\":\"reply 1\"},"
      "{\"role\":\"user\",\"content\":\"hi 2\"},{\"role\":\"assistant\",\"content\":\"reply 2\"},"
      "{\"role\":\"user\",\"content\":\"hi 3\"},{\"role\":\"assistant\",\"content\":\"reply 3\"},"
      "{\"role\":\"user\",\"content\":\"hi 4\"},{\"role\":\"assistant\",\"content\":\"reply 4\"},"
      "{\"role\":\"user\",\"content\":\"hi 5\"}]";
  Json *msgs = json_parse(plain_chat, strlen(plain_chat), err);
  CHECK(msgs != NULL);
  Loop l;
  loop_read(msgs, &l);
  CHECK(!l.stuck);
  json_free(msgs);

  /* 270 tool calls in one assistant turn, all answered -> zero orphans */
  JsonBuf jb = {0};
  json_puts(&jb, "[{\"role\":\"user\",\"content\":\"go\"},{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[");
  for (int i = 0; i < 270; i++)
  {
    char it[128];
    snprintf(it, sizeof it, "%s{\"id\":\"c%d\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}",
             i ? "," : "", i);
    json_puts(&jb, it);
  }
  json_puts(&jb, "]}");
  for (int i = 0; i < 270; i++)
  {
    char it[96];
    snprintf(it, sizeof it, ",{\"role\":\"tool\",\"tool_call_id\":\"c%d\",\"content\":\"ok\"}", i);
    json_puts(&jb, it);
  }
  json_puts(&jb, "]");
  msgs = json_parse(jb.p, jb.n, err);
  free(jb.p);
  CHECK(msgs != NULL);
  loop_read(msgs, &l);
  CHECK(l.n_orphan_calls == 0 && l.n_orphan_results == 0);
  json_free(msgs);

  printf("  A10 loop_read non-tool chat & >256 tool calls ok\n");
}

/* A10: answer_advance held-whitespace must scale linearly (not O(T^2)) */
static void test_a10_answer_whitespace_linear(void)
{
  const Dialect *dm = dialect_of("minicpm5_moe", NULL, NULL);
  CHECK(dm != NULL);
  int sv[2];
  CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
  Answer s = {0};
  s.fd = sv[0], s.stream = true, s.d = dm, s.phase = PHASE_CONTENT, s.begun = true;
  json_puts(&s.text, "x");
  json_puts(&s.shape, "x");
  s.sent = 1;
  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  for (int i = 0; i < 2000; i++)
  {
    json_puts(&s.text, "                ");
    json_puts(&s.shape, "                ");
    answer_advance(&s);
  }
  clock_gettime(CLOCK_MONOTONIC, &t1);
  answer_free(&s);
  close(sv[0]);
  close(sv[1]);
  const double ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
  CHECK(ms < 100.0);
  printf("  A10 answer_advance held whitespace linear (%.2f ms for 32 KB) ok\n", ms);
}

/* a marker's held prefix ('<', minicpm5's "<function") followed by whitespace: released with the text after it, as
   before the whitespace fast path - never taken for held whitespace (lost from a stream at a length finish) */
static void test_a10_answer_held_prefix(void)
{
  const Dialect *dm = dialect_of("minicpm5_moe", NULL, NULL);
  CHECK(dm != NULL && dm->trims && dm->calls_open[0] == '<');
  int sv[2];
  CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
  Answer s = {0}; /* (not streamed: what advance releases is read from sent, no SSE framing needed) */
  s.fd = sv[0], s.stream = false, s.d = dm, s.phase = PHASE_CONTENT, s.begun = true;
  const char *pieces[] = {"x", " <", " "};
  for (size_t i = 0; i < sizeof pieces / sizeof *pieces; i++)
  {
    json_puts(&s.text, pieces[i]);
    json_puts(&s.shape, pieces[i]);
    answer_advance(&s);
  }
  CHECK(s.sent == strlen("x <")); /* "x" then " <" streamed; the trailing space alone held */
  answer_free(&s);
  close(sv[0]);
  close(sv[1]);
  printf("  A10 answer_advance releases a held marker prefix before whitespace ok\n");
}

int main(void)
{
  printf("[test_api_safety] start\n");
  test_a1_reply_message_oom_no_uaf();
  test_a4_linger_nonblock_bounded();
  test_a8_http_head_hardening();
  test_a9_config_hardening();
  test_a9_request_hardening();
  test_a10_image_ergonomics();
  test_a10_loop_hardening();
  test_a10_answer_whitespace_linear();
  test_a10_answer_held_prefix();
  printf("[test_api_safety] ok\n");
  return 0;
}
