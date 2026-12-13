/* osmos-api: OpenAI-compatible HTTP server over osmos-serve (DESIGN.md, "osmos-api") */
#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "api.h"
#include "config.h"
#include "dialect.h"
#include "osmos/err.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/model/gguf.h"
#include "osmos/version.h"
#include "reply.h"
#include "server.h"

#define API_CTX_MIN 4096u
#define API_CTX_MAX 1048576u

static const char kUsage[] =
    "usage:\n"
    "  osmos-api --config <pack-dir|osmos.json> [--port N] [--port-file <path>] [--host A]\n"
    "            [--engine <osmos-serve>] [--ctx N|Nk|Nm] [--kv-tokens N|Nk|Nm|auto | --kv-gb GiB]\n"
    "            [--max-body-mb 1..128] [--api-key <key>] [--allow-origin <origin>]...\n"
    "            [--keepalive-ms N] [--check]\n"
    "  osmos-api --tokenize --model <first shard>\n"
    "  osmos-api --version | --help | -h\n";

static int die(const char *why)
{
  fprintf(stderr, "osmos-api: %s\n", why);
  return 1;
}

static int tokenize(const char *model)
{
  char err[OSMOS_ERR] = "";
  Gguf *g = gguf_header(model, err);
  Tokenizer *t = g ? tokenizer_create(g, err) : NULL;
  gguf_destroy(g);
  if (!t)
    return die(err);
  JsonBuf in = {0};
  char buf[1 << 16];
  size_t k;
  while ((k = fread(buf, 1, sizeof buf, stdin)) > 0)
  {
    json_put(&in, buf, k);
    if (in.oom)
      break;
  }
  const bool io_err = ferror(stdin) != 0;
  if (in.oom || io_err)
  {
    free(in.p), tokenizer_destroy(t);
    return die(in.oom ? "out of memory reading stdin" : "error reading stdin");
  }
  int32_t *ids = malloc((in.n + 1) * sizeof *ids);
  const int64_t n = ids ? tokenizer_encode(t, in.p ? in.p : "", in.n, true, ids, in.n + 1) : -1;
  if (n < 0)
  {
    free(ids), free(in.p), tokenizer_destroy(t);
    return die(ids ? "tokenizer_encode failed" : "out of memory");
  }
  for (int64_t i = 0; i < n; i++)
    printf(i ? ",%d" : "%d", ids[i]);
  printf("\n");
  free(ids), free(in.p), tokenizer_destroy(t);
  return 0;
}

static unsigned ctx_of(const char *s)
{
  if (!s || *s < '0' || *s > '9')
    return 0;
  errno = 0;
  char *end = NULL;
  const unsigned long long v = strtoull(s, &end, 10);
  const unsigned long long m = !*end                                     ? 1
                               : (*end == 'k' || *end == 'K') && !end[1] ? 1024
                               : (*end == 'm' || *end == 'M') && !end[1] ? 1048576
                                                                         : 0;
  if (errno || end == s || !m || v > API_CTX_MAX / m)
    return 0;
  const unsigned long long n = v * m;
  return n >= API_CTX_MIN ? (unsigned)n : 0;
}

static int parse_port(const char *s)
{
  if (!s || *s < '0' || *s > '9')
    return -1;
  errno = 0;
  char *end = NULL;
  const long v = strtol(s, &end, 10);
  return errno || *end || v < 0 || v > 65535 ? -1 : (int)v;
}

/* parse "--flag value" or "--flag=value": 1 matched, 0 not matched, -1 missing value */
static int match_opt(int argc, char **argv, int *i, const char *flag, const char **val)
{
  const char *a = argv[*i];
  const size_t n = strlen(flag);
  if (!strcmp(a, flag))
  {
    if (*i + 1 >= argc)
      return -1;
    *val = argv[++(*i)];
    return 1;
  }
  if (!strncmp(a, flag, n) && a[n] == '=')
  {
    *val = a + n + 1;
    return 1;
  }
  return 0;
}

static bool write_port_file(const char *path, int port, char err[OSMOS_ERR])
{
  char tmp[PATH_MAX];
  if (snprintf(tmp, sizeof tmp, "%s.tmp.%ld", path, (long)getpid()) >= (int)sizeof tmp)
    return osmos_fail(err, "--port-file path too long");
  FILE *f = fopen(tmp, "wb");
  if (!f)
    return osmos_fail(err, "--port-file %s: %s", path, strerror(errno));
  const bool ok = fprintf(f, "%d\n", port) > 0 && fflush(f) == 0 && fclose(f) == 0 && rename(tmp, path) == 0;
  if (!ok)
  {
    const int se = errno;
    (void)unlink(tmp);
    return osmos_fail(err, "--port-file %s: %s", path, strerror(se));
  }
  return true;
}

static bool vision_of(Api *a, const Config *c, bool create_dir, char err[OSMOS_ERR])
{
  ApiVision *v = &a->vision;
  v->pad = a->d->image_pad ? tokenizer_find(a->tok, a->d->image_pad) : -1;
  if (!c->vision_rows[0] && !c->vision_mmproj[0])
    return true;
  if (v->pad < 0)
    return osmos_fail(err, "osmos.json: vision: this model's chat takes no images (no image placeholder)");
  v->on = true;
  snprintf(v->rows, sizeof v->rows, "%s", c->vision_mmproj[0] ? c->vision_mmproj : c->vision_rows);
  v->tokens = c->vision_mmproj[0] ? (c->vision_tokens ? c->vision_tokens : 1024) : 0;
  v->max_images = c->vision_max_images > 0 && c->vision_max_images < GEN_IMAGES_MAX ? (unsigned)c->vision_max_images
                                                                                    : GEN_IMAGES_MAX;
  v->max_bytes = c->vision_max_bytes > 0 && c->vision_max_bytes < (double)a->body_max ? (size_t)c->vision_max_bytes
                                                                                      : a->body_max;
  v->max_pixels = c->vision_max_pixels > 0 && c->vision_max_pixels < (double)API_IMAGE_PIXELS
                      ? (uint64_t)c->vision_max_pixels
                      : API_IMAGE_PIXELS;
  if (!create_dir)
    return true;
  const char *tmp = getenv("TMPDIR");
  snprintf(v->dir, sizeof v->dir, "%s/osmos-api-images-XXXXXX", tmp && *tmp ? tmp : "/tmp");
  if (!mkdtemp(v->dir))
    return v->dir[0] = 0, osmos_fail(err, "vision: the images' directory not made under %s", tmp && *tmp ? tmp : "/tmp");
  return true;
}

static void init_api_sync(Api *a)
{
  a->wake_rfd = a->wake_wfd = -1;
  a->engine.in_fd = a->engine.out_fd = -1;
  pthread_mutex_init(&a->seen_mu, NULL);
  pthread_mutex_init(&a->ignore_log.mu, NULL);
  pthread_mutex_init(&a->conn_mu, NULL);
  pthread_condattr_t cattr;
  pthread_condattr_init(&cattr);
  pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
  pthread_cond_init(&a->conn_cv, &cattr);
  pthread_condattr_destroy(&cattr);
}

int main(int argc, char **argv)
{
  Api api;
  memset(&api, 0, sizeof api);
  init_api_sync(&api);
  int rc = 1, lfd = -1;
  bool engine_up = false;

  bool want_tokenize = false, want_version = false, want_help = false, want_check = false;
  const char *cfg_path = NULL, *model_path = NULL, *engine_arg = NULL, *port_file = NULL;
  bool port_written = false;
  const char *host = "127.0.0.1", *port_arg = NULL, *ctx_arg = NULL;
  const char *kv_tok_arg = NULL, *kv_gb_arg = NULL, *ka_arg = NULL, *body_mb_arg = NULL, *key_arg = NULL;
  for (int i = 1; i < argc; i++)
  {
    const char *a = argv[i], *v = NULL;
    int m = 0;
    if (!strcmp(a, "--help") || !strcmp(a, "-h"))
      want_help = true;
    else if (!strcmp(a, "--version"))
      want_version = true;
    else if (!strcmp(a, "--tokenize"))
      want_tokenize = true;
    else if (!strcmp(a, "--check"))
      want_check = true;
    else if ((m = match_opt(argc, argv, &i, "--config", &v)) != 0)
      cfg_path = v;
    else if ((m = match_opt(argc, argv, &i, "--model", &v)) != 0)
      model_path = v;
    else if ((m = match_opt(argc, argv, &i, "--engine", &v)) != 0)
      engine_arg = v;
    else if ((m = match_opt(argc, argv, &i, "--host", &v)) != 0)
      host = v;
    else if ((m = match_opt(argc, argv, &i, "--port", &v)) != 0)
      port_arg = v;
    else if ((m = match_opt(argc, argv, &i, "--port-file", &v)) != 0)
      port_file = v;
    else if ((m = match_opt(argc, argv, &i, "--ctx", &v)) != 0)
      ctx_arg = v;
    else if ((m = match_opt(argc, argv, &i, "--kv-tokens", &v)) != 0)
      kv_tok_arg = v;
    else if ((m = match_opt(argc, argv, &i, "--kv-gb", &v)) != 0)
      kv_gb_arg = v;
    else if ((m = match_opt(argc, argv, &i, "--max-body-mb", &v)) != 0)
      body_mb_arg = v;
    else if ((m = match_opt(argc, argv, &i, "--api-key", &v)) != 0)
      key_arg = v;
    else if ((m = match_opt(argc, argv, &i, "--keepalive-ms", &v)) != 0)
      ka_arg = v;
    else if ((m = match_opt(argc, argv, &i, "--allow-origin", &v)) != 0)
    {
      if (m > 0)
      {
        if (api.n_allow == API_ORIGINS_MAX || !server_valid_origin(v))
        {
          rc = die("--allow-origin: expected http(s)://host[:port] (no path, query, trailing '/', or '*'), 16 at most");
          goto cleanup;
        }
        api.allow[api.n_allow++] = v;
      }
    }
    else
    {
      char why[160];
      snprintf(why, sizeof why, "unknown flag %.64s (try --help)", a);
      rc = die(why);
      goto cleanup;
    }
    if (m < 0)
    {
      char why[128];
      snprintf(why, sizeof why, "%s requires a value", a);
      rc = die(why);
      goto cleanup;
    }
  }
  if (want_help)
  {
    fputs(kUsage, stdout), rc = 0;
    goto cleanup;
  }
  if (want_version)
  {
    printf("osmos %s\n", OSMOS_VERSION), rc = 0;
    goto cleanup;
  }
  if (want_tokenize)
  {
    rc = model_path ? tokenize(model_path) : die("usage: osmos-api --tokenize --model <first shard>");
    goto cleanup;
  }
  if (!cfg_path)
  {
    fputs(kUsage, stderr), rc = 1;
    goto cleanup;
  }
  const int port = port_arg ? parse_port(port_arg) : API_PORT;
  if (port < 0)
  {
    rc = die("--port takes an integer from 0 to 65535 (0 assigns a free port)");
    goto cleanup;
  }
  const char *env_key = !key_arg ? getenv("OSMOS_API_KEY") : NULL;
  const char *eff_key = key_arg ? key_arg : (env_key && env_key[0] ? env_key : NULL);
  if (eff_key)
  {
    const size_t kl = strlen(eff_key);
    /* (no edge whitespace: a header's value is read trimmed, so such a key could never match) */
    if (!kl || kl >= sizeof api.api_key || strpbrk(eff_key, "\r\n") || isspace((unsigned char)eff_key[0]) ||
        isspace((unsigned char)eff_key[kl - 1]))
    {
      rc = die("--api-key / OSMOS_API_KEY: non-empty string under 256 bytes, no newlines or edge whitespace");
      goto cleanup;
    }
    memcpy(api.api_key, eff_key, kl + 1);
  }
  unsetenv("OSMOS_API_KEY"); /* the key ours alone: not in osmos-serve's environment (nor its children's) */
  char err[OSMOS_ERR] = "", self[PATH_MAX], engine[PATH_MAX];
  const ssize_t sn = readlink("/proc/self/exe", self, sizeof self - 1);
  self[sn > 0 ? sn : 0] = 0;
  char *slash = strrchr(self, '/');
  snprintf(engine, sizeof engine, "%.*s/osmos-serve", slash ? (int)(slash - self) : 1, slash ? self : ".");
  const char *eng_bin = engine_arg ? engine_arg : engine;
  Config c;
  if (!config_read(cfg_path, &c, err))
  {
    rc = die(err);
    goto cleanup;
  }
  api.fill_orphans = c.fill_orphans;
  api.temperature = c.temperature, api.top_p = c.top_p, api.top_k = c.top_k;
  api.parallel = c.parallel;
  api.started = (long long)time(NULL);
  reply_make_boot_tag(api.boot_tag);
  if (ctx_arg)
  {
    const unsigned ctx = ctx_of(ctx_arg);
    if (!ctx)
    {
      rc = die("--ctx takes a length from 4096 to 1048576: N, Nk or Nm (524288, 512k, 1m)");
      goto cleanup;
    }
    fprintf(stderr, "osmos-api: context %u (--ctx; the pack's %u)\n", ctx, c.max_context);
    c.max_context = ctx;
  }
  if (kv_tok_arg && kv_gb_arg)
  {
    rc = die("--kv-tokens and --kv-gb cannot both be given");
    goto cleanup;
  }
  if (kv_tok_arg)
  {
    uint32_t kv = 0;
    if (!kv_tokens_parse(kv_tok_arg, &kv))
    {
      rc = die("--kv-tokens takes auto or a token count from 512 to 4294967295: N, Nk or Nm");
      goto cleanup;
    }
    c.kv_tokens = kv, c.kv_gb = 0;
  }
  if (kv_gb_arg)
  {
    char *end = NULL;
    const double gb = strtod(kv_gb_arg, &end);
    if (end == kv_gb_arg || *end || !(gb > 0) || gb > 1e6)
    {
      rc = die("--kv-gb takes a positive number of GiB");
      goto cleanup;
    }
    c.kv_gb = gb, c.kv_tokens = 0;
  }
  if (body_mb_arg)
  {
    char *e = NULL;
    errno = 0;
    const long mb = strtol(body_mb_arg, &e, 10);
    if (errno || e == body_mb_arg || *e || mb < 1 || mb > (long)(API_BODY_MAX_CAP >> 20))
    {
      rc = die("--max-body-mb takes an integer from 1 to 128");
      goto cleanup;
    }
    c.max_body_mb = (unsigned)mb;
  }
  api.body_max = c.max_body_mb ? ((size_t)c.max_body_mb << 20) : API_BODY_MAX;
  api.tree_max = api_tree_budget(api.body_max);
  if (ka_arg)
  {
    char *e = NULL;
    errno = 0;
    const long v = strtol(ka_arg, &e, 10);
    if (errno || e == ka_arg || *e || v < 100 || v > 600000)
    {
      rc = die("--keepalive-ms: a whole number of milliseconds, 100 to 600000");
      goto cleanup;
    }
    api.keepalive_ms = (uint32_t)v;
  }
  if (c.served_name[0])
    snprintf(api.model, sizeof api.model, "%s", c.served_name);
  else
    snprintf(api.model, sizeof api.model, "osmos-%s", c.pack);
  api.ignore = c.ignore;
  snprintf(api.pack, sizeof api.pack, "%s", c.pack);
  if (c.recur[0])
  {
    size_t n = strlen(c.recur);
    while (n > 1 && c.recur[n - 1] == '/')
      n--;
    size_t at = n;
    while (at && c.recur[at - 1] != '/')
      at--;
    snprintf(api.recur, sizeof api.recur, "%.*s", (int)(n - at), c.recur + at);
    api.recur_passes = c.recur_passes, api.recur_prompt_split = c.recur_prompt_split;
  }
  osmos_clear(err);
  Gguf *g = gguf_header(c.model, err);
  const char *arch = gguf_arch(g);
  const GgufKv *tmpl = g ? gguf_kv(g, "tokenizer.chat_template") : NULL;
  const GgufKv *pre = g ? gguf_kv(g, "tokenizer.ggml.pre") : NULL;
  api.d = arch ? dialect_resolve(arch, pre && pre->type == GGUF_STRING ? pre->v.s : NULL,
                                 tmpl && tmpl->type == GGUF_STRING ? tmpl->v.s : NULL, &api.dialect_store)
               : NULL;
  api.tok = g && api.d ? tokenizer_create(g, err) : NULL;
  api.preserve_set = c.preserve_set;
  api.preserve_thinking = c.preserve_set ? c.preserve_thinking : (api.d && api.d->preserves);
  if (g && !api.d)
    snprintf(err, sizeof err,
             "the model: no chat dialect for its architecture %.64s "
             "(deepseek41, qwen4exp, lfm3, minicpm5_moe, inkling2, inkling2_loop, hy_v4_flash)",
             arch ? arch : "(none)");
  gguf_destroy(g);
  if (!api.tok)
  {
    rc = die(err);
    goto cleanup;
  }
  api.eos = tokenizer_find(api.tok, api.d->eos);
  if (api.eos < 0)
  {
    snprintf(err, sizeof err, "the tokenizer has no %s", api.d->eos);
    rc = die(err);
    goto cleanup;
  }
  if (!vision_of(&api, &c, !want_check, err))
  {
    rc = die(err);
    goto cleanup;
  }
  osmos_clear(err);
  char *args[CONFIG_ARGS_MAX];
  if (!config_argv(&c, eng_bin, api.eos, api.d->answer_after, args, err))
  {
    rc = die(err);
    goto cleanup;
  }
  if (access(eng_bin, X_OK) != 0)
  {
    snprintf(err, sizeof err, "engine binary '%.128s' is not executable (%.64s; pass --engine <path>)", eng_bin,
             strerror(errno));
    rc = die(err);
    goto cleanup;
  }
  if (want_check)
  {
    printf("ok: model=%s pack=%s dialect=%s ctx=%u parallel=%u max_body_mb=%zu vision=%s recur=%s engine=%s\n",
           api.model, api.pack, api.d->arch, c.max_context, c.parallel, api.body_max >> 20,
           api.vision.on ? "on" : "off", api.recur[0] ? api.recur : "off", eng_bin);
    rc = 0;
    goto cleanup;
  }
  api_models_read(&api, c.model, c.engram, c.overlay);
  int wp[2] = {-1, -1};
  if (pipe2(wp, O_NONBLOCK | O_CLOEXEC) != 0)
  {
    snprintf(err, sizeof err, "wakeup pipe: %s", strerror(errno));
    rc = die(err);
    goto cleanup;
  }
  api.wake_rfd = wp[0], api.wake_wfd = wp[1];
  api.max_conns = c.parallel > 1 ? (int)c.parallel + 16 : API_CONNS;
  if (api.max_conns > API_CONNS_MAX)
    api.max_conns = API_CONNS_MAX;
  osmos_clear(err);
  lfd = server_listen(host, port, api.max_conns, &api.port_bound, &api.loopback, api.host_bound, err);
  if (lfd < 0)
  {
    rc = die(err);
    goto cleanup;
  }
  if (port_file && !write_port_file(port_file, api.port_bound, err))
  {
    rc = die(err);
    goto cleanup;
  }
  port_written = port_file != NULL;
  osmos_clear(err);
  if (!engine_start(&api.engine, args, c.drafter[0] != 0, api.wake_wfd, err))
  {
    rc = die(err);
    goto cleanup;
  }
  engine_up = true;
  fprintf(stderr,
          "osmos-api: http://%s:%d | model=%s pack=%s dialect=%s ctx=%u parallel=%u max_body=%zuMiB%s%s (the engine loading)\n",
          api.host_bound, api.port_bound, api.model, api.pack, api.d->arch, c.max_context, c.parallel,
          api.body_max >> 20, api.vision.on ? " vision=on" : "", api.api_key[0] ? " auth=bearer" : "");
  if (!api.loopback && !api.api_key[0])
    fprintf(stderr,
            "osmos-api: WARNING: listening on non-loopback address %s without --api-key (unauthenticated access)\n",
            api.host_bound);
  rc = server_run(&api, lfd);
  lfd = -1; /* closed by server_run */

cleanup:
  if (port_written) /* (gone with the server: never a port no one listens on) */
    (void)unlink(port_file);
  if (lfd >= 0)
    close(lfd);
  if (engine_up)
    engine_destroy(&api.engine);
  api_vision_cleanup(&api.vision);
  if (api.tok)
    tokenizer_destroy(api.tok);
  if (api.wake_rfd >= 0)
    close(api.wake_rfd);
  if (api.wake_wfd >= 0)
    close(api.wake_wfd);
  pthread_mutex_destroy(&api.seen_mu);
  pthread_mutex_destroy(&api.ignore_log.mu);
  pthread_mutex_destroy(&api.conn_mu);
  pthread_cond_destroy(&api.conn_cv);
  return rc;
}
