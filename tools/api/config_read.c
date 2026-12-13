/* osmos.json reader & validator (config.h): strict unique-key JSON, NUL-free strings, k/m suffixes, directory
   auto-resolution (<dir>/osmos.json), relative path resolution, and upfront option validation */
#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "config.h"
#include "osmos/err.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/recur/spec.h"
#include "osmos/run/engine.h"
#include "request.h"

#define CONFIG_MAX (1u << 20)
#define CONFIG_GIB_MAX 1e6

static bool fail(char *err, const char *what, const char *key)
{
  osmos_fail(err, "osmos.json: %s%s%s", key ? key : "", key ? ": " : "", what);
  return false;
}

static bool str_val(const Json *v, char *out, size_t cap, const char *key, char *err)
{
  if (v->type != JSON_STRING || !v->len || v->len >= cap || json_has_nul(v))
    return fail(err, "a non-empty string without NUL bytes", key);
  memcpy(out, v->s, v->len + 1);
  return true;
}

static bool resolve_path(const char *cfg_dir, char *out, size_t cap, bool is_drafter, const char *key, char *err)
{
  if (!out[0] || out[0] == '/' || !cfg_dir[0] || !strcmp(cfg_dir, "."))
    return true;
  if (is_drafter && !strcmp(out, "inline"))
    return true;
  char joined[PATH_MAX];
  const int w = snprintf(joined, sizeof joined, "%s/%s", cfg_dir, out);
  if (w <= 0 || (size_t)w >= cap)
    return fail(err, "resolved path too long", key);
  if (access(joined, F_OK) == 0 || !strncmp(out, "./", 2) || !strncmp(out, "../", 3) || access(out, F_OK) != 0)
    memcpy(out, joined, (size_t)w + 1);
  return true;
}

static bool path_val(const Json *v, const char *cfg_dir, char *out, size_t cap, bool is_drafter, const char *key,
                     char *err)
{
  if (!str_val(v, out, cap, key, err))
    return false;
  return resolve_path(cfg_dir, out, cap, is_drafter, key, err);
}

static bool num_val(const Json *v, double *out, const char *key, char *err)
{
  if (v->type != JSON_INT && v->type != JSON_FLOAT)
    return fail(err, "a number", key);
  *out = v->type == JSON_INT ? strtod(v->s, NULL) : v->f;
  if (!isfinite(*out) || *out <= 0)
    return fail(err, "a positive number", key);
  return true;
}

/* integer or string with explicit k/m suffix (e.g. "64k", "1m"); bare numeric strings like "4096" remain refused */
static bool scaled_u32(const Json *v, unsigned long long lo, unsigned long long hi, unsigned *out, const char *key,
                       const char *msg, char *err)
{
  unsigned long long n = 0;
  if (v->type == JSON_INT)
  {
    if (v->s[0] == '-')
      return fail(err, msg, key);
    errno = 0;
    char *end = NULL;
    n = strtoull(v->s, &end, 10);
    if (errno || end == v->s || *end)
      return fail(err, msg, key);
  }
  else if (v->type == JSON_STRING && v->len >= 2 && !json_has_nul(v) && v->s[0] >= '0' && v->s[0] <= '9')
  {
    errno = 0;
    char *end = NULL;
    const unsigned long long base = strtoull(v->s, &end, 10);
    const unsigned long long mul = (*end == 'k' || *end == 'K') && !end[1]   ? 1024ull
                                   : (*end == 'm' || *end == 'M') && !end[1] ? 1048576ull
                                                                             : 0ull;
    if (errno || end == v->s || !mul || base > hi / mul)
      return fail(err, msg, key);
    n = base * mul;
  }
  else
    return fail(err, msg, key);
  if (n < lo || n > hi)
    return fail(err, msg, key);
  *out = (unsigned)n;
  return true;
}

static bool key_has_nul(const Json *obj, size_t i, char *err)
{
  if (memchr(obj->key[i], '\0', obj->klen[i]))
    return fail(err, "a setting name holds a NUL byte", NULL), true;
  return false;
}

static bool slots_cfg(Config *c, const char *cfg_dir, const Json *v, char *err)
{
  if (v->type != JSON_OBJECT)
    return fail(err, "an object (keep, dir, cap, gb, ram_gb, min, days)", "slots");
  for (size_t i = 0; i < v->n; i++)
  {
    if (key_has_nul(v, i, err))
      return false;
    const char *k = v->key[i];
    const Json *x = v->item[i];
    double d = 0;
    if (!strcmp(k, "keep"))
    {
      if (x->type != JSON_TRUE && x->type != JSON_FALSE)
        return fail(err, "true or false", "slots.keep");
      c->slots_off = x->type == JSON_FALSE;
      continue;
    }
    if (!strcmp(k, "dir"))
    {
      if (!path_val(x, cfg_dir, c->slot_dir, sizeof c->slot_dir, false, "slots.dir", err))
        return false;
      continue;
    }
    double *at = !strcmp(k, "cap")     ? &c->slot_cap
                 : !strcmp(k, "gb")    ? &c->slot_gb
                 : !strcmp(k, "ram_gb") ? &c->slot_ram_gb
                 : !strcmp(k, "min")   ? &c->slot_min
                 : !strcmp(k, "days")  ? &c->slot_days
                                       : NULL;
    char name[48];
    snprintf(name, sizeof name, "slots.%.32s", k);
    if (!at)
      return fail(err, "a key slots does not take (keep, dir, cap, gb, ram_gb, min, days)", name);
    const bool count = !strcmp(k, "cap") || !strcmp(k, "min");
    const bool zero_ok = !strcmp(k, "ram_gb") || !strcmp(k, "days");
    const double lo = !strcmp(k, "gb") ? 0.001 : zero_ok ? 0.0 : 1.0;
    const double hi = !strcmp(k, "min") ? 1e9 : !strcmp(k, "days") ? 1e5 : 1e6;
    if (zero_ok)
    {
      if (x->type != JSON_INT && x->type != JSON_FLOAT)
        return fail(err, "a number, 0 or more", name);
      d = x->type == JSON_INT ? strtod(x->s, NULL) : x->f;
      if (!isfinite(d) || !(d >= lo) || d > hi)
        return fail(err, "a number in range", name);
      if (!strcmp(k, "ram_gb"))
        c->slot_ram_gb_set = true;
      else
        c->slot_days_set = true;
    }
    else if ((count && x->type != JSON_INT) || !num_val(x, &d, name, err) || !(d >= lo) || d > hi)
      return fail(err, count ? "a whole count in range" : "a number in range", name);
    *at = d;
  }
  return true;
}

static bool recur_cfg(Config *c, const char *cfg_dir, const Json *v, char *err)
{
  if (v->type != JSON_OBJECT)
    return fail(err, "an object (path, passes, cd, cd_ref, prompt_split)", "recur");
  for (size_t i = 0; i < v->n; i++)
  {
    if (key_has_nul(v, i, err))
      return false;
    const char *k = v->key[i];
    const Json *x = v->item[i];
    char name[48];
    snprintf(name, sizeof name, "recur.%.32s", k);
    if (!strcmp(k, "path"))
    {
      if (!path_val(x, cfg_dir, c->recur, sizeof c->recur, false, "recur.path", err))
        return false;
    }
    else if (!strcmp(k, "passes"))
    {
      const long p = x->type == JSON_INT && x->s[0] != '-' && x->len <= 9 ? atol(x->s) : 0;
      if (p < 1 || p > RECUR_PASSES_MAX)
        return fail(err, "a whole count of the core's passes, 1 to 8", "recur.passes");
      c->recur_passes = (unsigned)p;
    }
    else if (!strcmp(k, "cd"))
    {
      if (x->type != JSON_INT && x->type != JSON_FLOAT)
        return fail(err, "a number (LoopCD-Hidden's omega; 0 off)", "recur.cd");
      c->recur_cd = x->type == JSON_INT ? strtod(x->s, NULL) : x->f;
      if (!isfinite(c->recur_cd) || fabs(c->recur_cd) > (double)FLT_MAX)
        return fail(err, "a finite number (LoopCD-Hidden's omega; 0 off)", "recur.cd");
    }
    else if (!strcmp(k, "cd_ref"))
    {
      if (x->type != JSON_STRING || (!json_eq(x->s, x->len, "prev") && !json_eq(x->s, x->len, "first")))
        return fail(err, "\"prev\" or \"first\"", "recur.cd_ref");
      c->recur_cd_first = json_eq(x->s, x->len, "first");
    }
    else if (!strcmp(k, "prompt_split"))
    {
      if (x->type != JSON_TRUE && x->type != JSON_FALSE)
        return fail(err, "true or false (Prompt-Split: Loop4-HC's)", "recur.prompt_split");
      c->recur_prompt_split = x->type == JSON_TRUE;
    }
    else
      return fail(err, "a key recur does not take (path, passes, cd, cd_ref, prompt_split)", name);
  }
  return c->recur[0] && c->recur_passes ? true : fail(err, "path and passes are needed", "recur");
}

static bool served_name_cfg(Config *c, const Json *v, char *err)
{
  if (v->type != JSON_STRING || !v->len || v->len >= sizeof c->served_name || json_has_nul(v))
    return fail(err, "a model id (1 to 127 characters)", "served_name");
  for (size_t i = 0; i < v->len; i++)
    if (v->s[i] <= ' ' || v->s[i] > '~' || v->s[i] == '"' || v->s[i] == '\\')
      return fail(err, "a model id of printable ASCII, no space, quote or backslash", "served_name");
  memcpy(c->served_name, v->s, v->len + 1);
  return true;
}

static bool ignore_fields_cfg(Config *c, const Json *v, char *err)
{
  if (v->type != JSON_ARRAY || !v->n || v->n > API_IGNORE_MAX)
    return fail(err, "a list of 1 to 32 request field names, or [\"*\"] (every field osmos-api does not know)",
                "ignore_fields");
  memset(&c->ignore, 0, sizeof c->ignore);
  for (size_t i = 0; i < v->n; i++)
  {
    const Json *x = v->item[i];
    if (x->type != JSON_STRING || !x->len || x->len >= API_IGNORE_NAME || json_has_nul(x))
      return fail(err, "each a field name (1 to 63 characters) or \"*\"", "ignore_fields");
    if (x->len == 1 && x->s[0] == '*')
    {
      c->ignore.any = true;
      continue;
    }
    for (size_t k = 0; k < x->len; k++)
    {
      const char ch = x->s[k];
      if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_' ||
            ch == '-' || ch == '.'))
        return fail(err, "each a field name of letters, digits, '_', '-' or '.', or \"*\"", "ignore_fields");
    }
    if (request_field_known(x->s))
      return fail(err, "a known field osmos-api handles (cannot be ignored by name)", "ignore_fields");
    memcpy(c->ignore.name[c->ignore.n++], x->s, x->len + 1);
  }
  return true;
}

static bool vision_cfg(Config *c, const char *cfg_dir, const Json *v, char *err)
{
  if (v->type != JSON_OBJECT)
    return fail(err, "an object (mmproj or rows, tokens, max_images, max_bytes, max_pixels, fetch_urls)", "vision");
  for (size_t i = 0; i < v->n; i++)
  {
    if (key_has_nul(v, i, err))
      return false;
    const char *k = v->key[i];
    const Json *x = v->item[i];
    char name[48];
    snprintf(name, sizeof name, "vision.%.32s", k);
    if (!strcmp(k, "rows"))
    {
      if (!path_val(x, cfg_dir, c->vision_rows, sizeof c->vision_rows, false, name, err))
        return false;
      continue;
    }
    if (!strcmp(k, "mmproj"))
    {
      if (!path_val(x, cfg_dir, c->vision_mmproj, sizeof c->vision_mmproj, false, name, err))
        return false;
      continue;
    }
    if (!strcmp(k, "tokens"))
    {
      double t = 0;
      if (x->type != JSON_INT || !num_val(x, &t, name, err) || t < 64 || t > 16384)
        return fail(err, "an image's merged rows at most, 64 to 16384", name);
      c->vision_tokens = (unsigned)t;
      continue;
    }
    if (!strcmp(k, "fetch_urls"))
    {
      if (x->type != JSON_FALSE)
        return fail(err, "false (image URLs are not fetched here: send data: URLs)", name);
      continue;
    }
    double *at = !strcmp(k, "max_images")  ? &c->vision_max_images
                 : !strcmp(k, "max_bytes") ? &c->vision_max_bytes
                 : !strcmp(k, "max_pixels") ? &c->vision_max_pixels
                                           : NULL;
    if (!at)
      return fail(err, "a key vision does not take (mmproj, rows, tokens, max_images, max_bytes, max_pixels, fetch_urls)",
                  name);
    if (x->type != JSON_INT || !num_val(x, at, name, err) || *at > 1e12)
      return fail(err, "a whole count above 0", name);
  }
  if (!c->vision_rows[0] == !c->vision_mmproj[0])
    return fail(err, "one image source: mmproj (the model's projector, encoded here) or rows (an encoder's rows by "
                     "each image's hash)", "vision");
  if (c->vision_tokens && !c->vision_mmproj[0])
    return fail(err, "the encoder's (mmproj): rows kept come at their own size", "vision.tokens");
  return true;
}

static bool bool_field(const Json *v, bool *out, bool invert, const char *k, char *err)
{
  if (v->type != JSON_TRUE && v->type != JSON_FALSE)
    return fail(err, "true or false", k);
  *out = invert ? (v->type == JSON_FALSE) : (v->type == JSON_TRUE);
  return true;
}

static bool field(Config *c, const char *cfg_dir, const char *k, const Json *v, char *err)
{
  double x = 0;
  if (!strcmp(k, "pack"))
    return str_val(v, c->pack, sizeof c->pack, k, err);
  if (!strcmp(k, "served_name"))
    return served_name_cfg(c, v, err);
  if (!strcmp(k, "ignore_fields"))
    return ignore_fields_cfg(c, v, err);
  if (!strcmp(k, "title"))
    return (v->type == JSON_STRING && !json_has_nul(v)) || fail(err, "a string", k);
  if (!strcmp(k, "model"))
    return path_val(v, cfg_dir, c->model, sizeof c->model, false, k, err);
  if (!strcmp(k, "engram"))
    return path_val(v, cfg_dir, c->engram, sizeof c->engram, false, k, err);
  if (!strcmp(k, "picks"))
    return path_val(v, cfg_dir, c->picks, sizeof c->picks, false, k, err);
  if (!strcmp(k, "drafter"))
    return path_val(v, cfg_dir, c->drafter, sizeof c->drafter, true, k, err);
  if (!strcmp(k, "drafter_feature")) /* (a DFlash2 drafter's feature where its file records none) */
    return v->type == JSON_STRING && (json_eq(v->s, v->len, "mean") || json_eq(v->s, v->len, "hc_mixed"))
               ? str_val(v, c->drafter_feature, sizeof c->drafter_feature, k, err)
               : fail(err, "mean or hc_mixed", k);
  if (!strcmp(k, "overlay"))
    return path_val(v, cfg_dir, c->overlay, sizeof c->overlay, false, k, err);
  if (!strcmp(k, "lsa"))
    return path_val(v, cfg_dir, c->lsa, sizeof c->lsa, false, k, err);
  if (!strcmp(k, "npu"))
    return path_val(v, cfg_dir, c->npu, sizeof c->npu, false, k, err);
  if (!strcmp(k, "budget_gib"))
    return num_val(v, &c->budget_gib, k, err) && (c->budget_gib <= CONFIG_GIB_MAX || fail(err, "a positive number of GiB", k));
  if (!strcmp(k, "drafted_budget_gib"))
    return num_val(v, &c->drafted_budget_gib, k, err) &&
           (c->drafted_budget_gib <= CONFIG_GIB_MAX || fail(err, "a positive number of GiB", k));
  if (!strcmp(k, "fill_gib"))
  {
    if (v->type != JSON_INT && v->type != JSON_FLOAT)
      return fail(err, "a number of GiB, 0 or more", k);
    c->fill_gib = v->type == JSON_INT ? strtod(v->s, NULL) : v->f, c->fill_set = true;
    return (isfinite(c->fill_gib) && c->fill_gib >= 0 && c->fill_gib <= CONFIG_GIB_MAX) ||
           fail(err, "a number of GiB, 0 or more", k);
  }
  if (!strcmp(k, "preserve_thinking"))
    return bool_field(v, &c->preserve_thinking, false, k, err) && (c->preserve_set = true);
  if (!strcmp(k, "fill_orphans"))
    return bool_field(v, &c->fill_orphans, false, k, err);
  if (!strcmp(k, "no_guess"))
    return bool_field(v, &c->no_guess, false, k, err);
  if (!strcmp(k, "stream_ngram"))
    return bool_field(v, &c->stream_ngram, false, k, err);
  if (!strcmp(k, "kv_q8"))
    return bool_field(v, &c->kv_q8, false, k, err);
  if (!strcmp(k, "int8"))
    return bool_field(v, &c->no_int8, true, k, err);
  if (!strcmp(k, "draft_depth"))
    return bool_field(v, &c->no_draft_depth, true, k, err);
  if (!strcmp(k, "stats"))
    return bool_field(v, &c->stats, false, k, err);
  if (!strcmp(k, "profile"))
    return bool_field(v, &c->profile, false, k, err);
  if (!strcmp(k, "npu_share"))
    return (v->type == JSON_INT || v->type == JSON_FLOAT) &&
                   (c->npu_share = v->type == JSON_INT ? strtod(v->s, NULL) : v->f) > 0 && isfinite(c->npu_share) &&
                   c->npu_share < 1
               ? true
               : fail(err, "a share between 0 and 1", k);
  if (!strcmp(k, "temperature"))
    return (v->type == JSON_INT || v->type == JSON_FLOAT) &&
                   isfinite(c->temperature = v->type == JSON_INT ? strtod(v->s, NULL) : v->f) && c->temperature >= 0 &&
                   c->temperature <= 100 && (c->temperature == 0 || c->temperature >= (double)FLT_MIN)
               ? true
               : fail(err, "0 (greedy) or a positive float (>= 1.2e-38, <= 100)", k);
  if (!strcmp(k, "top_p"))
    return (v->type == JSON_INT || v->type == JSON_FLOAT) &&
                   isfinite(c->top_p = v->type == JSON_INT ? strtod(v->s, NULL) : v->f) &&
                   c->top_p >= (double)FLT_MIN && c->top_p <= 1
               ? true
               : fail(err, "a float above 0 (>= 1.2e-38), 1 at most", k);
  if (!strcmp(k, "top_k"))
    return v->type == JSON_INT && v->s[0] != '-' && v->len <= 9 ? (c->top_k = (unsigned)atol(v->s), true)
                                                                : fail(err, "an integer, 0 (every token) or more", k);
  if (!strcmp(k, "keep"))
    return v->type == JSON_INT && v->s[0] != '-' && v->s[0] != '0' && v->len <= 9
               ? (snprintf(c->keep, sizeof c->keep, "%s", v->s), true)
               : fail(err, "a whole count of experts a layer, 1 or more", k);
  if (!strcmp(k, "slots"))
    return slots_cfg(c, cfg_dir, v, err);
  if (!strcmp(k, "recur"))
    return recur_cfg(c, cfg_dir, v, err);
  if (!strcmp(k, "vision"))
    return vision_cfg(c, cfg_dir, v, err);
  if (!strcmp(k, "rope_stages"))
    return str_val(v, c->rope_stages, sizeof c->rope_stages, k, err);
  if (!strcmp(k, "kv_gb"))
    return num_val(v, &c->kv_gb, k, err) && (c->kv_gb <= CONFIG_GIB_MAX || fail(err, "a positive number of GiB", k));
  if (!strcmp(k, "kv_tokens"))
    return scaled_u32(v, KV_PAGE_TOKENS, UINT32_MAX, &c->kv_tokens, k,
                      "an integer (or Nk/Nm string) from 512 (one KV page) to 4294967295", err);
  if (!strcmp(k, "max_context"))
    return scaled_u32(v, 1, 10000000ull, &c->max_context, k, "a positive integer (or Nk/Nm string)", err);
  if (!strcmp(k, "max_body_mb"))
  {
    const long mb = v->type == JSON_INT && v->s[0] != '-' && v->len <= 9 ? atol(v->s) : 0;
    if (mb < 1 || mb > (long)(API_BODY_MAX_CAP >> 20))
      return fail(err, "an integer MiB cap from 1 to 128", k);
    c->max_body_mb = (unsigned)mb;
    return true;
  }
  if (!strcmp(k, "parallel") || !strcmp(k, "max_tokens"))
  {
    if (v->type != JSON_INT || !num_val(v, &x, k, err) || x > 1e7)
      return fail(err, "a positive integer", k);
    if (!strcmp(k, "parallel") && (x < 1 || x > OSMOS_MAX_LANES))
      return fail(err, "1 to 64 (osmos-serve's lanes at most)", k);
    *(!strcmp(k, "parallel") ? &c->parallel : &c->max_tokens) = (unsigned)x;
    return true;
  }
  return fail(err, "not a setting osmos-api knows", k);
}

bool config_read(const char *path, Config *c, char err[OSMOS_ERR])
{
  memset(c, 0, sizeof *c);
  c->parallel = 1, c->top_p = 1;
  char resolved[PATH_MAX], cfg_dir[PATH_MAX] = "";
  struct stat st;
  if (stat(path, &st) == 0 && S_ISDIR(st.st_mode))
  {
    size_t plen = strlen(path);
    while (plen > 1 && path[plen - 1] == '/')
      plen--;
    if (snprintf(resolved, sizeof resolved, "%.*s/osmos.json", (int)plen, path) >= (int)sizeof resolved)
      return osmos_fail(err, "%s: path too long", path);
    snprintf(cfg_dir, sizeof cfg_dir, "%.*s", (int)plen, path);
  }
  else
  {
    if (snprintf(resolved, sizeof resolved, "%s", path) >= (int)sizeof resolved)
      return osmos_fail(err, "%s: path too long", path);
    const char *sl = strrchr(resolved, '/');
    if (sl)
      snprintf(cfg_dir, sizeof cfg_dir, "%.*s", sl == resolved ? 1 : (int)(sl - resolved), resolved);
  }
  FILE *f = fopen(resolved, "rb");
  if (!f)
    return osmos_fail(err, "%s: %s", resolved, strerror(errno));
  char *text = malloc(CONFIG_MAX);
  if (!text)
    return fclose(f), osmos_fail(err, "%s: out of memory", resolved);
  const size_t n = fread(text, 1, CONFIG_MAX, f);
  const int rerr = ferror(f) ? errno : 0;
  fclose(f);
  if (rerr)
    return free(text), osmos_fail(err, "%s: read failed: %s", resolved, strerror(rerr));
  if (n == CONFIG_MAX)
    return free(text), osmos_fail(err, "%s: file too large (over %u bytes)", resolved, CONFIG_MAX);
  if (!n)
    return free(text), osmos_fail(err, "%s: empty file", resolved);
  char jerr[OSMOS_ERR] = "";
  Json *j = json_parse_unique(text, n, jerr);
  free(text);
  if (!j || j->type != JSON_OBJECT)
    return json_free(j), osmos_fail(err, "%s: %s", resolved, !j && jerr[0] ? jerr : "not a JSON object");
  bool ok = true;
  for (size_t i = 0; ok && i < j->n; i++)
    ok = !key_has_nul(j, i, err) && field(c, cfg_dir, j->key[i], j->item[i], err);
  json_free(j);
  if (ok && (!c->pack[0] || !c->model[0] || !c->max_context))
    return fail(err, "pack, model and max_context are needed", NULL);
  if (ok && c->npu_share > 0 && !c->npu[0])
    return fail(err, "is nothing without npu (its kernels' directory)", "npu_share");
  if (ok && c->keep[0] && !c->picks[0])
    return fail(err, "needs picks (experts are ranked by picks)", "keep");
  if (ok && c->drafter_feature[0] && (!c->drafter[0] || !strcmp(c->drafter, "inline")))
    return fail(err, "needs a drafter file (a DFlash2 drafter's taps)", "drafter_feature");
  if (ok && c->kv_tokens && c->kv_gb > 0)
    return fail(err, "cannot both be set with kv_gb", "kv_tokens");
  return ok;
}
