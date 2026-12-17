#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "osmos/err.h"
#include "osmos/model/dspark.h"
#include "osmos/model/qtype.h"
#include "osmos/text/json.h"

/* dspark.json's keys: "tensors": [[name, type, offset, bytes, [dims ...]], ...] and, if present,
   "target_layers": [layer, ...] - parsed through json.c with duplicate/overlap/block-alignment checks */

#define DSPARK_JSON_MAX (16u << 20)    /* 16 MiB cap on dspark.json metadata */
#define DSPARK_AST_BUDGET (64u << 20)  /* 64 MiB cap on parsed JSON AST allocations */

static bool uint_of(const Json *j, uint64_t *v)
{
  if (!j || j->type != JSON_INT || !j->s || j->s[0] == '-' || j->len == 0)
    return false;
  char *end = NULL;
  errno = 0;
  *v = strtoull(j->s, &end, 10);
  return errno == 0 && end == j->s + j->len;
}

static bool entry(const Json *row, DsparkTensor *t, uint64_t file_bytes, char *err)
{
  if (!row || row->type != JSON_ARRAY || row->n != 5)
    return osmos_fail(err, "dspark.json: a tensor entry it cannot read");
  const Json *jn = row->item[0], *jt = row->item[1], *jd = row->item[4];
  if (jn->type != JSON_STRING || jn->len == 0 || jn->len >= sizeof t->name || strlen(jn->s) != jn->len ||
      jt->type != JSON_STRING || jt->len == 0 || strlen(jt->s) != jt->len ||
      !uint_of(row->item[2], &t->offset) || !uint_of(row->item[3], &t->bytes) || jd->type != JSON_ARRAY)
    return osmos_fail(err, "dspark.json: a tensor entry it cannot read");
  memcpy(t->name, jn->s, jn->len + 1);
  const QTypeInfo *qt = qtype_named(jt->s);
  if (!qt || !(qt->paths & QTYPE_FILE) || qt->id >= 0x100u)
    return osmos_fail(err, "dspark.json: a tensor of a type it does not know");
  t->type = qt->id;
  if (jd->n < 1 || jd->n > DSPARK_MAX_DIMS)
    return osmos_fail(err, "dspark.json: a tensor's dims it cannot read");
  uint64_t values = 1;
  t->n_dims = (uint32_t)jd->n;
  for (size_t d = 0; d < jd->n; d++)
  {
    if (!uint_of(jd->item[d], &t->dims[d]))
      return osmos_fail(err, "dspark.json: a tensor's dims it cannot read");
    if (!t->dims[d] || values > UINT64_MAX / t->dims[d])
      return osmos_fail(err, "dspark.json: a tensor's dims of 0, or more values than 64 bits count");
    values *= t->dims[d];
  }
  const uint64_t per_block = qt->values, block_bytes = qt->bytes;
  if (t->dims[t->n_dims - 1] % per_block || values / per_block > UINT64_MAX / block_bytes ||
      values / per_block * block_bytes != t->bytes)
    return osmos_fail(err, "dspark.json: a tensor's bytes are not its type's for its dims");
  if (t->offset > file_bytes || t->bytes > file_bytes - t->offset)
    return osmos_fail(err, "dspark.json: a tensor past the end of dspark.bin");
  return true;
}

static bool targets(const Json *root, DsparkIndex *x, char *err)
{
  const Json *tl = json_get(root, "target_layers");
  if (!tl)
    return true;
  if (tl->type != JSON_ARRAY || tl->n == 0 || tl->n > DSPARK_MAX_TARGETS)
    return osmos_fail(err, "dspark.json: target_layers is not a non-empty list of ascending layers");
  for (size_t i = 0; i < tl->n; i++)
  {
    uint64_t v = 0;
    if (!uint_of(tl->item[i], &v) || v > UINT32_MAX || (x->n_targets && v <= x->targets[x->n_targets - 1]))
      return osmos_fail(err, "dspark.json: target_layers is not a list of ascending layers");
    x->targets[x->n_targets++] = (uint32_t)v;
  }
  return true;
}

static int cmp_dspark_name(const void *a, const void *b, void *arg)
{
  const DsparkTensor *t = arg;
  return strcmp(t[*(const uint32_t *)a].name, t[*(const uint32_t *)b].name);
}

static int cmp_dspark_off(const void *a, const void *b, void *arg)
{
  const DsparkTensor *t = arg;
  const uint64_t oa = t[*(const uint32_t *)a].offset, ob = t[*(const uint32_t *)b].offset;
  return (oa > ob) - (oa < ob);
}

static bool check_unique_disjoint(DsparkIndex *x, char *err)
{
  if (x->n < 2)
    return true;
  uint32_t *ord = malloc((size_t)x->n * sizeof *ord);
  if (!ord)
    return osmos_fail(err, "out of memory");
  for (uint32_t i = 0; i < x->n; i++)
    ord[i] = i;
  qsort_r(ord, x->n, sizeof *ord, cmp_dspark_off, x->t);
  for (uint32_t i = 1; i < x->n; i++)
  {
    const DsparkTensor *a = &x->t[ord[i - 1]], *b = &x->t[ord[i]];
    if (b->offset < a->offset + a->bytes)
      return free(ord), osmos_fail(err, "dspark.json: two tensors' bytes overlap");
  }
  qsort_r(ord, x->n, sizeof *ord, cmp_dspark_name, x->t);
  for (uint32_t i = 1; i < x->n; i++)
    if (strcmp(x->t[ord[i - 1]].name, x->t[ord[i]].name) == 0)
      return free(ord), osmos_fail(err, "dspark.json: duplicate tensor name");
  free(ord);
  return true;
}

DsparkIndex *dspark_index(const char *dir, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!dir)
    return osmos_fail(err, "no dspark directory"), NULL;
  char path[4096];
  struct stat st_bin, st_json;
  DsparkIndex *x = calloc(1, sizeof *x);
  char *text = NULL;
  Json *root = NULL;
  bool ok = x != NULL || osmos_fail(err, "out of memory");
  if (ok)
  {
    const int n = snprintf(path, sizeof path, "%s/dspark.bin", dir);
    ok = (n > 0 && (size_t)n < sizeof path && stat(path, &st_bin) == 0 && S_ISREG(st_bin.st_mode) &&
          st_bin.st_size >= 0 && (x->bin = strdup(path))) ||
         osmos_fail(err, "no dspark.bin");
  }
  size_t len = 0;
  if (ok)
  {
    const int n = snprintf(path, sizeof path, "%s/dspark.json", dir);
    FILE *f = n > 0 && (size_t)n < sizeof path ? fopen(path, "rb") : NULL;
    const bool regular = f && fstat(fileno(f), &st_json) == 0 && S_ISREG(st_json.st_mode) && st_json.st_size > 0 &&
                         (uint64_t)st_json.st_size <= DSPARK_JSON_MAX;
    len = regular ? (size_t)st_json.st_size : 0;
    ok = (regular && (text = malloc(len)) && fread(text, 1, len, f) == len && fgetc(f) == EOF && !ferror(f)) ||
         osmos_fail(err, "dspark.json could not be read");
    if (f)
      fclose(f);
  }
  if (ok)
  {
    char jerr[OSMOS_ERR] = "";
    root = json_parse_unique_within(text, len, DSPARK_AST_BUDGET, NULL, jerr);
    ok = (root && root->type == JSON_OBJECT) || osmos_fail(err, "dspark.json: %s", jerr[0] ? jerr : "not a JSON object");
  }
  free(text);
  ok = ok && targets(root, x, err);
  const Json *ts = ok ? json_get(root, "tensors") : NULL;
  if (ok && (!ts || ts->type != JSON_ARRAY))
    ok = osmos_fail(err, "dspark.json: tensors missing or not a list");
  if (ok && ts->n)
  {
    x->t = calloc(ts->n, sizeof *x->t);
    ok = x->t != NULL || osmos_fail(err, "out of memory");
    for (size_t i = 0; ok && i < ts->n; i++)
    {
      ok = entry(ts->item[i], &x->t[x->n], (uint64_t)st_bin.st_size, err);
      x->n += ok;
    }
  }
  json_free(root);
  ok = ok && check_unique_disjoint(x, err);
  if (!ok)
  {
    dspark_index_destroy(x);
    return NULL;
  }
  return x;
}

void dspark_index_destroy(DsparkIndex *x)
{
  if (!x)
    return;
  free(x->bin);
  free(x->t);
  free(x);
}

const DsparkTensor *dspark_tensor(const DsparkIndex *x, const char *name)
{
  for (uint32_t i = 0; x && name && i < x->n; i++)
    if (!strcmp(x->t[i].name, name))
      return &x->t[i];
  return NULL;
}
