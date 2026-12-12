/* prompt defusing, rendering, tokenization, prefix-cache mark, and FNV-1a prompt retry-ring (prompt.h):
   fail-closed defuse on tool call arguments OOM/budget error (A2), image hashes folded into prompt_hash_ids (A10) */
#define _GNU_SOURCE
#include <stdlib.h>
#include <string.h>

#include "osmos/err.h"
#include "osmos/model/fnv.h"
#include "prompt.h"

static Json *copy_json(const Json *j, bool *oom)
{
  if (!j)
    return NULL;
  size_t rem = SIZE_MAX;
  Json *c = json_clone_within(j, &rem, NULL);
  if (!c)
    *oom = true;
  return c;
}

static void collect_leaves(Json *item, bool output, JsonBuf *all, Json ***leaves, size_t *n, size_t *cap, bool *oom)
{
  if (!item || *oom)
    return;
  if (item->type == JSON_STRING)
  {
    if (*n == *cap)
    {
      const size_t nc = *cap ? *cap * 2 : 16;
      Json **p = realloc(*leaves, nc * sizeof *p);
      if (!p)
      {
        *oom = true;
        return;
      }
      *leaves = p, *cap = nc;
    }
    (*leaves)[(*n)++] = item;
    json_put(all, item->s, item->len);
    return;
  }
  if (item->type == JSON_OBJECT)
  {
    Json *out = output ? (Json *)json_get(item, "output") : NULL;
    if (out)
    {
      if (out->type == JSON_STRING)
        collect_leaves(out, false, all, leaves, n, cap, oom);
      else if (out->type == JSON_ARRAY)
        for (size_t i = 0; i < out->n; i++)
          collect_leaves(out->item[i], false, all, leaves, n, cap, oom);
      return;
    }
    Json *txt = (Json *)json_get(item, "text");
    if (txt && txt->type == JSON_STRING)
      collect_leaves(txt, false, all, leaves, n, cap, oom);
  }
}

static size_t count_leaves(const Json *item, bool output, bool join_str)
{
  if (!item)
    return 0;
  if (item->type == JSON_STRING)
    return join_str ? 1 : 0;
  if (item->type == JSON_OBJECT)
  {
    const Json *out = output ? json_get(item, "output") : NULL;
    if (out)
    {
      if (out->type == JSON_STRING)
        return 1;
      if (out->type == JSON_ARRAY)
      {
        size_t total = 0;
        for (size_t i = 0; i < out->n; i++)
          total += count_leaves(out->item[i], false, true);
        return total;
      }
      return 0;
    }
    const Json *txt = json_get(item, "text");
    return txt && txt->type == JSON_STRING ? 1 : 0;
  }
  return 0;
}

static bool has_output(const Json *arr)
{
  for (size_t i = 0; i < arr->n; i++)
    if (arr->item[i]->type == JSON_OBJECT && json_get(arr->item[i], "output"))
      return true;
  return false;
}

static size_t defuse_parts_as(Json *arr, bool output, const Tokenizer *t, bool *oom)
{
  JsonBuf all = {0};
  Json **leaves = NULL;
  size_t parts = 0, cap = 0, changed = 0;
  for (size_t i = 0; i < arr->n; i++)
    collect_leaves(arr->item[i], output, &all, &leaves, &parts, &cap, oom);
  if (all.oom || *oom)
    return free(all.p), free(leaves), *oom = true, (size_t)0;
  if (parts > 1)
  {
    changed = tokenizer_defuse(t, all.p, all.n);
    size_t at = 0;
    for (size_t i = 0; i < parts; i++)
      memcpy(leaves[i]->s, all.p + at, leaves[i]->len), at += leaves[i]->len;
  }
  free(all.p), free(leaves);
  return changed;
}

static size_t defuse_parts(Json *arr, const Tokenizer *t, bool *oom)
{
  const size_t changed = defuse_parts_as(arr, false, t, oom);
  return changed + (!*oom && has_output(arr) ? defuse_parts_as(arr, true, t, oom) : 0);
}

/* defuse strings & keys in place; A2: fail closed via oom/budget_fail if arguments parse hits OOM or budget */
static size_t defuse(Json *j, const Tokenizer *t, size_t budget, bool in_call, bool *oom, bool *budget_fail)
{
  size_t changed = j->type == JSON_STRING ? tokenizer_defuse(t, j->s, j->len) : 0;
  if (j->type == JSON_ARRAY)
    changed += defuse_parts(j, t, oom);
  for (size_t i = 0; !*oom && !*budget_fail && i < j->n; i++)
  {
    Json *v = j->item[i];
    if (in_call && j->key && json_eq(j->key[i], j->klen[i], "arguments") && v->type == JSON_STRING)
    {
      char jerr[OSMOS_ERR] = "";
      Json *o = NULL;
      for (int d = 0; d < 2 && (o ? o : v)->type == JSON_STRING; d++)
      {
        const Json *cur = o ? o : v;
        Json *next = json_parse_within(cur->s, cur->len, budget, NULL, jerr);
        if (!next)
        {
          if (strstr(jerr, "out of memory"))
            *oom = true;
          else if (strstr(jerr, "memory budget"))
            *budget_fail = true;
          break;
        }
        json_free(o), o = next;
      }
      if (*oom || *budget_fail)
        return json_free(o), changed;
      const size_t q = o && o->type == JSON_OBJECT ? defuse(o, t, budget, false, oom, budget_fail) : 0;
      if (q && !*oom && !*budget_fail)
        json_free(v), j->item[i] = v = o, o = NULL, changed += q;
      json_free(o);
      if (q)
        continue;
    }
    const bool child_call =
        j->type == JSON_ARRAY ? in_call
                              : (j->key && (json_eq(j->key[i], j->klen[i], "tool_calls") ||
                                            (in_call && json_eq(j->key[i], j->klen[i], "function"))));
    changed += defuse(v, t, budget, child_call, oom, budget_fail);
    if (j->key)
      changed += tokenizer_defuse(t, j->key[i], j->klen[i]);
  }
  return changed;
}

static bool needs_defuse(const Json *j, const Tokenizer *t, bool in_call, bool join_str)
{
  if (!j)
    return false;
  if (j->type == JSON_STRING)
    return tokenizer_has_special(t, j->s, j->len);
  if (j->type == JSON_ARRAY)
  {
    size_t parts = 0, as_output = 0;
    for (size_t i = 0; i < j->n; i++)
    {
      parts += count_leaves(j->item[i], false, join_str), as_output += count_leaves(j->item[i], true, join_str);
      if (parts > 1 || as_output > 1)
        return true;
    }
  }
  for (size_t i = 0; i < j->n; i++)
  {
    const Json *v = j->item[i];
    if (j->key && tokenizer_has_special(t, j->key[i], j->klen[i]))
      return true;
    if (in_call && j->key && json_eq(j->key[i], j->klen[i], "arguments") && v->type == JSON_STRING &&
        memchr(v->s, '\\', v->len))
      return true;
    const bool child_call =
        j->type == JSON_ARRAY ? in_call
                              : (j->key && (json_eq(j->key[i], j->klen[i], "tool_calls") ||
                                            (in_call && json_eq(j->key[i], j->klen[i], "function"))));
    const bool child_join = j->key && (json_eq(j->key[i], j->klen[i], "content") ||
                                       json_eq(j->key[i], j->klen[i], "output") ||
                                       json_eq(j->key[i], j->klen[i], "reasoning_content") ||
                                       json_eq(j->key[i], j->klen[i], "reasoning"));
    if (needs_defuse(v, t, child_call, child_join))
      return true;
  }
  return false;
}

int32_t *prompt_ids(Api *a, const Request *rq, size_t *n, bool *oom_out, char err[OSMOS_ERR])
{
  if (oom_out)
    *oom_out = false;
  char cerr[OSMOS_ERR] = "";
  JsonBuf text = {0}, shape = {0};
  if (!a->d->render(a->d, rq, &text, cerr))
  {
    if (oom_out && (text.oom || !strcmp(cerr, "out of memory")))
      *oom_out = true;
    return free(text.p), osmos_fail(err, "%s", cerr), NULL;
  }
  size_t changed = 0;
  bool oom = text.oom, budget_fail = false;
  const size_t budget = rq->tree_budget ? rq->tree_budget : API_TREE_MAX;
  if (!oom && (needs_defuse(rq->messages, a->tok, false, false) || needs_defuse(rq->tools, a->tok, false, false)))
  {
    Request sh = *rq;
    sh.messages = copy_json(rq->messages, &oom), sh.tools = copy_json(rq->tools, &oom);
    sh.branch = rq->messages;
    if (sh.messages && !oom && !budget_fail)
      changed += defuse(sh.messages, a->tok, budget, false, &oom, &budget_fail);
    if (sh.tools && !oom && !budget_fail)
      changed += defuse(sh.tools, a->tok, budget, false, &oom, &budget_fail);
    if (!oom && !budget_fail && changed && !a->d->render(a->d, &sh, &shape, cerr))
      oom = false, changed = 0, shape.oom = false, free(shape.p), shape.p = NULL, shape.n = (size_t)-1;
    json_free(sh.messages), json_free(sh.tools);
  }
  const bool is_oom = oom || (changed && shape.oom);
  const char *why = is_oom        ? "out of memory"
                    : budget_fail ? "tool_calls: a call's arguments: json: past its memory budget"
                    : shape.n == (size_t)-1 ? "the request's strings defused, its prompt refused"
                    : changed && shape.n != text.n
                        ? "the prompt's own special tokens could not be told from its strings' text"
                        : NULL;
  int32_t *ids = why ? NULL : malloc((text.n + 1) * sizeof *ids);
  const int64_t k = !ids ? -1 : changed ? tokenizer_encode_shaped(a->tok, text.p, shape.p, text.n, ids, text.n + 1)
                                        : tokenizer_encode(a->tok, text.p, text.n, true, ids, text.n + 1);
  free(text.p), free(shape.p);
  if (k < 0 || (size_t)k > text.n + 1)
  {
    const bool final_oom = is_oom || (!why && !ids);
    if (oom_out)
      *oom_out = final_oom;
    return free(ids),
           osmos_fail(err, "%s",
                      why    ? why
                      : ids  ? "the prompt's own special tokens could not be told from its strings' text"
                             : "out of memory"),
           NULL;
  }
  *n = (size_t)k;
  return ids;
}

unsigned prompt_next_mark(Api *a, const Request *rq, const int32_t *ids, size_t n)
{
  if (!a->d->drops || !a->d->drops(rq) || !rq->messages || rq->messages->type != JSON_ARRAY)
    return 0;
  const size_t mn = rq->messages->n;
  Json **items = malloc((mn + 1) * sizeof *items);
  if (!items)
    return 0;
  if (mn)
    memcpy(items, rq->messages->item, mn * sizeof *items);
  Json role_v = {.type = JSON_STRING, .s = (char *)"user", .len = 4};
  Json cont_v = {.type = JSON_STRING, .s = (char *)"next", .len = 4};
  char *keys[2] = {(char *)"role", (char *)"content"};
  size_t klens[2] = {4, 7};
  Json *vals[2] = {&role_v, &cont_v};
  Json user_msg = {.type = JSON_OBJECT, .n = 2, .key = keys, .klen = klens, .item = vals};
  items[mn] = &user_msg;
  Json next = {.type = JSON_ARRAY, .n = mn + 1, .item = items};
  Request nx = *rq;
  nx.messages = &next, nx.branch = NULL;
  char err[OSMOS_ERR] = "";
  size_t m = 0;
  int32_t *nid = prompt_ids(a, &nx, &m, NULL, err);
  free(items);
  size_t k = 0;
  while (nid && k < m && k < n && nid[k] == ids[k])
    k++;
  free(nid);
  return k + 1 < n ? (unsigned)k : 0;
}

/* 64-bit FNV-1a over token IDs, image span hashes (A10), and sampling parameters (reuses osmos/model/fnv.h) */
uint64_t prompt_hash_ids(const int32_t *ids, size_t n, const Sampling *s, const GenImg *spans, size_t n_spans)
{
  uint64_t h = fnv(ids, (uint64_t)(n * sizeof *ids), FNV_SEED);
  for (size_t i = 0; i < n_spans; i++)
    h = fnv_u64(spans[i].hash, fnv_u64(spans[i].at, h));
  if (s->temperature > 0)
  {
    const double v[2] = {s->temperature, s->top_p};
    h = fnv(&s->seed, sizeof s->seed, fnv(&s->top_k, sizeof s->top_k, fnv(v, sizeof v, h)));
  }
  return h;
}

unsigned prompt_record(Api *a, uint64_t hash, size_t n)
{
  pthread_mutex_lock(&a->seen_mu);
  int slot = -1, lru = 0;
  for (int i = 0; i < API_PROMPT_RING; i++)
  {
    if (a->seen[i].seq && a->seen[i].hash == hash && a->seen[i].n == n)
    {
      slot = i;
      break;
    }
    if (a->seen[i].seq < a->seen[lru].seq)
      lru = i;
  }
  const uint64_t seq = ++a->seen_seq;
  unsigned repeats;
  if (slot >= 0)
    a->seen[slot].seq = seq, repeats = ++a->seen[slot].repeats;
  else
    a->seen[lru] = (PromptSeen){hash, n, 1, seq}, repeats = 1;
  pthread_mutex_unlock(&a->seen_mu);
  return repeats;
}
