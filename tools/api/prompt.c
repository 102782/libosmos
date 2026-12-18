/* Prompt rendering, tokenization, fast byte-diff prefix-cache mark, and FNV-1a prompt retry ring (prompt.h) */
#define _GNU_SOURCE
#include <stdlib.h>
#include <string.h>

#include "osmos/err.h"
#include "osmos/model/fnv.h"
#include "prompt.h"
#include "prompt_impl.h"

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

typedef struct RenderedPrompt
{
  JsonBuf text, shape;
  size_t changed;
} RenderedPrompt;

static void rendered_free(RenderedPrompt *p)
{
  free(p->text.p), free(p->shape.p);
  memset(p, 0, sizeof *p);
}

static bool render_prompt(Api *a, const Request *rq, RenderedPrompt *out, bool *oom_out, char err[OSMOS_ERR])
{
  memset(out, 0, sizeof *out);
  char cerr[OSMOS_ERR] = "";
  if (!a->d->render(a->d, rq, &out->text, cerr))
  {
    if (oom_out && (out->text.oom || !strcmp(cerr, "out of memory")))
      *oom_out = true;
    return rendered_free(out), osmos_fail(err, "%s", cerr);
  }
  bool oom = out->text.oom, budget_fail = false;
  size_t rem = rq->tree_budget ? rq->tree_budget : API_TREE_MAX;
  if (!oom &&
      (prompt_needs_defuse(rq->messages, a->tok, false, false) || prompt_needs_defuse(rq->tools, a->tok, false, false)))
  {
    Request sh = *rq;
    sh.messages = copy_json(rq->messages, &oom), sh.tools = copy_json(rq->tools, &oom);
    sh.branch = rq->messages, sh.branch_tools = rq->tools;
    if (sh.messages && !oom && !budget_fail)
      out->changed += prompt_defuse_json(sh.messages, a->tok, &rem, false, &oom, &budget_fail);
    if (sh.tools && !oom && !budget_fail)
      out->changed += prompt_defuse_json(sh.tools, a->tok, &rem, false, &oom, &budget_fail);
    if (!oom && !budget_fail && out->changed && !a->d->render(a->d, &sh, &out->shape, cerr))
      oom = false, out->changed = 0, out->shape.oom = false, free(out->shape.p), out->shape.p = NULL,
      out->shape.n = (size_t)-1;
    json_free(sh.messages), json_free(sh.tools);
  }
  const bool is_oom = oom || (out->changed && out->shape.oom);
  const char *why = is_oom        ? "out of memory"
                    : budget_fail ? "tool_calls: a call's arguments: json: past its memory budget"
                    : out->shape.n == (size_t)-1 ? "the request's strings defused, its prompt refused"
                    : out->changed && out->shape.n != out->text.n
                        ? "the prompt's own special tokens could not be told from its strings' text"
                        : NULL;
  if (why)
  {
    if (oom_out)
      *oom_out = is_oom;
    return rendered_free(out), osmos_fail(err, "%s", why);
  }
  return true;
}

static int32_t *encode_slice(const Tokenizer *tok, const RenderedPrompt *p, size_t off, size_t *n_out, bool *oom_out,
                             char err[OSMOS_ERR])
{
  const size_t slen = p->text.n - off;
  int32_t *ids = malloc((slen + 1) * sizeof *ids);
  if (!ids)
  {
    if (oom_out)
      *oom_out = true;
    return osmos_fail(err, "out of memory"), NULL;
  }
  const char *tp = p->text.p ? p->text.p + off : "";
  const char *sp = p->changed ? p->shape.p + off : NULL;
  const int64_t k = sp ? tokenizer_encode_shaped(tok, tp, sp, slen, ids, slen + 1)
                       : tokenizer_encode(tok, tp, slen, true, ids, slen + 1);
  if (k < 0 || (size_t)k > slen + 1)
    return free(ids), osmos_fail(err, "the prompt's own special tokens could not be told from its strings' text"), NULL;
  *n_out = (size_t)k;
  return ids;
}

/* compute prefix-cache rollback mark by byte-diffing rendered text/shape and tokenizing only from the last verified
   special-token boundary strictly before (div - TOKENIZER_PIECE_MAX) */
static unsigned compute_next_mark(Api *a, const Request *rq, const RenderedPrompt *cur, const int32_t *ids, size_t n)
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
  nx.messages = &next, nx.branch = NULL, nx.branch_tools = NULL;
  char err[OSMOS_ERR] = "";
  RenderedPrompt nxt;
  const bool rok = render_prompt(a, &nx, &nxt, NULL, err);
  free(items);
  if (!rok)
    return 0;
  size_t sync_tok = 0, sync_byte = 0;
  if (cur)
  {
    const size_t min_len = cur->text.n < nxt.text.n ? cur->text.n : nxt.text.n;
    const char *cs = cur->changed ? cur->shape.p : cur->text.p;
    const char *ns = nxt.changed ? nxt.shape.p : nxt.text.p;
    size_t div = 0;
    while (div < min_len && cur->text.p[div] == nxt.text.p[div] && cs[div] == ns[div])
      div++;
    if (div > TOKENIZER_PIECE_MAX)
    {
      const size_t safe_end = div - TOKENIZER_PIECE_MAX;
      size_t off = 0;
      char piece[TOKENIZER_PIECE_MAX];
      for (size_t i = 0; i < n && off < safe_end; i++)
      {
        const int plen = tokenizer_piece(a->tok, ids[i], true, piece);
        if (plen < 0 || off + (size_t)plen > cur->text.n || (plen > 0 && memcmp(cur->text.p + off, piece, (size_t)plen)))
        {
          sync_tok = 0, sync_byte = 0;
          break;
        }
        off += (size_t)plen;
        if (off <= safe_end && tokenizer_special(a->tok, ids[i]))
          sync_tok = i + 1, sync_byte = off;
      }
    }
  }
  size_t tail_m = 0;
  int32_t *tail = encode_slice(a->tok, &nxt, sync_byte, &tail_m, NULL, err);
  rendered_free(&nxt);
  if (!tail)
    return 0;
  size_t k = sync_tok;
  for (size_t j = 0; j < tail_m && k < n && tail[j] == ids[k]; j++)
    k++;
  free(tail);
  return k + 1 < n ? (unsigned)k : 0;
}

int32_t *prompt_build(Api *a, const Request *rq, size_t *n, unsigned *mark_out, bool *oom_out, char err[OSMOS_ERR])
{
  if (oom_out)
    *oom_out = false;
  if (mark_out)
    *mark_out = 0;
  RenderedPrompt cur;
  if (!render_prompt(a, rq, &cur, oom_out, err))
    return NULL;
  int32_t *ids = encode_slice(a->tok, &cur, 0, n, oom_out, err);
  if (ids && mark_out)
    *mark_out = compute_next_mark(a, rq, &cur, ids, *n);
  rendered_free(&cur);
  return ids;
}

int32_t *prompt_ids(Api *a, const Request *rq, size_t *n, bool *oom_out, char err[OSMOS_ERR])
{
  return prompt_build(a, rq, n, NULL, oom_out, err);
}

unsigned prompt_next_mark(Api *a, const Request *rq, const int32_t *ids, size_t n)
{
  return compute_next_mark(a, rq, NULL, ids, n);
}

/* 64-bit FNV-1a over token IDs, image span hashes (A10), and sampling parameters (reuses osmos/model/fnv.h) */
uint64_t prompt_hash_ids(const int32_t *ids, size_t n, const Sampling *s, const GenImg *spans, size_t n_spans)
{
  uint64_t h = fnv(ids, (uint64_t)(n * sizeof *ids), FNV_SEED);
  for (size_t i = 0; i < n_spans; i++)
    h = fnv_u64(spans[i].hash, fnv_u64(spans[i].at, h));
  if (s->temperature > 0)
  {
    const double v[3] = {s->temperature, s->top_p, s->min_p};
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
