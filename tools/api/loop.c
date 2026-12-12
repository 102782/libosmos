/* conversation loop & orphan detection (loop.h): dynamic call matching (no 256 cap), deduplicated orphan matcher,
   tool-context gated turns_without_call, and mixed/empty tool_call_id handling */
#define _GNU_SOURCE
#include "loop.h"
#include "api.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool is_role(const Json *m, const char *role)
{
  const char *r = json_str(m, "role");
  return r && !strcmp(r, role);
}

static const Json *calls_of(const Json *m)
{
  const Json *c = is_role(m, "assistant") ? json_get(m, "tool_calls") : NULL;
  return c && c->type == JSON_ARRAY && c->n ? c : NULL;
}

static const Json *fn_of(const Json *call)
{
  const Json *f = json_get(call, "function");
  return f ? f : call;
}

static const JsonStyle kCanon = {true, true};

static void identity(const Json *call, JsonBuf *b)
{
  const Json *f = fn_of(call), *a = json_get(f, "arguments");
  const char *name = json_str(f, "name");
  json_puts(b, name ? name : ""), json_puts(b, "\n");
  if (a && a->type == JSON_STRING)
  {
    char jerr[OSMOS_ERR] = "";
    Json *o = json_parse_within(a->s, a->len, API_TREE_MAX, NULL, jerr);
    if (o)
      json_dump_with(b, o, kCanon), json_free(o);
    else
      json_put(b, a->s, a->len);
  }
  else if (a)
    json_dump_with(b, a, kCanon);
}

/* match tool result messages [i+1 .. end) against assistant calls c[0 .. c->n-1]; allocates answered[] dynamically
   when c->n > 256 (returns false only on OOM); optionally records orphan results into l */
static bool match_calls(const Json *ms, size_t i, size_t end, const Json *c, bool stk[256], bool **ans_out, Loop *l)
{
  bool *ans = c->n <= 256 ? stk : calloc(c->n, sizeof *ans);
  if (!ans)
    return false;
  if (c->n <= 256)
    memset(ans, 0, c->n * sizeof *ans);
  for (size_t t = i + 1; t < end; t++)
  {
    const char *rid = json_str(ms->item[t], "tool_call_id");
    const bool has_rid = rid && rid[0];
    bool found = false;
    if (has_rid)
    {
      for (size_t q = 0; q < c->n; q++)
      {
        const char *cid = json_str(c->item[q], "id");
        if (!ans[q] && cid && cid[0] && !strcmp(rid, cid))
        {
          ans[q] = found = true;
          break;
        }
      }
    }
    if (!found)
    {
      for (size_t q = 0; q < c->n; q++)
      {
        const char *cid = json_str(c->item[q], "id");
        const bool has_cid = cid && cid[0];
        if (!ans[q] && (!has_rid || !has_cid))
        {
          ans[q] = found = true;
          break;
        }
      }
    }
    if (!found && l)
    {
      if (l->n_orphan_results < LOOP_IDS)
        snprintf(l->orphan_results[l->n_orphan_results], LOOP_ID_MAX, "%s", rid ? rid : "");
      l->n_orphan_results++;
    }
  }
  *ans_out = ans;
  return true;
}

/* a call's result: exact non-empty id match first, else positional fallback only when either id is absent/empty */
static const Json *result_of(const Json *ms, size_t at, size_t q)
{
  const Json *c = calls_of(ms->item[at]);
  const char *cid = json_str(c->item[q], "id");
  const bool has_cid = cid && cid[0];
  size_t k = 0;
  for (size_t t = at + 1; t < ms->n && is_role(ms->item[t], "tool"); t++, k++)
  {
    const char *rid = json_str(ms->item[t], "tool_call_id");
    const bool has_rid = rid && rid[0];
    if (has_cid && has_rid)
    {
      if (!strcmp(cid, rid))
        return json_get(ms->item[t], "content");
    }
    else if (k == q)
      return json_get(ms->item[t], "content");
  }
  return NULL;
}

static void norm_put(JsonBuf *b, const char *s, size_t n, bool *pending_sp)
{
  for (size_t i = 0; i < n; i++)
  {
    const char ch = s[i];
    if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n')
    {
      if (b->n)
        *pending_sp = true;
      continue;
    }
    if (*pending_sp)
      json_put(b, " ", 1), *pending_sp = false;
    json_put(b, &ch, 1);
  }
}

static void assistant_text(const Json *m, JsonBuf *b)
{
  const Json *c = json_get(m, "content");
  if (!c)
    return;
  bool pending_sp = false;
  if (c->type == JSON_STRING)
    norm_put(b, c->s, c->len, &pending_sp);
  else if (c->type == JSON_ARRAY)
    for (size_t i = 0; i < c->n; i++)
    {
      const Json *p = c->item[i];
      const char *t = json_str(p, "type");
      const Json *tx = t && !strcmp(t, "text") ? json_get(p, "text") : NULL;
      if (tx && tx->type == JSON_STRING)
        norm_put(b, tx->s, tx->len, &pending_sp);
    }
}

static void turn_calls_results(const Json *ms, size_t i, JsonBuf *calls, JsonBuf *results)
{
  const Json *c = calls_of(ms->item[i]);
  for (size_t q = 0; c && q < c->n; q++)
  {
    json_put(calls, "\x1f", 1), identity(c->item[q], calls);
    const Json *r = result_of(ms, i, q);
    json_put(results, "\x1f", 1);
    if (r)
      json_dump_with(results, r, kCanon);
    else
      json_put(results, "\x1d", 1);
  }
}

static bool buf_same(const JsonBuf *a, const JsonBuf *b)
{
  return !a->oom && !b->oom && a->n == b->n && (!a->n || !memcmp(a->p, b->p, a->n));
}

static unsigned assistant_text_run(const Json *ms)
{
  JsonBuf want_text = {0}, want_calls = {0}, want_results = {0};
  size_t want_i = 0;
  bool want_has_cr = false;
  unsigned run = 0;
  for (size_t i = ms->n; i-- > 0;)
  {
    if (!is_role(ms->item[i], "assistant"))
      continue;
    JsonBuf cur_text = {0};
    assistant_text(ms->item[i], &cur_text);
    if (!run)
    {
      if (!cur_text.n || cur_text.oom)
      {
        free(cur_text.p);
        break;
      }
      want_text = cur_text, want_i = i, run = 1;
      continue;
    }
    const bool text_same = buf_same(&cur_text, &want_text);
    free(cur_text.p);
    if (!text_same)
      break;
    if (!want_has_cr)
      turn_calls_results(ms, want_i, &want_calls, &want_results), want_has_cr = true;
    JsonBuf cur_calls = {0}, cur_results = {0};
    turn_calls_results(ms, i, &cur_calls, &cur_results);
    const bool same = !want_calls.oom && !want_results.oom && !cur_calls.oom && !cur_results.oom &&
                      (buf_same(&cur_calls, &want_calls) || buf_same(&cur_results, &want_results));
    free(cur_calls.p), free(cur_results.p);
    if (same)
      run++;
    else
      break;
  }
  free(want_text.p), free(want_calls.p), free(want_results.p);
  return run;
}

static bool dump_turn_results(const Json *ms, size_t i, const Json *c, JsonBuf *out)
{
  bool all_res = true;
  for (size_t q = 0; q < c->n; q++)
  {
    const Json *r = result_of(ms, i, q);
    if (r)
      json_dump_with(out, r, kCanon);
    else
      all_res = false;
    json_put(out, "\x1e", 1);
  }
  return all_res;
}

static unsigned unchanged_turn_run(const Json *ms)
{
  JsonBuf want_calls = {0}, want_res = {0};
  const Json *want_c = NULL;
  size_t want_i = 0;
  bool want_res_ready = false, want_has_res = false;
  unsigned run = 0;
  for (size_t i = ms->n; i-- > 0;)
  {
    const Json *c = calls_of(ms->item[i]);
    if (!c)
      continue;
    if (run && c->n != want_c->n)
      break;
    JsonBuf cur_calls = {0};
    for (size_t q = 0; q < c->n; q++)
      identity(c->item[q], &cur_calls), json_put(&cur_calls, "\x1f", 1);
    if (!run)
    {
      want_calls = cur_calls, want_c = c, want_i = i, run = 1;
      continue;
    }
    const bool calls_same = buf_same(&cur_calls, &want_calls);
    free(cur_calls.p);
    if (!calls_same)
      break;
    if (!want_res_ready)
      want_has_res = dump_turn_results(ms, want_i, want_c, &want_res), want_res_ready = true;
    if (!want_has_res || want_res.oom)
      break;
    JsonBuf cur_res = {0};
    const bool all_res = dump_turn_results(ms, i, c, &cur_res);
    const bool same = all_res && buf_same(&cur_res, &want_res);
    free(cur_res.p);
    if (same)
      run++;
    else
      break;
  }
  free(want_calls.p), free(want_res.p);
  return run;
}

static unsigned unchanged_run(const Json *ms)
{
  JsonBuf want = {0}, wres = {0};
  const Json *want_r = NULL;
  bool wres_ready = false, done = false;
  unsigned run = 0;
  for (size_t i = ms->n; !done && i-- > 0;)
  {
    const Json *c = calls_of(ms->item[i]);
    for (size_t j = c ? c->n : 0; !done && j-- > 0;)
    {
      JsonBuf id = {0};
      identity(c->item[j], &id);
      if (!run)
      {
        want = id, want_r = result_of(ms, i, j), run = 1;
        continue;
      }
      const bool id_same = buf_same(&id, &want);
      free(id.p);
      if (!id_same)
      {
        done = true;
        break;
      }
      if (!wres_ready)
      {
        if (want_r)
          json_dump_with(&wres, want_r, kCanon);
        wres_ready = true;
      }
      const Json *r = result_of(ms, i, j);
      if (!r || !want_r || wres.oom)
      {
        done = true;
        break;
      }
      JsonBuf res = {0};
      json_dump_with(&res, r, kCanon);
      const bool same = buf_same(&res, &wres);
      free(res.p);
      if (same)
        run++;
      else
        done = true;
    }
  }
  free(want.p), free(wres.p);
  return run;
}

static void keep(char (*list)[LOOP_ID_MAX], unsigned *n, const char *id)
{
  if (*n < LOOP_IDS)
    snprintf(list[*n], LOOP_ID_MAX, "%s", id ? id : "");
  (*n)++;
}

void loop_read_for(const Json *ms, bool has_tools, Loop *l)
{
  memset(l, 0, sizeof *l);
  if (!ms || ms->type != JSON_ARRAY)
    return;
  for (size_t i = ms->n; i-- > 0;)
  {
    if (!is_role(ms->item[i], "assistant"))
      continue;
    l->has_assistant = true;
    if (calls_of(ms->item[i]))
    {
      l->had_call = true;
      break;
    }
    l->turns_without_call++;
  }
  l->assistant_repeats = assistant_text_run(ms);
  JsonBuf id[LOOP_WINDOW] = {{0}};
  const char *names[LOOP_WINDOW] = {0};
  unsigned k = 0;
  for (size_t i = ms->n; i-- > 0 && k < LOOP_WINDOW;)
  {
    const Json *c = calls_of(ms->item[i]);
    for (size_t j = c ? c->n : 0; j-- > 0 && k < LOOP_WINDOW;)
      identity(c->item[j], &id[k]), names[k] = json_str(fn_of(c->item[j]), "name"), k++;
  }
  for (unsigned a = 0; a < k; a++)
  {
    if (id[a].oom)
      continue;
    unsigned same = 0;
    for (unsigned b = 0; b < k; b++)
      same += buf_same(&id[a], &id[b]);
    if (same > l->repeat_count)
      l->repeat_count = same, snprintf(l->repeat_name, sizeof l->repeat_name, "%s", names[a] ? names[a] : "");
  }
  for (unsigned a = 0; a < k; a++)
    free(id[a].p);
  for (size_t i = 0; i < ms->n; i++)
  {
    const Json *c = calls_of(ms->item[i]);
    if (is_role(ms->item[i], "tool") && (i == 0 || !is_role(ms->item[i - 1], "tool")))
    {
      if (i == 0 || !calls_of(ms->item[i - 1]))
        for (size_t t = i; t < ms->n && is_role(ms->item[t], "tool"); t++)
          keep(l->orphan_results, &l->n_orphan_results, json_str(ms->item[t], "tool_call_id"));
    }
    if (!c)
      continue;
    size_t end = i + 1;
    while (end < ms->n && is_role(ms->item[end], "tool"))
      end++;
    bool stk[256], *ans = NULL;
    if (match_calls(ms, i, end, c, stk, &ans, l))
    {
      for (size_t q = 0; q < c->n; q++)
        if (!ans[q])
          keep(l->orphan_calls, &l->n_orphan_calls, json_str(c->item[q], "id"));
      if (ans != stk)
        free(ans);
    }
  }
  const unsigned ur_call = unchanged_run(ms), ur_turn = unchanged_turn_run(ms);
  l->unchanged_repeats = ur_turn > ur_call ? ur_turn : ur_call;
  const bool tool_ctx = has_tools || l->had_call;
  l->stuck = (tool_ctx && l->turns_without_call >= LOOP_TURNS) || l->assistant_repeats >= LOOP_TEXT_REPEATS ||
             l->unchanged_repeats >= LOOP_UNCHANGED || l->repeat_count >= LOOP_REPEAT_ANY;
}

void loop_read(const Json *ms, Loop *l) { loop_read_for(ms, false, l); }

bool loop_fill(const Json *body, JsonBuf *out)
{
  const Json *ms = json_get(body, "messages");
  if (!ms || ms->type != JSON_ARRAY || body->type != JSON_OBJECT)
    return false;
  json_puts(out, "{");
  for (size_t k = 0; k < body->n; k++)
  {
    json_puts(out, k ? ", " : ""), json_dump_string(out, body->key[k], body->klen[k]), json_puts(out, ": ");
    if (body->item[k] != ms)
    {
      json_dump(out, body->item[k]);
      continue;
    }
    json_puts(out, "[");
    for (size_t i = 0; i < ms->n; i++)
    {
      json_puts(out, i ? ", " : ""), json_dump(out, ms->item[i]);
      const Json *c = calls_of(ms->item[i]);
      if (!c)
        continue;
      size_t end = i + 1;
      while (end < ms->n && is_role(ms->item[end], "tool"))
        end++;
      for (size_t t = i + 1; t < end; t++)
        json_puts(out, ", "), json_dump(out, ms->item[t]);
      bool stk[256], *used = NULL;
      if (!match_calls(ms, i, end, c, stk, &used, NULL))
        return out->oom = true, false;
      for (size_t q = 0; q < c->n; q++)
        if (!used[q])
        {
          const char *cid = json_str(c->item[q], "id");
          json_puts(out, ", {\"role\": \"tool\", \"tool_call_id\": ");
          json_dump_string(out, cid ? cid : "", cid ? strlen(cid) : 0);
          json_puts(out, ", \"content\": "), json_dump_string(out, LOOP_ORPHAN_TEXT, strlen(LOOP_ORPHAN_TEXT));
          json_puts(out, "}");
        }
      if (used != stk)
        free(used);
      i = end - 1;
    }
    json_puts(out, "]");
  }
  json_puts(out, "}");
  return !out->oom;
}

static void ids(JsonBuf *b, char (*list)[LOOP_ID_MAX], unsigned n)
{
  json_puts(b, "[");
  for (unsigned i = 0; i < n && i < LOOP_IDS; i++)
    json_puts(b, i ? ", " : ""), json_dump_string(b, list[i], strlen(list[i]));
  json_puts(b, "]");
}

void loop_json_obj(JsonBuf *b, const Loop *l)
{
  char t[192];
  snprintf(t, sizeof t,
           "{\"turns_without_call\": %u, \"assistant_repeats\": %u, \"prompt_repeats\": %u, "
           "\"repeated_call\": {\"name\": ",
           l->turns_without_call, l->assistant_repeats, l->prompt_repeats);
  json_puts(b, t), json_dump_string(b, l->repeat_name, strlen(l->repeat_name));
  snprintf(t, sizeof t, ", \"count\": %u}, \"unchanged_repeats\": %u, \"orphan_calls\": ", l->repeat_count,
           l->unchanged_repeats);
  json_puts(b, t), ids(b, (char (*)[LOOP_ID_MAX])l->orphan_calls, l->n_orphan_calls);
  json_puts(b, ", \"orphan_results\": "), ids(b, (char (*)[LOOP_ID_MAX])l->orphan_results, l->n_orphan_results);
  snprintf(t, sizeof t, ", \"orphans_filled\": %s, \"stuck\": %s}", l->filled ? "true" : "false",
           l->stuck ? "true" : "false");
  json_puts(b, t);
}

void loop_header(char *out, size_t cap, const Loop *l)
{
  char name[LOOP_NAME_MAX];
  size_t k = 0;
  for (const char *p = l->repeat_name; *p && k + 1 < sizeof name; p++)
    if (*p > ' ' && *p < 127 && *p != ';' && *p != ',')
      name[k++] = *p;
  name[k] = 0;
  snprintf(out, cap,
           "turns-without-call=%u; assistant-repeats=%u; prompt-repeats=%u; repeated-call=%u%s%s; "
           "unchanged-repeats=%u; orphan-calls=%u; orphan-results=%u; orphans-filled=%d; stuck=%d",
           l->turns_without_call, l->assistant_repeats, l->prompt_repeats, l->repeat_count, k ? " " : "", name,
           l->unchanged_repeats, l->n_orphan_calls, l->n_orphan_results, l->filled, l->stuck);
}
