#define _GNU_SOURCE /* memmem */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat_qwen_impl.h"
#include "osmos/text/chat_lfm3.h"
#include "osmos/err.h"

/* LFM3's template's render (osmos/text/chat_lfm3.h), its branches in its order */

#define IM_START "<|im_start|>"

const char *const lchat_refused[] = {IM_START, LCHAT_EOS, LCHAT_BOS, "<|endoftext|>", NULL};

static bool is_jstr(const Json *v, const char *lit)
{
  const size_t n = strlen(lit);
  return v && v->type == JSON_STRING && v->len == n && !memcmp(v->s, lit, n);
}

static bool role_ok(const Json *v)
{
  if (!v || v->type != JSON_STRING || !v->len)
    return false;
  for (size_t i = 0; i < v->len; i++)
  {
    const unsigned char c = (unsigned char)v->s[i];
    if (c < 0x20u || c == '<' || c == '>')
      return false;
  }
  return true;
}

/* parse_content: a string as is; a list's strings and text parts' text, in order (another mapping its JSON); a
   mapping a text part's text or its JSON; null nothing; anything else its JSON. an image or a video refused */
static bool media(const Json *it)
{
  const Json *type = json_get(it, "type");
  return is_jstr(type, "image") || is_jstr(type, "video") || is_jstr(type, "image_url") || json_get(it, "image") ||
         json_get(it, "image_url") || json_get(it, "video");
}

static bool part(JsonBuf *b, const Json *it, char *err)
{
  if (it->type == JSON_STRING)
    return json_put(b, it->s, it->len), true;
  if (it->type == JSON_OBJECT)
  {
    const Json *type = json_get(it, "type");
    if (type && type->type == JSON_STRING && memchr(type->s, '\0', type->len))
      return osmos_fail(err, "a content part's type holds a NUL byte");
    if (media(it))
      return osmos_fail(err, "an image or a video: osmos reads text only (no vision placeholder rendered)");
    if (is_jstr(type, "text"))
    {
      const Json *t = json_get(it, "text");
      if (t && t->type == JSON_STRING)
        json_put(b, t->s, t->len);
      else if (t && t->type != JSON_NULL)
        return osmos_fail(err, "a text part's text: a string is needed");
      return true;
    }
  }
  return json_dump(b, it), true;
}

static bool content(JsonBuf *b, const Json *c, char *err)
{
  if (!c || c->type == JSON_NULL)
    return true;
  if (c->type != JSON_ARRAY)
    return part(b, c, err);
  for (size_t i = 0; i < c->n; i++)
    if (!part(b, c->item[i], err))
      return false;
  return true;
}

/* tool_to_json: the function's (or the tool's own) keys but defer_loading, in order, each its JSON */
static void tool_json(JsonBuf *b, const Json *fn)
{
  json_puts(b, "{");
  bool first = true;
  for (size_t i = 0; i < fn->n; i++)
  {
    if (fn->klen[i] == 13 && !memcmp(fn->key[i], "defer_loading", 13))
      continue;
    json_puts(b, first ? "" : ", "), first = false;
    json_dump_string(b, fn->key[i], fn->klen[i]), json_puts(b, ": "), json_dump(b, fn->item[i]);
  }
  json_puts(b, "}");
}

static bool system_turn(JsonBuf *b, const Json *ms, const Json *tools, size_t *first, char *err)
{
  JsonBuf sys = {0};
  bool ok = true;
  *first = 0;
  if (ms->n && is_jstr(json_get(ms->item[0], "role"), "system"))
  {
    if (json_get(ms->item[0], "additional_tools"))
      return osmos_fail(err, "additional_tools: not served (the template's tool-search forms)");
    const Json *c = json_get(ms->item[0], "content");
    if (json_truthy(c))
      ok = content(&sys, c, err);
    *first = 1;
  }
  size_t lines = 0;
  for (size_t i = 0; ok && tools && i < tools->n; i++)
  {
    const Json *t = tools->item[i];
    const Json *fn = json_get(t, "function") ? json_get(t, "function") : t;
    if (fn->type != JSON_OBJECT)
    {
      ok = osmos_fail(err, "tools: each a function tool (an object)");
      break;
    }
    const Json *d1 = json_get(fn, "defer_loading"), *d2 = json_get(t, "defer_loading");
    if (json_truthy(d1) || json_truthy(d2))
      continue; /* a deferred tool: the template's tool search lists it, not this turn */
    if (!lines++)
      json_puts(&sys, sys.n ? "\n\n<tools>\n" : "<tools>\n");
    else
      json_puts(&sys, "\n");
    tool_json(&sys, fn);
  }
  if (ok && lines)
    json_puts(&sys, "\n</tools>");
  if (ok && sys.oom)
    ok = osmos_fail(err, "out of memory");
  if (ok && sys.n)
    json_puts(b, IM_START "system\n"), json_put(b, sys.p, sys.n), json_puts(b, LCHAT_EOS "\n");
  free(sys.p);
  return ok;
}

static bool calls(JsonBuf *b, const Json *list, char *err)
{
  for (size_t k = 0; k < list->n; k++)
  {
    const Json *tc = list->item[k];
    if (json_get(tc, "function"))
      tc = json_get(tc, "function");
    const Json *name = json_get(tc, "name");
    if (!name || name->type != JSON_STRING || !qchat_name_ok(name->s, name->len))
      return osmos_fail(err, "a tool call's function name: a string, without a newline or '<' (the format's own markup)");
    const Json *args = json_get(tc, "arguments");
    if (args && args->type == JSON_STRING)
    {
      const Span t = qchat_trim((Span){args->s, args->len});
      if (!(t.n == 0 || (t.n == 2 && !memcmp(t.p, "{}", 2)) || (t.n == 4 && !memcmp(t.p, "null", 4))))
        return osmos_fail(err, "Tool call arguments must be a mapping, got a JSON-encoded string: parse arguments with "
                         "json.loads() before applying the chat template");
    }
    else if (args && args->type != JSON_OBJECT && args->type != JSON_NULL)
      return osmos_fail(err, "Tool call arguments must be a mapping");
    json_puts(b, k ? "\n\n<tool_call>\n<function=" : "<tool_call>\n<function="), json_put(b, name->s, name->len);
    json_puts(b, ">\n");
    if (args && args->type == JSON_OBJECT)
      for (size_t i = 0; i < args->n; i++)
      {
        if (!qchat_name_ok(args->key[i], args->klen[i]))
          return osmos_fail(err, "a tool call's argument name holds a newline or '<' (the format's own markup)");
        json_puts(b, "<parameter="), json_put(b, args->key[i], args->klen[i]), json_puts(b, ">\n");
        const Json *v = args->item[i];
        if (v->type == JSON_STRING)
          json_put(b, v->s, v->len);
        else
          json_dump(b, v); /* render_value: true / false / null and a number or a container as its JSON */
        json_puts(b, "\n</parameter>\n");
      }
    json_puts(b, "</function>\n</tool_call>");
  }
  return true;
}

static const Json *thinking_of(const Json *m)
{
  const Json *t = json_get(m, "thinking");
  if (!t)
    t = json_get(m, "reasoning");
  if (!t)
    t = json_get(m, "reasoning_content");
  return t;
}

static bool assistant(JsonBuf *b, const Json *m, const Json *bm, bool keep, char *err)
{
  JsonBuf c = {0}, bc = {0};
  const Json *cv = json_get(m, "content"), *bcv = json_get(bm, "content");
  bool ok = !json_truthy(cv) || content(&c, cv, err);
  if (ok && bm != m && json_truthy(bcv))
    ok = content(&bc, bcv, err);
  if (ok && (c.oom || bc.oom))
    ok = osmos_fail(err, "out of memory");
  const Span text = {c.p ? c.p : "", c.n};
  const Span btext = bm != m ? (Span){bc.p ? bc.p : "", bc.n} : text;
  const Json *th = thinking_of(m);
  if (ok && th && keep)
  {
    json_puts(b, "<think>");
    if (json_truthy(th))
    {
      if (th->type == JSON_STRING)
        json_put(b, th->s, th->len);
      else
        json_dump(b, th);
    }
    json_puts(b, "</think>");
  }
  else if (ok && keep && !(bcv && bcv->type == JSON_STRING && memmem(bcv->s, bcv->len, "</think>", 8)))
    json_puts(b, "<think></think>");
  if (ok && !keep)
  {
    Span rest = text;
    if (btext.n == text.n)
    {
      for (const char *p = btext.p; (p = memmem(p, btext.n - (size_t)(p - btext.p), "</think>", 8));)
      {
        const size_t off = (size_t)(p + 8 - btext.p);
        rest = (Span){text.p + off, text.n - off};
        p += 8;
      }
      if (rest.p != text.p)
      {
        const size_t off = (size_t)(rest.p - text.p);
        const Span trimmed = qchat_trim((Span){btext.p + off, rest.n});
        rest = (Span){text.p + (size_t)(trimmed.p - btext.p), trimmed.n};
      }
    }
    json_puts(b, "<think></think>"), json_put(b, rest.p, rest.n);
  }
  else if (ok)
    json_put(b, text.p, text.n);
  const Json *tc = json_get(m, "tool_calls");
  if (ok && tc && tc->type != JSON_NULL)
  {
    if (tc->type != JSON_ARRAY)
      ok = osmos_fail(err, "tool_calls: a list of tool calls is needed");
    else if (tc->n)
      ok = calls(b, tc, err);
  }
  free(c.p), free(bc.p);
  return ok;
}

/* a tool result's items (the template's _items: a string's one text part if not empty, a list's items, else itself) */
static bool tool_items(JsonBuf *b, const Json *c, size_t *count, char *err)
{
  if (!c || c->type == JSON_NULL)
    return true;
  if (c->type == JSON_STRING)
  {
    if (c->len)
      json_puts(b, *count ? "\n" : ""), json_put(b, c->s, c->len), ++*count;
    return true;
  }
  const size_t n = c->type == JSON_ARRAY ? c->n : 1;
  for (size_t i = 0; i < n; i++)
  {
    const Json *it = c->type == JSON_ARRAY ? c->item[i] : c;
    if (it->type == JSON_OBJECT)
    {
      const Json *type = json_get(it, "type");
      if (type && type->type == JSON_STRING && memchr(type->s, '\0', type->len))
        return osmos_fail(err, "a tool result item's type holds a NUL byte");
      if (is_jstr(type, "tool_reference") || json_get(it, "result"))
        return osmos_fail(err, "a tool reference or a tool search's result: not served (the template's tool-search forms)");
    }
    json_puts(b, (*count)++ ? "\n" : "");
    if (!part(b, it, err))
      return false;
  }
  return true;
}

static bool same_call(const Json *a, const Json *b)
{
  const Json *x = json_get(a, "tool_call_id"), *y = json_get(b, "tool_call_id");
  return json_truthy(x) && json_truthy(y) && x->type == JSON_STRING && y->type == JSON_STRING && x->len == y->len &&
         !memcmp(x->s, y->s, x->len);
}

static bool render(const Json *ms, const Json *br, const Json *tools, ChatMode mode, bool preserve, JsonBuf *b,
                   char *err)
{
  size_t first;
  json_puts(b, LCHAT_BOS);
  if (!system_turn(b, ms, tools, &first, err))
    return false;
  long last_user = -1;
  for (size_t i = first; i < ms->n; i++)
    if (is_jstr(json_get(ms->item[i], "role"), "user"))
      last_user = (long)(i - first);
  JsonBuf pending = {0};
  size_t pend = 0;
  bool merged = false;
  bool ok = true;
  for (size_t i = first; ok && i < ms->n; i++)
  {
    const Json *m = ms->item[i], *bm = br ? br->item[i] : m;
    const Json *rv = json_get(m, "role");
    if (!role_ok(rv))
    {
      ok = osmos_fail(err, "a message's role: a non-empty string without control characters or '<'/'>'");
      break;
    }
    if (json_get(m, "additional_tools"))
    {
      ok = osmos_fail(err, "additional_tools: not served (the template's tool-search forms)");
      break;
    }
    const bool tool = is_jstr(rv, "tool");
    const Json *next_m = i + 1 < ms->n ? ms->item[i + 1] : NULL;
    const Json *next_bm = i + 1 < ms->n ? (br ? br->item[i + 1] : next_m) : NULL;
    if (tool && next_m && is_jstr(json_get(next_m, "role"), "tool") && same_call(bm, next_bm))
    {
      merged = true;
      ok = tool_items(&pending, json_get(m, "content"), &pend, err);
      if (ok && pending.oom)
        ok = osmos_fail(err, "out of memory");
      continue;
    }
    json_puts(b, IM_START), json_put(b, rv->s, rv->len), json_puts(b, "\n");
    if (is_jstr(rv, "assistant"))
      ok = assistant(b, m, bm, preserve || (long)(i - first) > last_user, err);
    else if (tool)
    {
      const Json *c = json_get(m, "content"), *bc = json_get(bm, "content");
      if (!merged && bc && bc->type == JSON_STRING && memmem(bc->s, bc->len, "<tool_response>", 15) &&
          c && c->type == JSON_STRING)
        json_put(b, c->s, c->len); /* a result already wrapped: as it is */
      else
      {
        JsonBuf body = {0};
        if (merged)
        {
          if (pending.n)
            json_put(&body, pending.p, pending.n);
          ok = tool_items(&body, c, &pend, err);
        }
        else if (c && c->type == JSON_ARRAY)
        {
          size_t k = 0;
          ok = tool_items(&body, c, &k, err);
        }
        else
          ok = !c || c->type == JSON_NULL || content(&body, c, err);
        if (ok && body.oom)
          ok = osmos_fail(err, "out of memory");
        if (ok)
          json_puts(b, "<tool_response>\n"), json_put(b, body.p ? body.p : "", body.n), json_puts(b, "\n</tool_response>");
        free(body.p);
        pending.n = 0, pend = 0, merged = false;
      }
    }
    else
    {
      const Json *c = json_get(m, "content");
      ok = !json_truthy(c) || content(b, c, err);
    }
    json_puts(b, LCHAT_EOS "\n");
  }
  free(pending.p);
  if (ok)
    json_puts(b, mode == CHAT_THINKING ? IM_START "assistant\n<think>" : IM_START "assistant\n<think></think>");
  return ok;
}

bool lchat_render_with(const Json *messages, const Json *branch, const Json *tools, ChatMode mode, bool preserve,
                       JsonBuf *out, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!out)
    return osmos_fail(err, "no output");
  if (!messages || messages->type != JSON_ARRAY || !messages->n)
    return osmos_fail(err, "No messages provided.");
  if (branch && (branch->type != JSON_ARRAY || branch->n != messages->n))
    return osmos_fail(err, "branch: messages of another length");
  for (size_t i = 0; i < messages->n; i++)
    if (messages->item[i]->type != JSON_OBJECT || (branch && branch->item[i]->type != JSON_OBJECT))
      return osmos_fail(err, "messages: each an object");
  if (tools && tools->type != JSON_ARRAY && tools->type != JSON_NULL)
    return osmos_fail(err, "tools: a list of function tools");
  const bool ok =
      render(messages, branch, tools && tools->type == JSON_ARRAY && tools->n ? tools : NULL, mode, preserve, out, err);
  if (ok && out->oom)
    return osmos_fail(err, "out of memory");
  return ok;
}

bool lchat_render(const Json *messages, const Json *tools, ChatMode mode, bool preserve, JsonBuf *out,
                  char err[OSMOS_ERR])
{
  return lchat_render_with(messages, NULL, tools, mode, preserve, out, err);
}

bool lchat_parse_shaped(const char *text, const char *shape, size_t len, ChatMode mode, const Json *tools,
                        JsonBuf *out, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!text || !shape || !out)
    return osmos_fail(err, "no completion or output");
  const size_t en = strlen(LCHAT_EOS);
  if (len < en || memcmp(shape + len - en, LCHAT_EOS, en))
    return osmos_fail(err, "%s", "no end of turn (" LCHAT_EOS ")");
  const size_t body = len - en;
  for (int i = 0; lchat_refused[i]; i++)
    if (memmem(shape, body, lchat_refused[i], strlen(lchat_refused[i])))
      return osmos_fail(err, "a special token in the completion's text");
  return qchat_parse_shaped(text, shape, len, mode, tools, out, err);
}

bool lchat_parse(const char *text, size_t len, ChatMode mode, const Json *tools, JsonBuf *out, char err[OSMOS_ERR])
{
  return lchat_parse_shaped(text, text, len, mode, tools, out, err);
}
