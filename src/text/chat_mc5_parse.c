#define _GNU_SOURCE /* memmem */
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "chat_args.h"
#include "chat_qwen_impl.h"
#include "osmos/err.h"
#include "osmos/text/chat_mc5.h"

/* a completion read back as the message the template would render it from (osmos/text/chat_mc5.h): the reasoning
   before </think>, the content before the first <function, each call's params - CDATA verbatim, else unescaped -
   typed by its tool's schema */

#define MAX_PARAMS 64 /* a call's parameters read at most - more refused, not cut (a tool schema's are a handful) */
#define CALL_OPEN "<function name=\""
#define PARAM_OPEN "<param name=\""

/* the tokenizer's special tokens but <|im_end|> (the turn's end, checked apart); "/think" and "/no_think" left out: a
   path's text, never their tokens in a completion's text */
const char *const mchat_refused[] = {"<|im_start|>", MCHAT_BOS, "</s>", "<tool_call>", "</tool_call>", "<|im_sep|>",
                                     "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<tool_response>",
                                     "</tool_response>", "<unk>", "<|thought_begin|>", "<|thought_end|>",
                                     "<|tool_call|>", "<|execute_start|>", "<|execute_end|>", NULL};

/* map a span within `shape` onto the corresponding slice of `text` without cross-allocation pointer subtraction */
static inline Span span_on(Span s, const char *shape, const char *text)
{
  return s.n ? (Span){text + (size_t)(s.p - shape), s.n} : s;
}

/* name"> from rest: the name (not empty, no NUL, CR, newline, '"' or '<') */
static bool attr(Span *rest, Span *name)
{
  const char *q = memchr(rest->p, '"', rest->n);
  if (!q)
    return false;
  *name = (Span){rest->p, (size_t)(q - rest->p)};
  *rest = cspan_past(*rest, name->n + 1);
  return name->n && !memchr(name->p, '\n', name->n) && !memchr(name->p, '<', name->n) &&
         !memchr(name->p, '\0', name->n) && !memchr(name->p, '\r', name->n) && cspan_take(rest, ">");
}

/* &lt; &gt; &quot; &apos; &amp; unescaped (vLLM's minicpm5xml parser's), into u */
static Span unescape(Span s, JsonBuf *u)
{
  static const char *const ent[][2] = {{"&lt;", "<"}, {"&gt;", ">"}, {"&quot;", "\""}, {"&apos;", "'"}, {"&amp;", "&"}};
  for (size_t i = 0; i < s.n;)
  {
    size_t e = 0;
    for (; e < 5 && !cspan_starts(cspan_past(s, i), ent[e][0]); e++)
      ;
    if (e < 5)
      json_puts(u, ent[e][1]), i += strlen(ent[e][0]);
    else
      json_put(u, s.p + i++, 1);
  }
  return (Span){u->p ? u->p : "", u->n};
}

static bool call(Span *rest, const Json *tools, JsonBuf *calls, const char *shape, const char *text, char *err)
{
  Span fn, names[MAX_PARAMS];
  if (!cspan_take(rest, CALL_OPEN) || !attr(rest, &fn))
    return osmos_fail(err, "a tool call's <function name=\"..\"> malformed (a call with no name)");
  fn = span_on(fn, shape, text);
  JsonBuf args = {0};
  size_t n = 0;
  bool ok = true;
  json_puts(&args, "{");
  while (ok && cspan_take(rest, PARAM_OPEN))
  {
    Span key, raw;
    JsonBuf u = {0};
    ok = attr(rest, &key) && n < MAX_PARAMS;
    for (size_t i = 0; ok && i < n; i++)
      ok = !(names[i].n == key.n && !memcmp(names[i].p, span_on(key, shape, text).p, key.n));
    if (ok && cspan_take(rest, "<![CDATA["))
    {
      Span inner;
      ok = cspan_upto(rest, "]]>", &inner) && cspan_take(rest, "</param>");
      if (ok)
        raw = span_on(inner, shape, text);
    }
    else if (ok)
    {
      Span inner;
      ok = cspan_upto(rest, "</param>", &inner);
      if (ok)
        raw = unescape(span_on(inner, shape, text), &u);
    }
    if (ok && u.oom)
      return free(u.p), free(args.p), osmos_fail(err, "out of memory");
    if (ok)
    {
      key = span_on(key, shape, text);
      json_puts(&args, n ? ", " : ""), json_dump_string(&args, key.p, key.n), json_puts(&args, ": ");
      chat_arg_value(&args, raw.p, raw.n, chat_arg_schema(tools, fn.p, fn.n, key.p, key.n));
      names[n++] = key;
    }
    free(u.p);
  }
  if (!ok)
    return free(args.p), osmos_fail(err, "a tool call's param malformed, unclosed (a param or a CDATA), or repeated");
  json_puts(&args, "}");
  if (!cspan_take(rest, "</function>"))
    return free(args.p), osmos_fail(err, "a tool call not closed by </function>");
  if (args.oom)
    return free(args.p), osmos_fail(err, "out of memory");
  chat_emit_call(calls, fn.p, fn.n, args.p, args.n);
  free(args.p);
  return true;
}

bool mchat_parse_shaped(const char *text, const char *shape, size_t len, ChatMode mode, const Json *tools,
                        JsonBuf *out, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!text || !shape || !out)
    return osmos_fail(err, "no completion or output");
  const size_t en = strlen(MCHAT_EOS);
  if (len < en || memcmp(shape + len - en, MCHAT_EOS, en))
    return osmos_fail(err, "%s", "no end of turn (" MCHAT_EOS ")");
  Span body = {shape, len - en}, reasoning = {"", 0};
  if (memmem(body.p, body.n, MCHAT_EOS, en) || !cspan_clean(body, mchat_refused))
    return osmos_fail(err, "a special token in the completion's text");
  if (mode == CHAT_THINKING && !cspan_upto(&body, "</think>", &reasoning))
    return osmos_fail(err, "no </think> in a thinking completion");
  const char *at = memmem(body.p, body.n, "<function", 9);
  Span content = {body.p, at ? (size_t)(at - body.p) : body.n}, rest = cspan_past(body, content.n);
  content = span_on(qchat_trim(content), shape, text), reasoning = span_on(qchat_trim(reasoning), shape, text);
  JsonBuf calls = {0};
  json_puts(&calls, "[");
  for (size_t k = 0; rest.n; k++)
  {
    json_puts(&calls, k ? ", " : "");
    if (!call(&rest, tools && tools->type == JSON_ARRAY ? tools : NULL, &calls, shape, text, err))
      return free(calls.p), false;
    while (rest.n && *rest.p == '\n')
      rest = cspan_past(rest, 1);
    if (rest.n && !cspan_starts(rest, "<function"))
      return free(calls.p), osmos_fail(err, "text after the tool calls");
  }
  json_puts(&calls, "]");
  if (calls.oom)
    return free(calls.p), osmos_fail(err, "out of memory");
  chat_emit_assistant(out, content.p, content.n, reasoning.p, reasoning.n, calls.p, calls.n);
  free(calls.p);
  return !out->oom || osmos_fail(err, "out of memory");
}

bool mchat_parse(const char *text, size_t len, ChatMode mode, const Json *tools, JsonBuf *out, char err[OSMOS_ERR])
{
  return mchat_parse_shaped(text, text, len, mode, tools, out, err);
}
