#define _GNU_SOURCE
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "chat_args.h"
#include "chat_qwen_impl.h"
#include "osmos/err.h"

/* a completion read back as the message the template would render it from (osmos/text/chat_qwen.h): the reasoning
   before </think>, the content before the first <tool_call>, each call's parameters typed by its tool's schema */

#define MAX_PARAMS 64 /* a call's parameters read at most - more refused, not cut (a tool schema's are a handful) */

const char *const qchat_refused[] = {"<|im_start|>", QCHAT_EOS, "<|endoftext|>", NULL};

static Span lstrip(Span s) /* the format's own whitespace between its tags */
{
  while (s.n && strchr(" \t\r\n", *s.p))
    s.p++, s.n--;
  return s;
}

/* rest past lit (after whitespace), or false */
static bool take_ws(Span *rest, const char *lit)
{
  Span r = lstrip(*rest);
  if (!cspan_take(&r, lit))
    return false;
  *rest = r;
  return true;
}

/* map a slice of shape to the corresponding slice of text without cross-allocation pointer subtraction UB */
static inline Span span_on(const char *text, const char *shape, Span s)
{
  return (Span){text + (size_t)(s.p - shape), s.n};
}

/* one <tool_call> block from rest: its call's JSON into calls */
static bool call(Span *rest, const Json *tools, JsonBuf *calls, const char *text, const char *shape, char *err)
{
  Span fn, names[MAX_PARAMS];
  if (!take_ws(rest, QCHAT_CALL_OPEN) || !take_ws(rest, "<function=") || !cspan_upto(rest, ">", &fn) ||
      !qchat_name_ok(fn.p, fn.n))
    return osmos_fail(err, "a tool call's <tool_call><function=name> malformed");
  fn = span_on(text, shape, fn);
  JsonBuf args = {0};
  size_t n = 0;
  json_puts(&args, "{");
  for (Span r = lstrip(*rest); cspan_starts(r, "<parameter="); r = lstrip(*rest))
  {
    Span name, raw;
    *rest = cspan_past(r, strlen("<parameter="));
    bool ok = cspan_upto(rest, ">", &name) && qchat_name_ok(name.p, name.n) && cspan_upto(rest, "</parameter>", &raw) &&
              n < MAX_PARAMS;
    if (ok)
      name = span_on(text, shape, name), raw = span_on(text, shape, raw);
    for (size_t i = 0; ok && i < n; i++)
      ok = !(names[i].n == name.n && !memcmp(names[i].p, name.p, name.n));
    if (!ok)
      return free(args.p), osmos_fail(err, "a tool call's parameter malformed, repeated or past the most read");
    if (raw.n && raw.p[0] == '\n')
      raw.p++, raw.n--;
    if (raw.n && raw.p[raw.n - 1] == '\n')
      raw.n--;
    json_puts(&args, n ? ", " : ""), json_dump_string(&args, name.p, name.n), json_puts(&args, ": ");
    chat_arg_value(&args, raw.p, raw.n, chat_arg_schema(tools, fn.p, fn.n, name.p, name.n));
    names[n++] = name;
  }
  json_puts(&args, "}");
  if (!take_ws(rest, "</function>") || !take_ws(rest, "</tool_call>"))
    return free(args.p), osmos_fail(err, "a tool call not closed by </function></tool_call>");
  chat_emit_call(calls, fn.p, fn.n, args.p, args.n);
  const bool oom = args.oom;
  free(args.p);
  return !oom || osmos_fail(err, "out of memory");
}

bool qchat_parse(const char *text, size_t len, ChatMode mode, const Json *tools, JsonBuf *out, char err[OSMOS_ERR])
{
  return qchat_parse_shaped(text, text, len, mode, tools, out, err);
}

bool qchat_parse_shaped(const char *text, const char *shape, size_t len, ChatMode mode, const Json *tools,
                        JsonBuf *out, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!text || !shape || !out)
    return osmos_fail(err, "no completion or output");
  const size_t en = strlen(QCHAT_EOS);
  if (len < en || memcmp(shape + len - en, QCHAT_EOS, en))
    return osmos_fail(err, "%s", "no end of turn (" QCHAT_EOS ")");
  Span body = {shape, len - en}, reasoning = {shape, 0};
  if (!cspan_clean(body, qchat_refused))
    return osmos_fail(err, "a special token in the completion's text");
  if (mode == CHAT_THINKING && !cspan_upto(&body, QCHAT_THINK_END, &reasoning))
    return osmos_fail(err, "%s", "no " QCHAT_THINK_END " in a thinking completion");
  const char *at = memmem(body.p, body.n, QCHAT_CALL_OPEN, strlen(QCHAT_CALL_OPEN));
  Span content = {body.p, at ? (size_t)(at - body.p) : body.n};
  Span rest = cspan_past(body, content.n);
  content = span_on(text, shape, qchat_trim(content));
  reasoning = reasoning.n ? span_on(text, shape, qchat_trim(reasoning)) : (Span){"", 0};
  JsonBuf calls = {0};
  json_puts(&calls, "[");
  for (size_t k = 0; lstrip(rest).n; k++)
  {
    json_puts(&calls, k ? ", " : "");
    if (!call(&rest, tools && tools->type == JSON_ARRAY ? tools : NULL, &calls, text, shape, err))
      return free(calls.p), false;
  }
  json_puts(&calls, "]");
  chat_emit_assistant(out, content.p, content.n, reasoning.p, reasoning.n, calls.p, calls.n);
  const bool oom = calls.oom || out->oom;
  free(calls.p);
  return !oom || osmos_fail(err, "out of memory");
}
