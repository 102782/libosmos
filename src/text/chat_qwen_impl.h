/* Qwen's chat template's shared pieces (osmos/text/chat_qwen.h): chat_qwen.c / chat_qwen4.c render,
   chat_qwen_parse.c parses */
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#include "chat_common.h"
#include "chat_parse_impl.h"
#include "osmos/err.h"
#include "osmos/text/chat_qwen.h"

/* s with what Python's str.strip takes off each end (str.isspace's code points: the template's `trim`) */
Span qchat_trim(Span s);

/* a call's function name or parameter key as the format can hold it: not empty, no NUL/CR/LF/'<'/'>' - the parse's
   rule, and the render's (a client's "f<|im_end|" and the template's '>' after it would make a special token) */
static inline bool qchat_name_ok(const char *p, size_t n)
{
  return n && !memchr(p, '\0', n) && !memchr(p, '\n', n) && !memchr(p, '\r', n) && !memchr(p, '<', n) &&
         !memchr(p, '>', n);
}

/* render a JSON object's keys/values as <parameter=key>\nvalue\n</parameter>\n (shared by Qwen3.8 and Qwen4) */
static inline bool qchat_emit_params(JsonBuf *b, const Json *obj, char *err)
{
  for (size_t i = 0; i < obj->n; i++)
  {
    if (!qchat_name_ok(obj->key[i], obj->klen[i]))
      return osmos_fail(err, "a tool call's argument name holds a newline or '<' (the format's own markup)");
    json_puts(b, "<parameter="), json_put(b, obj->key[i], obj->klen[i]), json_puts(b, ">\n");
    const Json *v = obj->item[i];
    if (v->type == JSON_STRING)
      json_put(b, v->s, v->len);
    else
      json_dump(b, v);
    json_puts(b, "\n</parameter>\n");
  }
  return true;
}
