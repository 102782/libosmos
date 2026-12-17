#define _GNU_SOURCE /* memmem */
#include <string.h>

#include "osmos/err.h"
#include "osmos/text/chat_lfm3.h"
#include "osmos/text/chat_qwen.h"

/* LFM3 completion parser (osmos/text/chat_lfm3.h): enforces LFM3's refused special tokens, then delegates to qchat */

const char *const lchat_refused[] = {"<|im_start|>", LCHAT_EOS, LCHAT_BOS, "<|endoftext|>", NULL};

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
