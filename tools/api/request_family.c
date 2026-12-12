/* Family-specific chat request readers (Qwen3.8, Qwen4, Hy4-flash, Inkling-2, LFM3, MiniCPM5): consolidates shared
   preserve_thinking / preserved_thinking alias parsing, NUL-free effort checks, and message/tool canonicalization */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api.h"
#include "dialect.h"
#include "osmos/err.h"
#include "osmos/text/chat_qwen.h"

/* accept preserve_thinking and preserved_thinking interchangeably across thinking families (refuse conflict) */
static bool read_preserve(const Json *body, bool *given, bool *val, char err[OSMOS_ERR])
{
  const Json *kw = json_get(body, "chat_template_kwargs");
  const Json *a = json_get(kw, "preserve_thinking"), *b = json_get(kw, "preserved_thinking");
  if (a && a->type != JSON_TRUE && a->type != JSON_FALSE && a->type != JSON_NULL)
    return osmos_fail(err, "chat_template_kwargs.preserve_thinking: true or false");
  if (b && b->type != JSON_TRUE && b->type != JSON_FALSE && b->type != JSON_NULL)
    return osmos_fail(err, "chat_template_kwargs.preserved_thinking: true or false");
  const bool ha = a && a->type != JSON_NULL, hb = b && b->type != JSON_NULL;
  if (ha && hb && a->type != b->type)
    return osmos_fail(err, "chat_template_kwargs: preserve_thinking and preserved_thinking disagree");
  *given = ha || hb;
  *val = ha ? (a->type == JSON_TRUE) : hb ? (b->type == JSON_TRUE) : false;
  return true;
}

static bool finish_family(const Json *body, Request *r, char err[OSMOS_ERR])
{
  const size_t budget = r->tree_budget ? r->tree_budget : API_TREE_MAX;
  if (!request_messages(json_get(body, "messages"), budget, &r->messages, err))
    return false;
  return request_tools(body, budget, &r->tools, err);
}

bool request_qwen(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR])
{
  (void)d;
  const Json *eff = request_effort(body);
  if (eff && eff->type != JSON_NULL && (eff->type != JSON_STRING || eff->len >= sizeof r->level || json_has_nul(eff)))
    return osmos_fail(err, "reasoning_effort: low, medium, high, xhigh or none");
  bool given = false, pval = false;
  if (!read_preserve(body, &given, &pval, err))
    return false;
  if (eff && eff->type == JSON_STRING)
  {
    if (r->mode == CHAT_THINKING)
      memcpy(r->level, eff->s, eff->len + 1);
    else if (!json_eq(eff->s, eff->len, "none") && !json_eq(eff->s, eff->len, "low") &&
             !json_eq(eff->s, eff->len, "medium") && !json_eq(eff->s, eff->len, "high") &&
             !json_eq(eff->s, eff->len, "xhigh"))
      return osmos_fail(err, "reasoning_effort: low, medium, high, xhigh or none");
  }
  r->preserve_given = given, r->preserve = given ? pval : r->preserve_default;
  return finish_family(body, r, err);
}

bool request_qwen4(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR])
{
  (void)d;
  const Json *eff = request_effort(body);
  const Json *et = json_get(json_get(body, "chat_template_kwargs"), "enable_thinking");
  if (et && et->type != JSON_TRUE && et->type != JSON_FALSE && et->type != JSON_NULL)
    return osmos_fail(err, "chat_template_kwargs.enable_thinking: true or false");
  bool given = false, pval = false;
  if (!read_preserve(body, &given, &pval, err))
    return false;
  if (eff && eff->type != JSON_NULL && (eff->type != JSON_STRING || eff->len >= sizeof r->level || json_has_nul(eff)))
    return osmos_fail(err, "reasoning_effort: xhigh, high, medium, low, minimal, off or none");
  if (eff && eff->type == JSON_STRING)
  {
    const bool off = json_eq(eff->s, eff->len, "off") || json_eq(eff->s, eff->len, "none");
    if (off)
    {
      if (et && et->type == JSON_TRUE)
        return osmos_fail(err, "conflict thinking settings: enable_thinking=true with reasoning_effort=%s", eff->s);
      r->mode = CHAT_PLAIN, r->level[0] = 0;
    }
    else
    {
      if (r->mode == CHAT_PLAIN)
        return osmos_fail(err, "conflict thinking settings: thinking disabled with reasoning_effort=%s", eff->s);
      const char *word =
          json_eq(eff->s, eff->len, "medium") ? "high" : json_eq(eff->s, eff->len, "minimal") ? "low" : NULL;
      if (word)
        snprintf(r->level, sizeof r->level, "%s", word);
      else
        memcpy(r->level, eff->s, eff->len + 1);
    }
  }
  r->preserve_given = given, r->preserve = given ? pval : r->preserve_default;
  return finish_family(body, r, err);
}

bool request_hy4(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR])
{
  const Json *eff = request_effort(body);
  if (eff && eff->type != JSON_NULL && (eff->type != JSON_STRING || eff->len >= sizeof r->level || json_has_nul(eff)))
  {
    char list[128] = "no_think, high, max";
    if (d && d->hy4 && d->hy4->efforts[0][0])
    {
      size_t w = 0;
      for (int i = 0; i < HCHAT_EFFORTS && d->hy4->efforts[i][0] && w + 20 < sizeof list; i++)
        w += (size_t)snprintf(list + w, sizeof list - w, "%s%s", i ? ", " : "", d->hy4->efforts[i]);
    }
    return osmos_fail(err, "reasoning_effort: %s or none", list);
  }
  bool given = false, pval = false;
  if (!read_preserve(body, &given, &pval, err))
    return false;
  if (eff && eff->type == JSON_STRING)
  {
    if (json_eq(eff->s, eff->len, "no_think"))
      r->mode = CHAT_PLAIN;
    else if (!json_eq(eff->s, eff->len, "none"))
      memcpy(r->level, eff->s, eff->len + 1);
  }
  if (given)
    r->preserve_given = true, r->preserve = pval;
  else if (r->preserve_set)
    r->preserve_given = true, r->preserve = r->preserve_default;
  return finish_family(body, r, err);
}

bool request_ink2(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR])
{
  (void)d;
  const Json *eff = request_effort(body);
  if (eff && eff->type != JSON_NULL)
  {
    if (eff->type == JSON_STRING)
    {
      if (json_has_nul(eff))
        return osmos_fail(err, "reasoning_effort: a name (none, minimal, low, medium, high, xhigh, max) or a number");
      const char *p = eff->s + qchat_space_lead(eff->s, eff->len), *q = eff->s + eff->len;
      q -= q > p ? qchat_space_trail(p, (size_t)(q - p)) : 0;
      static const char *const names[] = {"none", "minimal", "low", "medium", "high", "xhigh", "max"};
      bool ok = false;
      for (size_t i = 0; i < sizeof names / sizeof *names; i++)
        ok = ok || json_eq(p, (size_t)(q - p), names[i]);
      if (!ok)
        return osmos_fail(err, "reasoning_effort: a name (none, minimal, low, medium, high, xhigh, max) or a number");
    }
    else if (eff->type == JSON_INT || eff->type == JSON_FLOAT)
    {
      const double v = eff->type == JSON_INT ? strtod(eff->s, NULL) : eff->f;
      if (!isfinite(v) || v < 0.0 || v > 0.99)
        return osmos_fail(err, "reasoning_effort must be in [0.0, 0.99]");
    }
    else
      return osmos_fail(err, "reasoning_effort: a name (none, minimal, low, medium, high, xhigh, max) or a number");
  }
  static const Json off = {.type = JSON_STRING, .s = (char *)"none", .len = 4};
  if (r->mode == CHAT_PLAIN)
    eff = &off;
  if (eff && eff->type != JSON_NULL)
  {
    size_t rem = r->tree_budget ? r->tree_budget : API_TREE_MAX;
    bool budget_hit = false;
    r->effort_value = json_clone_within(eff, &rem, &budget_hit);
    if (!r->effort_value)
      return osmos_fail(err, "%s", budget_hit ? "json: past its memory budget" : "out of memory");
  }
  return finish_family(body, r, err);
}

bool request_lfm3(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR])
{
  (void)d;
  const Json *eff = request_effort(body);
  if (eff && eff->type != JSON_NULL &&
      (eff->type != JSON_STRING || (!json_eq(eff->s, eff->len, "none") && !json_eq(eff->s, eff->len, "high"))))
    return osmos_fail(err, "reasoning_effort: LFM3's template has no effort levels (high: thinking on, none: off)");
  bool given = false, pval = false;
  if (!read_preserve(body, &given, &pval, err))
    return false;
  r->preserve_given = given, r->preserve = given ? pval : r->preserve_default;
  return finish_family(body, r, err);
}

bool request_mc5(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR])
{
  (void)d;
  const Json *eff = request_effort(body);
  if (eff && eff->type != JSON_NULL &&
      (eff->type != JSON_STRING || (!json_eq(eff->s, eff->len, "none") && !json_eq(eff->s, eff->len, "high"))))
    return osmos_fail(err, "reasoning_effort: MiniCPM5's template has no effort levels (high: thinking on, none: off)");
  return finish_family(body, r, err);
}
