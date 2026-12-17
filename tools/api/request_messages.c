/* Budget-bounded JSON constructors/cloners and non-DeepSeek message canonicalization (request.h):
   `reasoning` -> `reasoning_content`, `developer` -> `system`, JSON-string tool arguments parsed into objects */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api.h"
#include "api_util.h"
#include "osmos/err.h"
#include "request.h"

static bool spend(size_t *rem, size_t n, bool *budget_hit)
{
  if (n > *rem)
  {
    if (budget_hit)
      *budget_hit = true;
    return false;
  }
  *rem -= n;
  return true;
}

char *json_dup_key(const char *s, size_t len, size_t *rem, bool *budget_hit)
{
  if (!spend(rem, len + 1, budget_hit))
    return NULL;
  char *p = malloc(len + 1);
  if (!p)
    return NULL;
  memcpy(p, s, len);
  p[len] = 0;
  return p;
}

Json *json_new_string(const char *s, size_t len, size_t *rem, bool *budget_hit)
{
  if (!spend(rem, sizeof(Json) + len + 1, budget_hit))
    return NULL;
  Json *j = calloc(1, sizeof *j);
  char *p = j ? malloc(len + 1) : NULL;
  if (!j || !p)
    return free(j), free(p), NULL;
  j->type = JSON_STRING, j->s = p, j->len = len;
  if (len)
    memcpy(p, s, len);
  p[len] = 0;
  return j;
}

Json *json_new_container(JsonType type, size_t n, size_t *rem, bool *budget_hit)
{
  const size_t each = sizeof(Json *) + (type == JSON_OBJECT ? sizeof(char *) + sizeof(size_t) : 0);
  if (n && each > SIZE_MAX / n)
    return (budget_hit ? (*budget_hit = true) : false), NULL;
  if (!spend(rem, sizeof(Json) + n * each, budget_hit))
    return NULL;
  Json *j = calloc(1, sizeof *j);
  if (!j)
    return NULL;
  j->type = type;
  if (!n)
    return j;
  j->item = calloc(n, sizeof *j->item);
  if (type == JSON_OBJECT)
    j->key = calloc(n, sizeof *j->key), j->klen = calloc(n, sizeof *j->klen);
  if (!j->item || (type == JSON_OBJECT && (!j->key || !j->klen)))
    return json_free(j), NULL;
  return j;
}

bool json_obj_put(Json *o, const char *k, size_t kl, Json *v, size_t *rem, bool *budget_hit)
{
  if (!v)
    return false;
  const size_t at = o->n;
  o->key[at] = json_dup_key(k, kl, rem, budget_hit);
  if (!o->key[at])
    return json_free(v), false;
  o->klen[at] = kl, o->item[at] = v, o->n = at + 1;
  return true;
}

/* append one owned string entry to an already-constructed JSON_OBJECT (used by reply_message for call IDs) */
bool json_obj_append_str(Json *o, const char *k, size_t kl, const char *v, size_t vl)
{
  if (!o || o->type != JSON_OBJECT)
    return false;
  Json **item = realloc(o->item, (o->n + 1) * sizeof *item);
  if (item)
    o->item = item;
  char **key = realloc(o->key, (o->n + 1) * sizeof *key);
  if (key)
    o->key = key;
  size_t *klen = realloc(o->klen, (o->n + 1) * sizeof *klen);
  if (klen)
    o->klen = klen;
  if (!item || !key || !klen)
    return false;
  size_t rem = SIZE_MAX;
  Json *val = json_new_string(v, vl, &rem, NULL);
  return json_obj_put(o, k, kl, val, &rem, NULL);
}

void json_msg_reasoning_flags(const Json *m, bool *has_rc, bool *drop_rc)
{
  const Json *rc = json_get(m, "reasoning_content");
  *has_rc = rc && rc->type != JSON_NULL && !(rc->type == JSON_STRING && !rc->len);
  *drop_rc = !*has_rc && rc && json_get(m, "reasoning") != NULL;
}

Json *json_clone_within(const Json *j, size_t *rem, bool *budget_hit)
{
  if (!j)
    return NULL;
  if (j->type == JSON_ARRAY || j->type == JSON_OBJECT)
  {
    Json *c = json_new_container(j->type, j->n, rem, budget_hit);
    if (!c)
      return NULL;
    for (size_t i = 0; i < j->n; i++)
    {
      Json *child = json_clone_within(j->item[i], rem, budget_hit);
      if (j->type == JSON_OBJECT)
      {
        if (!json_obj_put(c, j->key[i], j->klen[i], child, rem, budget_hit))
          return json_free(c), NULL;
      }
      else
      {
        if (!child)
          return json_free(c), NULL;
        c->item[c->n++] = child;
      }
    }
    return c;
  }
  const size_t need = sizeof(Json) + (j->s ? j->len + 1 : 0);
  if (!spend(rem, need, budget_hit))
    return NULL;
  Json *c = calloc(1, sizeof *c);
  if (!c)
    return NULL;
  *c = (Json){.type = j->type, .len = j->len, .f = j->f};
  if (j->s)
  {
    c->s = malloc(j->len + 1);
    if (!c->s)
      return free(c), NULL;
    memcpy(c->s, j->s, j->len + 1);
  }
  return c;
}

static Json *clone_arguments(const Json *a, size_t *rem, bool *budget_hit, char *err)
{
  if (a->type != JSON_STRING)
    return json_clone_within(a, rem, budget_hit);
  if (api_all_ascii_ws(a->s, a->len))
    return json_new_container(JSON_OBJECT, 0, rem, budget_hit);
  char jerr[OSMOS_ERR] = "";
  size_t used = 0;
  Json *o = json_parse_within(a->s, a->len, *rem, &used, jerr);
  if (!o)
    return osmos_fail(err, "tool_calls: a call's arguments: %s", jerr), NULL;
  *rem = used <= *rem ? *rem - used : 0;
  if (o->type != JSON_OBJECT)
    return json_free(o), osmos_fail(err, "tool_calls: a call's arguments are not a JSON object"), NULL;
  return o;
}

typedef Json *(*Transform)(const Json *v, size_t *rem, bool *budget_hit, char *err);

static Json *clone_object_key(const Json *o, const char *key, Transform fn, size_t *rem, bool *budget_hit, char *err)
{
  Json *c = json_new_container(JSON_OBJECT, o->n, rem, budget_hit);
  if (!c)
    return NULL;
  for (size_t i = 0; i < o->n; i++)
  {
    Json *val = json_eq(o->key[i], o->klen[i], key) ? fn(o->item[i], rem, budget_hit, err)
                                                    : json_clone_within(o->item[i], rem, budget_hit);
    if (!json_obj_put(c, o->key[i], o->klen[i], val, rem, budget_hit))
      return json_free(c), NULL;
  }
  return c;
}

static Json *clone_function(const Json *f, size_t *rem, bool *budget_hit, char *err)
{
  return f->type != JSON_OBJECT ? json_clone_within(f, rem, budget_hit)
                                : clone_object_key(f, "arguments", clone_arguments, rem, budget_hit, err);
}

static Json *clone_one_call(const Json *c, size_t *rem, bool *budget_hit, char *err)
{
  if (c->type != JSON_OBJECT)
    return json_clone_within(c, rem, budget_hit);
  return json_get(c, "function") ? clone_object_key(c, "function", clone_function, rem, budget_hit, err)
                                 : clone_object_key(c, "arguments", clone_arguments, rem, budget_hit, err);
}

static Json *clone_calls(const Json *list, size_t *rem, bool *budget_hit, char *err)
{
  if (list->type != JSON_ARRAY)
    return json_clone_within(list, rem, budget_hit);
  Json *arr = json_new_container(JSON_ARRAY, list->n, rem, budget_hit);
  if (!arr)
    return NULL;
  for (size_t i = 0; i < list->n; i++)
  {
    arr->item[i] = clone_one_call(list->item[i], rem, budget_hit, err);
    if (!arr->item[i])
      return json_free(arr), NULL;
    arr->n = i + 1;
  }
  return arr;
}

/* strip null media keys (image/image_url/video/video_url: null) serialized by typed OpenAI SDKs on non-media parts */
static bool drop_null_media_key(const Json *o, size_t i)
{
  const Json *v = o->item[i];
  if (!v || v->type != JSON_NULL)
    return false;
  const char *k = o->key[i];
  const size_t kl = o->klen[i];
  if (!json_eq(k, kl, "image") && !json_eq(k, kl, "image_url") && !json_eq(k, kl, "video") &&
      !json_eq(k, kl, "video_url"))
    return false;
  const Json *t = json_get(o, "type");
  return !(t && t->type == JSON_STRING &&
           (json_eq(t->s, t->len, "image") || json_eq(t->s, t->len, "image_url") || json_eq(t->s, t->len, "video") ||
            json_eq(t->s, t->len, "video_url")));
}

static Json *clone_content_part(const Json *p, size_t *rem, bool *budget_hit)
{
  if (!p || p->type != JSON_OBJECT)
    return json_clone_within(p, rem, budget_hit);
  size_t count = 0;
  for (size_t i = 0; i < p->n; i++)
    if (!drop_null_media_key(p, i))
      count++;
  if (count == p->n)
    return json_clone_within(p, rem, budget_hit);
  Json *c = json_new_container(JSON_OBJECT, count, rem, budget_hit);
  if (!c)
    return NULL;
  for (size_t i = 0; i < p->n; i++)
    if (!drop_null_media_key(p, i) &&
        !json_obj_put(c, p->key[i], p->klen[i], json_clone_within(p->item[i], rem, budget_hit), rem, budget_hit))
      return json_free(c), NULL;
  return c;
}

static Json *clone_content(const Json *v, size_t *rem, bool *budget_hit)
{
  if (!v || v->type != JSON_ARRAY)
    return json_clone_within(v, rem, budget_hit);
  Json *arr = json_new_container(JSON_ARRAY, v->n, rem, budget_hit);
  if (!arr)
    return NULL;
  for (size_t i = 0; i < v->n; i++)
  {
    arr->item[i] = clone_content_part(v->item[i], rem, budget_hit);
    if (!arr->item[i])
      return json_free(arr), NULL;
    arr->n = i + 1;
  }
  return arr;
}

static Json *clone_message(const Json *m, size_t *rem, bool *budget_hit, char *err)
{
  bool has_rc = false, drop_rc = false;
  json_msg_reasoning_flags(m, &has_rc, &drop_rc);
  size_t count = 0;
  for (size_t i = 0; i < m->n; i++)
  {
    const bool reasoning = json_eq(m->key[i], m->klen[i], "reasoning");
    if ((reasoning && has_rc) || (drop_rc && json_eq(m->key[i], m->klen[i], "reasoning_content")))
      continue;
    count++;
  }
  Json *c = json_new_container(JSON_OBJECT, count, rem, budget_hit);
  if (!c)
    return NULL;
  for (size_t i = 0; i < m->n; i++)
  {
    const bool reasoning = json_eq(m->key[i], m->klen[i], "reasoning");
    if ((reasoning && has_rc) || (drop_rc && json_eq(m->key[i], m->klen[i], "reasoning_content")))
      continue;
    const char *k = reasoning ? "reasoning_content" : m->key[i];
    const size_t kl = reasoning ? 17 : m->klen[i];
    Json *val = NULL;
    if (json_eq(m->key[i], m->klen[i], "role") && m->item[i]->type == JSON_STRING &&
        json_eq(m->item[i]->s, m->item[i]->len, "developer"))
      val = json_new_string("system", 6, rem, budget_hit);
    else if (json_eq(m->key[i], m->klen[i], "tool_calls"))
      val = clone_calls(m->item[i], rem, budget_hit, err);
    else if (json_eq(m->key[i], m->klen[i], "content"))
      val = clone_content(m->item[i], rem, budget_hit);
    else
      val = json_clone_within(m->item[i], rem, budget_hit);
    if (!json_obj_put(c, k, kl, val, rem, budget_hit))
      return json_free(c), NULL;
  }
  return c;
}

bool request_messages(const Json *msgs, size_t budget, Json **out, char err[OSMOS_ERR])
{
  size_t rem = budget ? budget : API_TREE_MAX;
  bool budget_hit = false;
  Json *arr = json_new_container(JSON_ARRAY, msgs->n, &rem, &budget_hit);
  if (!arr)
    return *out = NULL, osmos_fail(err, "%s", budget_hit ? "json: past its memory budget" : "out of memory");
  for (size_t i = 0; i < msgs->n; i++)
  {
    arr->item[i] = clone_message(msgs->item[i], &rem, &budget_hit, err);
    if (!arr->item[i])
    {
      json_free(arr), *out = NULL;
      return err[0] ? false : osmos_fail(err, "%s", budget_hit ? "json: past its memory budget" : "out of memory");
    }
    arr->n = i + 1;
  }
  *out = arr;
  return true;
}
