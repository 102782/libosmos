/* an adapter's format told by a fixed rule list, its loader, the checks every format shares (osmos/recur/spec.h) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "recur_impl.h"

#define RECUR_RULES "a directory holding loop.json (R5-A), or a .safetensors checkpoint whose .json beside it says " \
                    "\"version\": 3 (alesha-v3) or \"version\": \"loop4-hc-...\" (Loop4-HC)"

bool recur_site_on(const RecurModel *m, uint32_t k, int l)
{
  return m && k < m->n_sites && l >= 0 && l < m->n_layers && (!m->site[k].kinds || (m->site[k].kinds & m->kind[l]));
}

int recur_site_of(const RecurModel *m, const char *name)
{
  for (uint32_t i = 0; m && i < m->n_sites; i++)
    if (!strcmp(m->site[i].name, name))
      return (int)i;
  return -1;
}

bool recur_core_fits(const RecurSpec *s, const RecurModel *m, const char *file, char *err)
{
  if (s->core_start < 1 || s->core_end <= s->core_start || s->core_end > m->n_layers)
    return osmos_fail(err, "%s/%s: core: [%d, %d) not inside the model's %d layers past the first", s->dir, file,
                      s->core_start, s->core_end, m->n_layers);
  char why[OSMOS_ERR] = "";
  if (m->repeatable && !m->repeatable(m->fam, s->core_start, s->core_end, why))
    return osmos_fail(err, "%s/%s: core: %s", s->dir, file, why);
  return true;
}

/* a checkpoint file's format by its sidecar's "version" (alesha-v3, Loop4-HC): RECUR_FMT_*, or -1 (why in err) */
static int sidecar_format(const Json *j, const char *dir, const char *side, char *err)
{
  const Json *v = json_get(j, "version");
  const bool v3 = v && v->type == JSON_INT && !strcmp(v->s, "3");
  const bool hc = v && v->type == JSON_STRING && !strncmp(v->s, "loop4-hc", 8);
  if (v3 || hc)
    return v3 ? RECUR_FMT_V3 : RECUR_FMT_L4HC;
  return osmos_fail(err, "%s/%s: version: not one this build knows (%s)", dir, side, RECUR_RULES), -1;
}

/* the checks every format shares, past its loader */
static bool shared(const RecurSpec *s, const RecurModel *m, char *err)
{
  if (!recur_core_fits(s, m, s->format == RECUR_FMT_R5A ? "loop.json" : s->ident[1], err))
    return false;
  if (s->hc != m->hc || s->d != m->d)
    return osmos_fail(err, "%s: streams %u of %u, the model's %u of %u", s->dir, s->hc, s->d, m->hc, m->d);
  if (s->trained < 2 || s->trained > RECUR_PASSES_MAX)
    return osmos_fail(err, "%s: trained for %d passes (2 .. %d)", s->dir, s->trained, RECUR_PASSES_MAX);
  return true;
}

RecurSpec *recur_spec_open(const char *path, const RecurModel *m, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!path || !m || !m->n_layers || m->n_layers > RECUR_LAYERS_MAX || m->n_sites > RECUR_SITES_MAX)
    return osmos_fail(err, "recur: no adapter, or no model it can run on"), NULL;
  struct stat st;
  if (stat(path, &st))
    return osmos_fail(err, "%s: not there", path), NULL;
  if (!S_ISDIR(st.st_mode))
  {
    const size_t n = strlen(path), ext = strlen(".safetensors");
    if (n >= RECUR_PATH_MAX)
      return osmos_fail(err, "%s: a path past %d bytes", path, RECUR_PATH_MAX - 1), NULL;
    if (n <= ext || strcmp(path + n - ext, ".safetensors"))
      return osmos_fail(err, "%s: not an adapter this build knows (%s)", path, RECUR_RULES), NULL;
    RecurSpec *s = calloc(1, sizeof *s);
    if (!s)
      return osmos_fail(err, "out of memory"), NULL;
    char name[RECUR_PATH_MAX], side[RECUR_PATH_MAX];
    Json *root = recur_sidecar(s, path, name, side, err);
    if (!root)
      return recur_spec_close(s), NULL;
    const int f = sidecar_format(root, s->dir, side, err);
    if (f < 0)
      return json_free(root), recur_spec_close(s), NULL;
    if (strcmp(m->arch, "qwen4exp")) /* (both formats' adapters are Qwen4's and Qwen3.8-Flash-Next's) */
      return json_free(root), recur_spec_close(s),
             osmos_fail(err, "%s: %s - an adapter for qwen4exp models, not %s", path,
                        f == RECUR_FMT_V3 ? "alesha-v3 (version 3)" : "Loop4-HC", m->arch),
             NULL;
    const bool ok =
        (f == RECUR_FMT_V3 ? recur_v3_read(s, m, path, root, name, side, err)
                           : recur_l4hc_read(s, m, path, root, name, side, err)) &&
        shared(s, m, err);
    json_free(root);
    if (!ok)
      return recur_spec_close(s), NULL;
    return s;
  }
  char loop[RECUR_PATH_MAX];
  if (!recur_join(loop, path, "loop.json", err))
    return NULL;
  if (stat(loop, &st))
    return osmos_fail(err, "%s: not an adapter this build knows (%s)", path, RECUR_RULES), NULL;
  RecurSpec *s = calloc(1, sizeof *s);
  if (!s)
    return osmos_fail(err, "out of memory"), NULL;
  if (snprintf(s->dir, sizeof s->dir, "%s", path) >= (int)sizeof s->dir)
    return osmos_fail(err, "%s: a path past %d bytes", path, RECUR_PATH_MAX - 1), recur_spec_close(s), NULL;
  if (!recur_r5a_read(s, m, err))
    return recur_spec_close(s), NULL;
  return s;
}

void recur_spec_close(RecurSpec *s)
{
  if (!s)
    return;
  for (int i = 0; i < s->n_files; i++)
    gguf_destroy(s->file[i]);
  free(s->lora);
  free(s);
}
