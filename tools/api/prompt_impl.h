/* Internal defuse helpers shared between prompt_defuse.c and prompt.c */
#pragma once

#include <stdbool.h>
#include <stddef.h>

#include "api.h"

bool prompt_needs_defuse(const Json *j, const Tokenizer *t, bool in_call, bool join_str);
size_t prompt_defuse_json(Json *j, const Tokenizer *t, size_t *rem, bool in_call, bool *oom, bool *budget_fail);
