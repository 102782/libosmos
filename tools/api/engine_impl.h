#pragma once
/* internal helpers shared between engine.c (process/send lifecycle) and engine_reader.c (stdout protocol reader) */
#include "api.h"

#define ENGINE_LINE_MAX (4u << 20) /* cap accumulated stdout line from engine (fail closed on runaway line) */

void engine_end_locked(Engine *e, Run *r, const char *finish, const char *why);
Run *engine_find_locked(Engine *e, long long rid);
void *engine_reader_main(void *arg);
