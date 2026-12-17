#pragma once
/* internal helpers shared between engine.c (lifecycle/pipe), engine_cmd.c (IMG/GEN/STOP), and engine_reader.c (stdout) */
#include "api.h"

#define ENGINE_LINE_MAX (4u << 20) /* cap accumulated stdout line from engine (fail closed on runaway line) */
#define ENGINE_QUIT_WRITE_MS 1000  /* bounded write timeout for QUIT\n / STOP so wedged child never deadlocks */
#define ENGINE_WRITE_MS 30000      /* bounded total write timeout for GEN / IMG lines */
#define ENGINE_POLL_SLICE_MS 50    /* poll slice so e->quitting wakes blocked writers promptly */

void engine_end_locked(Engine *e, Run *r, const char *finish, const char *why);
void engine_end(Engine *e, Run *r, const char *finish, const char *why);
Run *engine_find_locked(Engine *e, long long rid);
bool engine_send_msg(Engine *e, const char *msg, size_t w, int timeout_ms, bool allow_during_quit);
void *engine_reader_main(void *arg);
