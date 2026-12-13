#pragma once
/* POST /v1/chat/completions, its halves: prompt.c (defusing, rendering, tokenizing, mark, prompt hash), chat.c
   (vision staging, limit check, dispatch), and reply.c (streaming/whole reply, parse, usage, timings) */
#include <stdbool.h>
#include <stddef.h>

#include "answer.h"
#include "api.h"

void reply_make_boot_tag(char out[16]);
void reply_fail(const Http *h, bool stream, const char *why, const JsonBuf *completion, const char *eos);
void reply_fail_at(const Http *h, int status, bool stream, const char *why, const char *param, const char *code,
                   const JsonBuf *completion, const char *eos);
void reply_loop_head(char *out, size_t cap, const Answer *s);
Json *reply_message(const Answer *s, const Request *rq, const char *boot_tag, long long rid, bool *parsed,
                    char err[OSMOS_ERR]);
bool reply_more(Api *a, Run *r, size_t *seen, Answer *s);
void reply_stream_end(Answer *s, const Request *rq, const Run *r, const Json *m, size_t prompt_n);
void reply_whole(Answer *s, const Run *r, const Json *m, size_t prompt_n);

#define WAIT_MS 500      /* how often a waiting request polls for client disconnect */
#define KEEPALIVE_MS 15000 /* SSE keep-alive comment interval when no bytes have been flushed */
