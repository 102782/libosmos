/* internal tokenizer layout shared between tokenizer.c (lifecycle/lookup) and tokenizer_encode.c (encode/defuse) */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "bpe.h"
#include "osmos/text/tokenizer.h"

/* llama.cpp's token types (tokenizer.ggml.token_type) */
enum { TOK_TYPE_NORMAL = 1, TOK_TYPE_UNKNOWN = 2, TOK_TYPE_CONTROL = 3, TOK_TYPE_USER = 4 };

struct Tokenizer
{
  Bpe *bpe;
  int32_t n;
  uint8_t *type;
  char **text;         /* each token's text (its own copies) */
  int32_t *special;    /* the special tokens, the longest text first (ties: the lower id) */
  size_t *special_len; /* cached strlen(text[special[k]]) */
  int32_t n_special;
  uint32_t spec_off[257]; /* CSR offsets into spec_by_lead by first byte (longest-first within each bucket) */
  int32_t *spec_by_lead;  /* indices k into t->special[] grouped by (unsigned char)text[special[k]][0] */
  uint8_t lead_mask[256]; /* 1 iff at least one non-empty special token begins with byte b */
  bool has_single_lead;   /* true iff all non-empty special tokens share single_lead (fast memchr path) */
  unsigned char single_lead;
  int64_t (*split)(const uint32_t *cp, size_t n, size_t *cuts); /* the pre-tokenizer's (pretok.h) */
  bool ignore_merges; /* a pre-token the vocabulary holds whole taken so (lfm2 & qwen4) */
};
