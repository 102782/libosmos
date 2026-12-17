/* shared RFC 3629 UTF-8 codec for src/text (json.c, tokenizer_encode.c); pretok keeps llama.cpp's laxer decode (pretok.c) */
#pragma once

#include <stddef.h>
#include <stdint.h>

/* decode one valid UTF-8 sequence at p[0..left): returns byte length 1..4 and sets *cp, or returns 0 on invalid
   UTF-8 (truncated, non-shortest/overlong, surrogate U+D800..U+DFFF, or > U+10FFFF) */
static inline size_t utf8_decode(const unsigned char *p, size_t left, uint32_t *cp)
{
  if (!p || !left)
    return 0;
  const unsigned char b = p[0];
  if (b < 0x80)
  {
    if (cp)
      *cp = b;
    return 1;
  }
  const size_t n = (b & 0xE0) == 0xC0 ? 2 : (b & 0xF0) == 0xE0 ? 3 : (b & 0xF8) == 0xF0 ? 4 : 0;
  if (!n || n > left)
    return 0;
  uint32_t c = b & (0x7Fu >> n);
  for (size_t i = 1; i < n; i++)
  {
    if ((p[i] & 0xC0) != 0x80)
      return 0;
    c = (c << 6) | (p[i] & 0x3Fu);
  }
  static const uint32_t least[5] = {0, 0, 0x80, 0x800, 0x10000};
  if (c < least[n] || (c >= 0xD800 && c <= 0xDFFF) || c > 0x10FFFF)
    return 0;
  if (cp)
    *cp = c;
  return n;
}

/* encode one valid Unicode scalar value c (<= U+10FFFF) into o[0..3]: returns byte length 1..4 */
static inline size_t utf8_encode(char *o, uint32_t c)
{
  if (c < 0x80)
    return o[0] = (char)c, 1;
  if (c < 0x800)
    return o[0] = (char)(0xC0 | (c >> 6)), o[1] = (char)(0x80 | (c & 0x3F)), 2;
  if (c < 0x10000)
    return o[0] = (char)(0xE0 | (c >> 12)), o[1] = (char)(0x80 | ((c >> 6) & 0x3F)),
           o[2] = (char)(0x80 | (c & 0x3F)), 3;
  o[0] = (char)(0xF0 | (c >> 18)), o[1] = (char)(0x80 | ((c >> 12) & 0x3F));
  o[2] = (char)(0x80 | ((c >> 6) & 0x3F)), o[3] = (char)(0x80 | (c & 0x3F));
  return 4;
}
