/* CL100K-family pre-tokenizers (pretok.h): Qwen3.5/Qwen4, Llama-3/LFM2, and MiniCPM5 */
#include "pretok_impl.h"

/* Qwen3.5 / Qwen4: letters + marks together, single-digit runs */
static size_t match_qwen35(PretokText t, size_t i) { return pt_match_cl100k(t, i, true, 1); }

int64_t pretok_split_qwen35(const uint32_t *cp, size_t n, size_t *cuts) { return pt_split(cp, n, cuts, match_qwen35); }

/* Llama-3 / LFM2: letters alone, digits in runs of three */
static size_t match_llama3(PretokText t, size_t i) { return pt_match_cl100k(t, i, false, 3); }

int64_t pretok_split_llama3(const uint32_t *cp, size_t n, size_t *cuts) { return pt_split(cp, n, cuts, match_llama3); }

/* MiniCPM5: \p{N}{1,3} isolated first, then CL100K/Llama-3 over each non-digit piece on its own */
int64_t pretok_split_minicpm5(const uint32_t *cp, size_t n, size_t *cuts)
{
  const PretokText all = {cp, n};
  size_t k = 0;
  cuts[0] = 0;
  for (size_t i = 0; i < n;)
  {
    size_t e = i;
    if (pt_number(all, i))
    {
      while (e < i + 3 && pt_number(all, e))
        e++;
      cuts[++k] = i = e;
      continue;
    }
    while (e < n && !pt_number(all, e))
      e++;
    const PretokText piece = {cp + i, e - i};
    for (size_t j = 0; j < piece.n;)
      cuts[++k] = i + (j = pt_match_cl100k(piece, j, false, 3));
    i = e;
  }
  return (int64_t)k;
}
