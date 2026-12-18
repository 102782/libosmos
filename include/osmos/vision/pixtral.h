#ifndef OSMOS_VISION_PIXTRAL_H
#define OSMOS_VISION_PIXTRAL_H
/* Pixtral 30L (Mistral 5) image resize, 2-D NeoX rotary tables (even=H, odd=W), and img_break/img_end interleaving */
#include <stdbool.h>
#include <stdint.h>

#include "osmos/err.h"

/* Downscale-only if max(H, W) > max_side keeping aspect ratio, ceil to factor = patch * merge, cap by max_pixels */
bool pixtral_resize(uint32_t height, uint32_t width, uint32_t factor, uint32_t max_side, uint64_t max_pixels,
                    uint32_t *h, uint32_t *w, char err[OSMOS_ERR]);

/* Pixtral 2-D RoPE tables: freqs[k] = theta^(-2k / head_dim), even k -> height (cos_h/sin_h), odd k -> width */
void pixtral_rope_tables(uint32_t head_dim, float theta, uint32_t n_pos, float *cos_h, float *sin_h, float *cos_w,
                         float *sin_w);

/* Interleave img_break after merged rows 0..hm-2 and img_end after row hm-1:
   in [hm * wm][dim] -> out [hm * (wm + 1)][dim] */
void pixtral_interleave(const float *in, uint32_t hm, uint32_t wm, uint32_t dim, const float *img_break,
                        const float *img_end, float *out);

#endif
