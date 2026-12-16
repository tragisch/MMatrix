/*
 * Copyright (c) 2026 @tragisch <https://github.com/tragisch>
 * SPDX-License-Identifier: MIT
 *
 * This file is part of a project licensed under the MIT License.
 * See the LICENSE file in the root directory for details.
 */

#include "st_conv.h"
#include "st_backend.h"
#include "st_batchnorm.h"
#include "st_dtype.h"
#include "st_pool.h"
#include "st_workspace.h"
#include "sm.h"

#if defined(USE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#endif

#include <log.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
#include <errno.h>
#include <math.h>
#include <omp.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

/* Thread-local: each thread records its own last-used backend. */
static _Thread_local const char *g_last_backend = "none";

/* ---- Weight prepack cache (stored in weight->extra) ---- */

typedef struct {
  float *data;       /* 64-byte aligned [patch_size, c_out] layout */
  size_t patch_size; /* c_in * k_h * k_w */
  size_t c_out;
} StWeightPack;

static void st_weight_pack_free(void *p) {
  StWeightPack *wp = (StWeightPack *)p;
  if (wp) {
    free(wp->data);
    free(wp);
  }
}

/// Retrieve or create the prepacked weight matrix [patch_size, c_out].
static const StWeightPack *st_weight_prepack(const FloatTensor *weight,
                                             size_t patch_size, size_t c_out) {
  /* Fast path: cache hit */
  StWeightPack *wp = (StWeightPack *)weight->extra;
  if (wp && wp->patch_size == patch_size && wp->c_out == c_out) {
    return wp;
  }

  /* Build repacked buffer (64-byte aligned). */
  const size_t alloc_bytes = patch_size * c_out * sizeof(float);
  void *raw = NULL;
  if (posix_memalign(&raw, 64, alloc_bytes) != 0) {
    return NULL;
  }
  float *data = (float *)raw;

  const size_t c_in = weight->shape[1];
  const size_t k_h = weight->shape[2];
  const size_t k_w = weight->shape[3];

  for (size_t co = 0; co < c_out; ++co) {
    for (size_t ci = 0; ci < c_in; ++ci) {
      for (size_t kh = 0; kh < k_h; ++kh) {
        for (size_t kw = 0; kw < k_w; ++kw) {
          const size_t k_idx = ((co * c_in + ci) * k_h + kh) * k_w + kw;
          const size_t row = ((ci * k_h) + kh) * k_w + kw;
          data[row * c_out + co] = weight->values[k_idx];
        }
      }
    }
  }

  wp = (StWeightPack *)calloc(1, sizeof(StWeightPack));
  if (!wp) {
    free(raw);
    return NULL;
  }
  wp->data = data;
  wp->patch_size = patch_size;
  wp->c_out = c_out;

  /* Cache into weight->extra (mutable cast — lazy init of derived data). */
  FloatTensor *w_mut = (FloatTensor *)weight;
  if (w_mut->extra && w_mut->extra_free) {
    w_mut->extra_free(w_mut->extra);
  }
  w_mut->extra = wp;
  w_mut->extra_free = st_weight_pack_free;

  return wp;
}

/*
 * AUTO routing defaults tuned against bench_st_ab_conv (3 MPS modes) and
 * bench_st_pipeline. Goal: admit medium/high-value 3x3 convs (e.g. ResNet s1)
 * while still keeping tiny workloads on CPU paths.
 */
static const double ST_CONV_MPS_MACS_THRESHOLD_DEFAULT = 1.0e8;
static const size_t ST_CONV_MPS_OUT_ELEMS_THRESHOLD_DEFAULT = 200000u;

static double g_mps_macs_threshold = ST_CONV_MPS_MACS_THRESHOLD_DEFAULT;
static size_t g_mps_out_elems_threshold =
    ST_CONV_MPS_OUT_ELEMS_THRESHOLD_DEFAULT;
/* Atomic flag: safe concurrent read of the "already initialised" state. */
static atomic_bool g_mps_thresholds_initialized = false;

bool st_conv_set_mps_thresholds(double macs_threshold,
                size_t out_elems_threshold);
void st_conv_get_mps_thresholds(double *out_macs_threshold,
                size_t *out_out_elems_threshold);
void st_conv_reload_mps_thresholds_from_env(void);

static bool st_parse_positive_double(const char *text, double *out_value) {
  if (text == NULL || out_value == NULL) {
    return false;
  }

  errno = 0;
  char *end = NULL;
  const double value = strtod(text, &end);
  if (errno != 0 || end == text || (end != NULL && *end != '\0')) {
    return false;
  }
  if (!isfinite(value) || value <= 0.0) {
    return false;
  }

  *out_value = value;
  return true;
}

static bool st_parse_positive_size_t(const char *text, size_t *out_value) {
  if (text == NULL || out_value == NULL) {
    return false;
  }

  errno = 0;
  char *end = NULL;
  const unsigned long long value = strtoull(text, &end, 10);
  if (errno != 0 || end == text || (end != NULL && *end != '\0')) {
    return false;
  }
  if (value == 0ull || value > (unsigned long long)SIZE_MAX) {
    return false;
  }

  *out_value = (size_t)value;
  return true;
}

static void st_conv_init_mps_thresholds_once(void) {
  if (atomic_load_explicit(&g_mps_thresholds_initialized,
                          memory_order_acquire)) {
    return;
  }
  st_conv_reload_mps_thresholds_from_env();
}

/* ---- Overflow-safe arithmetic helpers ---- */

/** Multiply two size_t values; return false on overflow. */
static inline bool st_safe_mul(size_t a, size_t b, size_t *out) {
  if (a != 0 && b > SIZE_MAX / a) {
    return false;
  }
  *out = a * b;
  return true;
}

static inline bool st_safe_add(size_t a, size_t b, size_t *out) {
  if (out == NULL || a > SIZE_MAX - b) {
    return false;
  }
  *out = a + b;
  return true;
}

/** Multiply three size_t values; return false on overflow. */
static inline bool st_safe_mul3(size_t a, size_t b, size_t c, size_t *out) {
  size_t ab;
  if (!st_safe_mul(a, b, &ab)) {
    return false;
  }
  return st_safe_mul(ab, c, out);
}

static bool st_conv2d_is_valid_tensor(const FloatTensor *t, size_t ndim) {
  return t != NULL && t->values != NULL && t->ndim == ndim;
}

static bool st_conv2d_reference_nchw(const FloatTensor *input,
                                     const FloatTensor *weight,
                                     const FloatTensor *bias,
                                     const StConv2dParams *params,
                                     FloatTensor *output) {
  const size_t n = input->shape[0];
  const size_t c_in = input->shape[1];
  const size_t h = input->shape[2];
  const size_t w = input->shape[3];

  const size_t c_out = weight->shape[0];
  const size_t k_h = weight->shape[2];
  const size_t k_w = weight->shape[3];

  const size_t out_h = output->shape[2];
  const size_t out_w = output->shape[3];

  const size_t stride_h = params->stride_h;
  const size_t stride_w = params->stride_w;
  const size_t pad_h = params->pad_h;
  const size_t pad_w = params->pad_w;
  const size_t dil_h = params->dilation_h;
  const size_t dil_w = params->dilation_w;

  for (size_t ni = 0; ni < n; ++ni) {
    for (size_t co = 0; co < c_out; ++co) {
      for (size_t oh = 0; oh < out_h; ++oh) {
        for (size_t ow = 0; ow < out_w; ++ow) {
          float sum = 0.0f;

          for (size_t ci = 0; ci < c_in; ++ci) {
            for (size_t kh = 0; kh < k_h; ++kh) {
              for (size_t kw = 0; kw < k_w; ++kw) {
                const ptrdiff_t in_h =
                    (ptrdiff_t)(oh * stride_h + kh * dil_h) - (ptrdiff_t)pad_h;
                const ptrdiff_t in_w =
                    (ptrdiff_t)(ow * stride_w + kw * dil_w) - (ptrdiff_t)pad_w;

                if (in_h < 0 || in_w < 0 || (size_t)in_h >= h ||
                    (size_t)in_w >= w) {
                  continue;
                }

                const size_t in_idx =
                    ((ni * c_in + ci) * h + (size_t)in_h) * w + (size_t)in_w;
                const size_t w_idx =
                    ((co * c_in + ci) * k_h + kh) * k_w + kw;
                sum += input->values[in_idx] * weight->values[w_idx];
              }
            }
          }

          if (bias) {
            sum += bias->values[co];
          }

          const size_t out_idx = ((ni * c_out + co) * out_h + oh) * out_w + ow;
          output->values[out_idx] = sum;
        }
      }
    }
  }

  g_last_backend = "reference";
  return true;
}

static bool st_conv2d_cpu_opt_nchw(const FloatTensor *input,
                                   const FloatTensor *weight,
                                   const FloatTensor *bias,
                                   const StConv2dParams *params,
                                   FloatTensor *output) {
  const size_t n = input->shape[0];
  const size_t c_in = input->shape[1];
  const size_t h = input->shape[2];
  const size_t w = input->shape[3];

  const size_t c_out = weight->shape[0];
  const size_t k_h = weight->shape[2];
  const size_t k_w = weight->shape[3];

  const size_t out_h = output->shape[2];
  const size_t out_w = output->shape[3];

  const size_t stride_h = params->stride_h;
  const size_t stride_w = params->stride_w;
  const size_t pad_h = params->pad_h;
  const size_t pad_w = params->pad_w;
  const size_t dil_h = params->dilation_h;
  const size_t dil_w = params->dilation_w;

  /* Pre-compute safe ow range where all kw taps land inside the input
   * (requires dil_w == 1).  Left/right borders need per-pixel checks. */
  size_t ow_safe_lo = 0;
  size_t ow_safe_hi = 0;
  if (dil_w == 1) {
    ow_safe_lo = (pad_w > 0) ? (pad_w + stride_w - 1) / stride_w : 0;
    if (w + pad_w >= k_w) {
      ow_safe_hi = (w + pad_w - k_w) / stride_w + 1;
      if (ow_safe_hi > out_w) {
        ow_safe_hi = out_w;
      }
    }
    if (ow_safe_lo > ow_safe_hi) {
      ow_safe_hi = ow_safe_lo;
    }
  }

#pragma omp parallel for collapse(3) if (n * c_out * out_h >= 4)
  for (size_t ni = 0; ni < n; ++ni) {
    for (size_t co = 0; co < c_out; ++co) {
      for (size_t oh = 0; oh < out_h; ++oh) {
        /* --- Left border (full bounds checks) --- */
        for (size_t ow = 0; ow < ow_safe_lo; ++ow) {
          float sum = 0.0f;
          for (size_t ci = 0; ci < c_in; ++ci) {
            for (size_t kh = 0; kh < k_h; ++kh) {
              const ptrdiff_t in_h_base =
                  (ptrdiff_t)(oh * stride_h + kh * dil_h) - (ptrdiff_t)pad_h;
              if (in_h_base < 0 || (size_t)in_h_base >= h) {
                continue;
              }
              const size_t in_row_off =
                  ((ni * c_in + ci) * h + (size_t)in_h_base) * w;
              const size_t w_off = ((co * c_in + ci) * k_h + kh) * k_w;
              for (size_t kw = 0; kw < k_w; ++kw) {
                const ptrdiff_t in_w_cur =
                    (ptrdiff_t)(ow * stride_w + kw * dil_w) - (ptrdiff_t)pad_w;
                if (in_w_cur < 0 || (size_t)in_w_cur >= w) {
                  continue;
                }
                sum += input->values[in_row_off + (size_t)in_w_cur] *
                       weight->values[w_off + kw];
              }
            }
          }
          if (bias) {
            sum += bias->values[co];
          }
          output->values[((ni * c_out + co) * out_h + oh) * out_w + ow] = sum;
        }

        /* --- Inner region (kw taps guaranteed in-bounds, dil_w==1) --- */
        for (size_t ow = ow_safe_lo; ow < ow_safe_hi; ++ow) {
          float sum = 0.0f;
          const ptrdiff_t in_w_base =
              (ptrdiff_t)(ow * stride_w) - (ptrdiff_t)pad_w;

          for (size_t ci = 0; ci < c_in; ++ci) {
            for (size_t kh = 0; kh < k_h; ++kh) {
              const ptrdiff_t in_h_base =
                  (ptrdiff_t)(oh * stride_h + kh * dil_h) - (ptrdiff_t)pad_h;
              if (in_h_base < 0 || (size_t)in_h_base >= h) {
                continue;
              }

              const size_t in_row_off =
                  ((ni * c_in + ci) * h + (size_t)in_h_base) * w;
              const size_t w_off = ((co * c_in + ci) * k_h + kh) * k_w;
              const float *in_ptr =
                  &input->values[in_row_off + (size_t)in_w_base];
              const float *w_ptr = &weight->values[w_off];

#ifdef __ARM_NEON
              float32x4_t vacc = vdupq_n_f32(0.0f);
              size_t kw = 0;
              for (; kw + 4 <= k_w; kw += 4) {
                const float32x4_t vin = vld1q_f32(in_ptr + kw);
                const float32x4_t vw = vld1q_f32(w_ptr + kw);
                vacc = vmlaq_f32(vacc, vin, vw);
              }
              sum += vaddvq_f32(vacc);
              for (; kw < k_w; ++kw) {
                sum += in_ptr[kw] * w_ptr[kw];
              }
#else
              for (size_t kw = 0; kw < k_w; ++kw) {
                sum += in_ptr[kw] * w_ptr[kw];
              }
#endif
            }
          }
          if (bias) {
            sum += bias->values[co];
          }
          output->values[((ni * c_out + co) * out_h + oh) * out_w + ow] = sum;
        }

        /* --- Right border (full bounds checks) --- */
        for (size_t ow = ow_safe_hi; ow < out_w; ++ow) {
          float sum = 0.0f;
          for (size_t ci = 0; ci < c_in; ++ci) {
            for (size_t kh = 0; kh < k_h; ++kh) {
              const ptrdiff_t in_h_base =
                  (ptrdiff_t)(oh * stride_h + kh * dil_h) - (ptrdiff_t)pad_h;
              if (in_h_base < 0 || (size_t)in_h_base >= h) {
                continue;
              }
              const size_t in_row_off =
                  ((ni * c_in + ci) * h + (size_t)in_h_base) * w;
              const size_t w_off = ((co * c_in + ci) * k_h + kh) * k_w;
              for (size_t kw = 0; kw < k_w; ++kw) {
                const ptrdiff_t in_w_cur =
                    (ptrdiff_t)(ow * stride_w + kw * dil_w) - (ptrdiff_t)pad_w;
                if (in_w_cur < 0 || (size_t)in_w_cur >= w) {
                  continue;
                }
                sum += input->values[in_row_off + (size_t)in_w_cur] *
                       weight->values[w_off + kw];
              }
            }
          }
          if (bias) {
            sum += bias->values[co];
          }
          output->values[((ni * c_out + co) * out_h + oh) * out_w + ow] = sum;
        }
      }
    }
  }

  g_last_backend = "cpu_opt";
  return true;
}

/* ---- 1x1 fast-path: direct GEMM without im2col ---- */

static inline bool st_conv2d_is_1x1_no_pad(const StConv2dParams *params,
                                            size_t k_h, size_t k_w) {
  return k_h == 1 && k_w == 1 && params->pad_h == 0 && params->pad_w == 0 &&
         params->dilation_h == 1 && params->dilation_w == 1 &&
         params->stride_h == 1 && params->stride_w == 1;
}

static inline bool st_conv2d_is_pointwise_1x1(size_t k_h, size_t k_w) {
  return k_h == 1 && k_w == 1;
}

static bool st_conv2d_gemm_1x1_nchw(const FloatTensor *input,
                                     const FloatTensor *weight,
                                     const FloatTensor *bias,
                                     FloatTensor *output) {
  const size_t n = input->shape[0];
  const size_t c_in = input->shape[1];
  const size_t h = input->shape[2];
  const size_t w = input->shape[3];
  const size_t c_out = weight->shape[0];
  const size_t spatial = h * w;

  /* Weight is [C_out, C_in, 1, 1] — row-major [C_out, C_in]. */
  FloatMatrix w_view = {
      .rows = c_out, .cols = c_in, .capacity = 0, .values = weight->values};

  for (size_t ni = 0; ni < n; ++ni) {
    /* input_n  : [C_in,  H*W]  row-major view */
    FloatMatrix in_view = {.rows = c_in,
                           .cols = spatial,
                           .capacity = 0,
                           .values = input->values + ni * c_in * spatial};
    /* output_n : [C_out, H*W]  row-major view — matches NCHW layout */
    FloatMatrix out_view = {.rows = c_out,
                            .cols = spatial,
                            .capacity = 0,
                            .values = output->values + ni * c_out * spatial};

    /* output_n = weight × input_n  (no im2col needed for 1x1) */
    if (!sm_gemm(&out_view, 1.0f, &w_view, SM_NO_TRANSPOSE, &in_view,
                 SM_NO_TRANSPOSE, 0.0f)) {
      return false;
    }

    if (bias) {
      for (size_t co = 0; co < c_out; ++co) {
        const float b = bias->values[co];
        float *row = output->values + ni * c_out * spatial + co * spatial;
        for (size_t i = 0; i < spatial; ++i) {
          row[i] += b;
        }
      }
    }
  }

  g_last_backend = "gemm_1x1";
  return true;
}

/* ---- General GEMM path (im2col) ---- */

static bool st_conv2d_gemm_nchw(const FloatTensor *input,
                                const FloatTensor *weight,
                                const FloatTensor *bias,
                                const StConv2dParams *params,
                                FloatTensor *output) {
  const size_t n = input->shape[0];
  const size_t c_in = input->shape[1];
  const size_t h = input->shape[2];
  const size_t w = input->shape[3];

  const size_t c_out = weight->shape[0];
  const size_t k_h = weight->shape[2];
  const size_t k_w = weight->shape[3];

  const size_t out_h = output->shape[2];
  const size_t out_w = output->shape[3];

  /* 1x1 fast-path: skip im2col entirely. */
  if (st_conv2d_is_1x1_no_pad(params, k_h, k_w)) {
    return st_conv2d_gemm_1x1_nchw(input, weight, bias, output);
  }

  const size_t stride_h = params->stride_h;
  const size_t stride_w = params->stride_w;
  const size_t pad_h = params->pad_h;
  const size_t pad_w = params->pad_w;
  const size_t dil_h = params->dilation_h;
  const size_t dil_w = params->dilation_w;

  size_t patch_size = 0;
  size_t out_spatial = 0;
  if (!st_safe_mul3(c_in, k_h, k_w, &patch_size) ||
      !st_safe_mul(out_h, out_w, &out_spatial)) {
    log_error("Error: st_conv2d_gemm_nchw size overflow in im2col dims.");
    return false;
  }

  size_t total_rows = 0;
  size_t col_elements = 0;
  size_t y_elements = 0;
  size_t out_planes = 0;
  if (!st_safe_mul(n, out_spatial, &total_rows) ||
      !st_safe_mul(total_rows, patch_size, &col_elements) ||
      !st_safe_mul(total_rows, c_out, &y_elements) ||
      !st_safe_mul(n, c_out, &out_planes)) {
    log_error("Error: st_conv2d_gemm_nchw size overflow in batch buffers.");
    return false;
  }

  StWorkspace *ws = st_workspace_get();
  st_workspace_reset(ws);

  /* Prepacked weight: cached in weight->extra across calls. */
  const StWeightPack *wp = st_weight_prepack(weight, patch_size, c_out);
  if (!wp) {
    return false;
  }

  size_t col_bytes = 0;
  size_t aligned_col_bytes = 0;
  size_t total_elements = 0;
  if (!st_safe_mul(col_elements, sizeof(float), &col_bytes) ||
      !st_safe_add(col_bytes, ST_WORKSPACE_ALIGNMENT - 1, &aligned_col_bytes)) {
    return false;
  }
  aligned_col_bytes -= aligned_col_bytes % ST_WORKSPACE_ALIGNMENT;
  if (aligned_col_bytes % sizeof(float) != 0 ||
      !st_safe_add(aligned_col_bytes / sizeof(float), y_elements,
                   &total_elements)) {
    return false;
  }
  float *col_buf = st_workspace_alloc(ws, total_elements);
  if (!col_buf) {
    return false;
  }
  float *y_buf = col_buf + aligned_col_bytes / sizeof(float);

  FloatMatrix w_mat = {.rows = patch_size, .cols = c_out,
                       .capacity = patch_size * c_out, .values = wp->data};

  const bool use_3x3_interior = k_h == 3 && k_w == 3 &&
                                stride_h == 1 && stride_w == 1 &&
                                dil_h == 1 && dil_w == 1 &&
                                pad_h == 1 && pad_w == 1;
  const size_t plane_size = h * w;

  /* im2col over the whole batch in a single parallel region (the old
   * per-image loop left small spatial sizes — e.g. 14x14 after pooling —
   * serial because of the out_spatial >= 256 guard). */
#pragma omp parallel for if (total_rows >= 256)
  for (size_t out_row = 0; out_row < total_rows; ++out_row) {
    const size_t ni = out_row / out_spatial;
    const size_t rem = out_row % out_spatial;
    const size_t oh = rem / out_w;
    const size_t ow = rem % out_w;

    if (use_3x3_interior && oh > 0 && oh + 1 < h && ow > 0 && ow + 1 < w) {
      /* Every row in this patch is in bounds and contiguous. */
      const float *first =
          &input->values[ni * c_in * plane_size + (oh - 1) * w + ow - 1];
      float *patch = &col_buf[out_row * patch_size];
      for (size_t ci = 0; ci < c_in; ++ci) {
        const float *src = first + ci * plane_size;
        float *dst = patch + ci * 9;
        memcpy(dst, src, 3 * sizeof(float));
        memcpy(dst + 3, src + w, 3 * sizeof(float));
        memcpy(dst + 6, src + 2 * w, 3 * sizeof(float));
      }
      continue;
    }

    for (size_t ci = 0; ci < c_in; ++ci) {
      for (size_t kh = 0; kh < k_h; ++kh) {
        const ptrdiff_t in_h =
            (ptrdiff_t)(oh * stride_h + kh * dil_h) - (ptrdiff_t)pad_h;
        if (in_h < 0 || (size_t)in_h >= h) {
          /* whole kernel row out of bounds: patch slice stays zero */
          float *dst = &col_buf[out_row * patch_size + ((ci * k_h) + kh) * k_w];
          for (size_t kw = 0; kw < k_w; ++kw) dst[kw] = 0.0f;
          continue;
        }
        const size_t in_row_off = ((ni * c_in + ci) * h + (size_t)in_h) * w;
        for (size_t kw = 0; kw < k_w; ++kw) {
          const ptrdiff_t in_w =
              (ptrdiff_t)(ow * stride_w + kw * dil_w) - (ptrdiff_t)pad_w;
          const size_t col_idx = ((ci * k_h) + kh) * k_w + kw;

          float v = 0.0f;
          if (in_w >= 0 && (size_t)in_w < w) {
            v = input->values[in_row_off + (size_t)in_w];
          }

          col_buf[out_row * patch_size + col_idx] = v;
        }
      }
    }
  }

  /* One GEMM for the whole batch: [n*out_spatial, patch] @ [patch, c_out]. */
  FloatMatrix col = {.rows = total_rows, .cols = patch_size,
                     .capacity = col_elements, .values = col_buf};
  FloatMatrix y = {.rows = total_rows, .cols = c_out,
                   .capacity = y_elements, .values = y_buf};
  if (!sm_gemm(&y, 1.0f, &col, SM_NO_TRANSPOSE, &w_mat, SM_NO_TRANSPOSE,
               0.0f)) {
    return false;
  }

  if (out_spatial >= 8192 && c_out >= 128) {
    /* Reuse GEMM output cache lines across channels within each spatial tile. */
    const size_t tile_rows = 256;
    const size_t tiles_per_image = (out_spatial - 1) / tile_rows + 1;
    const size_t tiles = n * tiles_per_image;
#pragma omp parallel for
    for (size_t tile = 0; tile < tiles; ++tile) {
      const size_t ni = tile / tiles_per_image;
      const size_t from = (tile % tiles_per_image) * tile_rows;
      const size_t remaining = out_spatial - from;
      const size_t rows = remaining < tile_rows ? remaining : tile_rows;
      float *dst = &output->values[ni * c_out * out_spatial + from];
      const float *src = &y_buf[(ni * out_spatial + from) * c_out];
      for (size_t co = 0; co < c_out; ++co) {
        const float bias_v = bias ? bias->values[co] : 0.0f;
        for (size_t r = 0; r < rows; ++r) {
          dst[co * out_spatial + r] = src[r * c_out + co] + bias_v;
        }
      }
    }
  } else {
    /* Scatter y -> NCHW output (+bias), writing one contiguous plane at a time. */
#pragma omp parallel for if (out_planes >= 64)
    for (size_t plane = 0; plane < out_planes; ++plane) {
      const size_t co = plane % c_out;
      const float bias_v = bias ? bias->values[co] : 0.0f;
      const size_t ni = plane / c_out;
      float *out_row = &output->values[plane * out_spatial];
      const float *y_base = &y_buf[ni * out_spatial * c_out];
      for (size_t r = 0; r < out_spatial; ++r) {
        out_row[r] = y_base[r * c_out + co] + bias_v;
      }
    }
  }

  g_last_backend = "gemm";
  return true;
}

static bool st_conv2d_mps_nchw(const FloatTensor *input,
                               const FloatTensor *weight,
                               const FloatTensor *bias,
                               const StConv2dParams *params,
                               FloatTensor *output) {
  const StBackend *mps = st_backend_mps();
  if (mps && mps->conv2d_forward) {
    return mps->conv2d_forward(input, weight, bias, params, output);
  }
  return false;
}

static bool st_conv2d_should_use_cpu_opt(size_t n, size_t c_in, size_t c_out,
                                         size_t out_h, size_t out_w,
                                         size_t k_h, size_t k_w) {
  const size_t out_elems = n * c_out * out_h * out_w;
  const size_t kernel_volume = c_in * k_h * k_w;
  return out_elems >= 4096 && kernel_volume >= 9;
}

static bool st_conv2d_should_use_gemm(size_t n, size_t c_in, size_t c_out,
                                      size_t out_h, size_t out_w, size_t k_h,
                                      size_t k_w) {
  const double macs = (double)n * (double)c_out * (double)out_h *
                      (double)out_w * (double)c_in * (double)k_h *
                      (double)k_w;
  /* When BLAS is available, sm_gemm delegates to cblas_sgemm which is
   * highly optimised — a lower threshold pays off.  Without BLAS the
   * naive OMP fallback makes im2col + GEMM less attractive. */
#if defined(USE_ACCELERATE)
  const double threshold = 1.0e6;
#else
  const double threshold = 2.0e8;
#endif
  return macs >= threshold;
}

static bool st_conv2d_should_use_mps(size_t n, size_t c_in, size_t c_out,
                                     size_t out_h, size_t out_w, size_t k_h,
                                     size_t k_w) {
  /* Only dispatch to MPS when the MPS backend is available and selected. */
  const StBackend *mps = st_backend_mps();
  if (!mps) return false;

  /* Check global override: if user forced a non-MPS backend, skip. */
  const StBackend *dflt = st_get_default_backend();
  if (dflt && dflt != mps) return false;

  st_conv_init_mps_thresholds_once();

  const double macs = (double)n * (double)c_out * (double)out_h *
                      (double)out_w * (double)c_in * (double)k_h *
                      (double)k_w;
  const size_t out_elems = n * c_out * out_h * out_w;
  
  /* Pointwise convolutions (1x1) use a lower MACs threshold since MPS is
   * highly efficient for matrix operations; even 50-75M MACs benefit from
   * GPU dispatch. PyTorch MPS shows good performance for 1x1 convs. */
  if (k_h == 1 && k_w == 1) {
    const double pw_macs_threshold = 5.0e7;  /* 50M MACs */
    return macs >= pw_macs_threshold && out_elems >= g_mps_out_elems_threshold;
  }

  return macs >= g_mps_macs_threshold && out_elems >= g_mps_out_elems_threshold;
}


static bool st_conv2d_bnns_nchw(const FloatTensor *input,
                                const FloatTensor *weight,
                                const FloatTensor *bias,
                                const StConv2dParams *params,
                                FloatTensor *output) {
#if defined(USE_ACCELERATE) && defined(__APPLE__)
  // Placeholder for initial BNNS integration point.
  // In this first step we keep behavior correct and stable,
  // while the actual BNNS descriptor wiring follows in next iteration.
  (void)input;
  (void)weight;
  (void)bias;
  (void)params;
  (void)output;
  return false;
#else
  (void)input;
  (void)weight;
  (void)bias;
  (void)params;
  (void)output;
  return false;
#endif
}

StConv2dParams st_conv2d_default_params(void) {
  StConv2dParams p;
  p.stride_h = 1;
  p.stride_w = 1;
  p.pad_h = 0;
  p.pad_w = 0;
  p.dilation_h = 1;
  p.dilation_w = 1;
  p.backend = ST_CONV_BACKEND_AUTO;
  return p;
}

bool st_conv2d_output_hw(size_t in_h, size_t in_w, size_t kernel_h,
                         size_t kernel_w, const StConv2dParams *params,
                         size_t *out_h, size_t *out_w) {
  if (!params || !out_h || !out_w || params->stride_h == 0 ||
      params->stride_w == 0 || params->dilation_h == 0 ||
      params->dilation_w == 0 || kernel_h == 0 || kernel_w == 0) {
    return false;
  }

  /* Overflow-safe effective kernel size: dil * (k-1) + 1 */
  size_t dil_km1_h, dil_km1_w;
  if (!st_safe_mul(params->dilation_h, kernel_h - 1, &dil_km1_h) ||
      !st_safe_mul(params->dilation_w, kernel_w - 1, &dil_km1_w)) {
    return false;
  }
  const size_t eff_h = dil_km1_h + 1;
  const size_t eff_w = dil_km1_w + 1;

  size_t pad2_h = 0;
  size_t pad2_w = 0;
  size_t padded_h = 0;
  size_t padded_w = 0;
  if (!st_safe_mul(params->pad_h, 2, &pad2_h) ||
      !st_safe_mul(params->pad_w, 2, &pad2_w) ||
      !st_safe_add(in_h, pad2_h, &padded_h) ||
      !st_safe_add(in_w, pad2_w, &padded_w)) {
    return false;
  }

  if (padded_h < eff_h || padded_w < eff_w) {
    return false;
  }

  *out_h = (padded_h - eff_h) / params->stride_h + 1;
  *out_w = (padded_w - eff_w) / params->stride_w + 1;
  return true;
}

bool st_conv2d_nchw(const FloatTensor *input, const FloatTensor *weight,
                    const FloatTensor *bias, const StConv2dParams *params,
                    FloatTensor *output) {
  if (!input || !weight || !params || !output) {
    log_error("Error: st_conv2d_nchw received NULL required argument.");
    return false;
  }

  /* ---- bf16 promotion: convert inputs to f32, compute, convert back ---- */
  const bool need_bf16 =
      (input && input->dtype == ST_DTYPE_BF16) ||
      (weight && weight->dtype == ST_DTYPE_BF16) ||
      (bias && bias->dtype == ST_DTYPE_BF16) ||
      (output && output->dtype == ST_DTYPE_BF16);

  if (need_bf16) {
    FloatTensor *in_f32 = (input->dtype == ST_DTYPE_BF16)
                              ? st_to_f32(input)
                              : (FloatTensor *)input;
    FloatTensor *w_f32 = (weight->dtype == ST_DTYPE_BF16)
                             ? st_to_f32(weight)
                             : (FloatTensor *)weight;
    FloatTensor *b_f32 = NULL;
    if (bias) {
      b_f32 = (bias->dtype == ST_DTYPE_BF16) ? st_to_f32(bias)
                                              : (FloatTensor *)bias;
    }

    /* Allocate f32 output for computation. */
    FloatTensor *out_f32 = st_create(output->ndim, output->shape);
    if (!in_f32 || !w_f32 || !out_f32 || (bias && !b_f32)) {
      if (in_f32 != input) st_destroy(in_f32);
      if (w_f32 != weight) st_destroy(w_f32);
      if (b_f32 && b_f32 != bias) st_destroy(b_f32);
      st_destroy(out_f32);
      log_error("Error: st_conv2d_nchw bf16 promotion allocation failed.");
      return false;
    }

    bool ok = st_conv2d_nchw(in_f32, w_f32, b_f32, params, out_f32);

    /* Convert result back to bf16 if output is bf16. */
    if (ok && output->dtype == ST_DTYPE_BF16) {
      st_f32_to_bf16_bulk(out_f32->values, (uint16_t *)output->values,
                          output->numel);
    } else if (ok) {
      memcpy(output->values, out_f32->values,
             output->numel * sizeof(float));
    }

    if (in_f32 != input) st_destroy(in_f32);
    if (w_f32 != weight) st_destroy(w_f32);
    if (b_f32 && b_f32 != bias) st_destroy(b_f32);
    st_destroy(out_f32);
    return ok;
  }

  StConv2dParams local = st_conv2d_default_params();
  if (params) {
    local = *params;
  }

  if (!st_conv2d_is_valid_tensor(input, 4) ||
      !st_conv2d_is_valid_tensor(weight, 4) ||
      !st_conv2d_is_valid_tensor(output, 4)) {
    log_error("Error: st_conv2d_nchw expects valid 4D tensors.");
    return false;
  }

  if (!st_is_contiguous(input) || !st_is_contiguous(weight) ||
      !st_is_contiguous(output)) {
    log_error("Error: st_conv2d_nchw currently requires contiguous tensors.");
    return false;
  }

  const size_t n = input->shape[0];
  const size_t c_in = input->shape[1];
  const size_t h = input->shape[2];
  const size_t w = input->shape[3];

  const size_t c_out = weight->shape[0];
  const size_t w_c_in = weight->shape[1];
  const size_t k_h = weight->shape[2];
  const size_t k_w = weight->shape[3];

  if (c_in != w_c_in) {
    log_error("Error: st_conv2d_nchw channel mismatch.");
    return false;
  }

  if (bias) {
    if (!st_conv2d_is_valid_tensor(bias, 1) || bias->shape[0] != c_out ||
        !st_is_contiguous(bias)) {
      log_error("Error: st_conv2d_nchw bias must be contiguous [C_out].");
      return false;
    }
  }

  size_t out_h = 0;
  size_t out_w = 0;
  if (!st_conv2d_output_hw(h, w, k_h, k_w, &local, &out_h, &out_w)) {
    log_error("Error: st_conv2d_nchw invalid output shape parameters.");
    return false;
  }

  if (output->shape[0] != n || output->shape[1] != c_out ||
      output->shape[2] != out_h || output->shape[3] != out_w) {
    log_error("Error: st_conv2d_nchw output tensor shape mismatch.");
    return false;
  }

  bool ok = false;
  switch (local.backend) {
    case ST_CONV_BACKEND_REFERENCE:
      ok = st_conv2d_reference_nchw(input, weight, bias, &local, output);
      if (!ok) {
        log_error("Error: st_conv2d_nchw reference path failed.");
        return false;
      }
      return true;

    case ST_CONV_BACKEND_CPU_OPT:
      ok = st_conv2d_cpu_opt_nchw(input, weight, bias, &local, output);
      if (!ok) {
        log_error("Error: st_conv2d_nchw cpu_opt path failed.");
        return false;
      }
      return true;

    case ST_CONV_BACKEND_GEMM:
      ok = st_conv2d_gemm_nchw(input, weight, bias, &local, output);
      if (!ok) {
        log_error("Error: st_conv2d_nchw gemm path failed.");
        return false;
      }
      return true;

    case ST_CONV_BACKEND_MPS:
      ok = st_conv2d_mps_nchw(input, weight, bias, &local, output);
      if (ok) {
        g_last_backend = "mps";
        st_backend_counter_mps_hit();
        return true;
      }
      st_set_last_fallback_reason(ST_FALLBACK_MPS_ERROR);
      st_backend_counter_mps_miss();
      log_debug("conv2d: MPS backend failed → fallback to gemm (reason=%s)",
                st_fallback_reason_str(ST_FALLBACK_MPS_ERROR));
      ok = st_conv2d_gemm_nchw(input, weight, bias, &local, output);
      if (ok) {
        g_last_backend = "mps_fallback_gemm";
        st_backend_counter_fallback_gemm();
        return true;
      }
      ok = st_conv2d_reference_nchw(input, weight, bias, &local, output);
      if (!ok) {
        log_error("Error: st_conv2d_nchw mps fallback path failed.");
        return false;
      }
      g_last_backend = "mps_fallback_reference";
      st_backend_counter_fallback_ref();
      return true;

    case ST_CONV_BACKEND_BNNS:
      ok = st_conv2d_bnns_nchw(input, weight, bias, &local, output);
      if (ok) {
        g_last_backend = "bnns";
        return true;
      }
      ok = st_conv2d_reference_nchw(input, weight, bias, &local, output);
      if (!ok) {
        log_error("Error: st_conv2d_nchw reference fallback path failed.");
        return false;
      }
      g_last_backend = "bnns_fallback_reference";
      return true;

    case ST_CONV_BACKEND_AUTO:
    default:
      /* Route to best available backend: MPS > BNNS > GEMM > CPU-opt > Reference.
       * MPS is prioritized even for pointwise convs; PyTorch shows MPS is 
       * competitive for 1x1 convs on Apple Silicon (esp. larger batches). */
      if (st_conv2d_should_use_mps(n, c_in, c_out, out_h, out_w, k_h, k_w)) {
        ok = st_conv2d_mps_nchw(input, weight, bias, &local, output);
        if (ok) {
          g_last_backend = "mps";
          st_set_last_fallback_reason(ST_FALLBACK_NONE);
          st_backend_counter_mps_hit();
          return true;
        }
        st_set_last_fallback_reason(ST_FALLBACK_MPS_ERROR);
        st_backend_counter_mps_miss();
        log_debug("conv2d: MPS backend failed → CPU fallback (reason=%s)",
                  st_fallback_reason_str(ST_FALLBACK_MPS_ERROR));
      } else {
        /* MPS threshold not met or MPS not available. */
        if (!st_backend_mps()) {
          st_set_last_fallback_reason(ST_FALLBACK_NO_MPS_DEVICE);
        } else {
          const StBackend *dflt = st_get_default_backend();
          if (dflt && dflt != st_backend_mps()) {
            st_set_last_fallback_reason(ST_FALLBACK_BACKEND_FORCED_CPU);
          } else {
            st_set_last_fallback_reason(ST_FALLBACK_THRESHOLD);
          }
        }
        log_debug("conv2d: MPS not selected (reason=%s)",
                  st_fallback_reason_str(st_get_last_fallback_reason()));
      }

      ok = st_conv2d_bnns_nchw(input, weight, bias, &local, output);
      if (ok) {
        g_last_backend = "bnns";
        return true;
      }

      if (st_conv2d_should_use_gemm(n, c_in, c_out, out_h, out_w, k_h, k_w)) {
        ok = st_conv2d_gemm_nchw(input, weight, bias, &local, output);
        if (ok) {
          st_backend_counter_fallback_gemm();
          return true;
        }
      }

      if (st_conv2d_should_use_cpu_opt(n, c_in, c_out, out_h, out_w, k_h,
                                       k_w)) {
        ok = st_conv2d_cpu_opt_nchw(input, weight, bias, &local, output);
        if (ok) {
          return true;
        }
      }

      ok = st_conv2d_reference_nchw(input, weight, bias, &local, output);
      if (!ok) {
        log_error("Error: st_conv2d_nchw reference path failed.");
        return false;
      }
      st_backend_counter_fallback_ref();
      return true;
  }
}

bool st_conv2d_batchnorm2d_forward_nchw(
    const FloatTensor *input, const FloatTensor *weight,
    const FloatTensor *bias, const StConv2dParams *params,
    const FloatTensor *gamma, const FloatTensor *beta, float epsilon,
    FloatTensor *output, FloatTensor *mean, FloatTensor *var,
    bool apply_relu) {
  if (!input || !weight || !params || !output) {
    log_error("Error: st_conv2d_batchnorm2d_forward_nchw received NULL required argument.");
    return false;
  }

  const bool can_try_mps =
      input->dtype == ST_DTYPE_F32 &&
      weight->dtype == ST_DTYPE_F32 &&
      (!bias || bias->dtype == ST_DTYPE_F32) &&
      (!gamma || gamma->dtype == ST_DTYPE_F32) &&
      (!beta || beta->dtype == ST_DTYPE_F32) &&
      output->dtype == ST_DTYPE_F32 &&
      (!mean || mean->dtype == ST_DTYPE_F32) &&
      (!var  || var->dtype  == ST_DTYPE_F32) &&
      (params->backend == ST_CONV_BACKEND_AUTO ||
       params->backend == ST_CONV_BACKEND_MPS);

  if (can_try_mps &&
      st_backend_conv2d_batchnorm2d_forward_mps(
          input, weight, bias, params, gamma, beta, epsilon,
          output, mean, var, apply_relu)) {
    g_last_backend = apply_relu ? "mps_conv_bn_relu" : "mps_conv_bn";
    return true;
  }

  FloatTensor *conv_out = st_create(output->ndim, output->shape);
  if (!conv_out) {
    log_error("Error: st_conv2d_batchnorm2d_forward_nchw temporary allocation failed.");
    return false;
  }

  bool ok = st_conv2d_nchw(input, weight, bias, params, conv_out);
  if (ok) {
    ok = apply_relu
        ? st_batchnorm2d_forward_relu(conv_out, gamma, beta, epsilon, output, mean, var)
        : st_batchnorm2d_forward(conv_out, gamma, beta, epsilon, output, mean, var);
  }

  st_destroy(conv_out);
  return ok;
}

bool st_conv2d_batchnorm2d_pool_forward_nchw(
    const FloatTensor *input, const FloatTensor *weight,
    const FloatTensor *bias, const StConv2dParams *conv_params,
    const FloatTensor *gamma, const FloatTensor *beta, float epsilon,
    const StPool2dParams *pool_params,
    FloatTensor *output, FloatTensor *mean, FloatTensor *var,
    bool apply_relu) {
  if (!input || !weight || !conv_params || !pool_params || !output) {
    log_error("Error: st_conv2d_batchnorm2d_pool_forward_nchw received NULL required argument.");
    return false;
  }

  const bool can_try_mps =
      input->dtype == ST_DTYPE_F32 &&
      weight->dtype == ST_DTYPE_F32 &&
      (!bias  || bias->dtype  == ST_DTYPE_F32) &&
      (!gamma || gamma->dtype == ST_DTYPE_F32) &&
      (!beta  || beta->dtype  == ST_DTYPE_F32) &&
      output->dtype == ST_DTYPE_F32 &&
      (!mean || mean->dtype == ST_DTYPE_F32) &&
      (!var  || var->dtype  == ST_DTYPE_F32) &&
      (conv_params->backend == ST_CONV_BACKEND_AUTO ||
       conv_params->backend == ST_CONV_BACKEND_MPS);

  if (can_try_mps &&
      st_backend_conv2d_batchnorm2d_pool_forward_mps(
          input, weight, bias, conv_params,
          gamma, beta, epsilon, pool_params,
          output, mean, var, apply_relu)) {
    g_last_backend = apply_relu ? "mps_conv_bn_pool_relu" : "mps_conv_bn_pool";
    return true;
  }

  /* CPU fallback: fused conv+bn, then pool separately. */
  const size_t c_in  = input->shape[1];
  const size_t h_in  = input->shape[2];
  const size_t w_in  = input->shape[3];
  const size_t c_out = weight->shape[0];
  const size_t k_h   = weight->shape[2];
  const size_t k_w   = weight->shape[3];
  size_t bn_h = 0, bn_w = 0;
  if (!st_conv2d_output_hw(h_in, w_in, k_h, k_w, conv_params, &bn_h, &bn_w))
    return false;

  const size_t n = input->shape[0];
  const size_t bn_shape[4] = { n, c_out, bn_h, bn_w };
  FloatTensor *bn_out = st_create(4, bn_shape);
  if (!bn_out) {
    log_error("Error: st_conv2d_batchnorm2d_pool_forward_nchw temporary allocation failed.");
    return false;
  }

  bool ok = st_conv2d_batchnorm2d_forward_nchw(
      input, weight, bias, conv_params, gamma, beta, epsilon,
      bn_out, mean, var, apply_relu);
  if (ok) {
    if (pool_params->pool_type == ST_POOL_MAX) {
      ok = st_maxpool2d_nchw(bn_out,
          pool_params->kernel_h, pool_params->kernel_w,
          pool_params->stride_h, pool_params->stride_w,
          pool_params->pad_h, pool_params->pad_w,
          output, NULL);
    } else {
      ok = st_avgpool2d_nchw(bn_out,
          pool_params->kernel_h, pool_params->kernel_w,
          pool_params->stride_h, pool_params->stride_w,
          pool_params->pad_h, pool_params->pad_w,
          output);
    }
  }

  st_destroy(bn_out);
  return ok;
}

const char *st_conv2d_last_backend(void) { return g_last_backend; }

/* ---- col2im helper (inverse of im2col) ---- */

static void st_col2im(const float *col_data, size_t c, size_t h, size_t w,
                      size_t k_h, size_t k_w, size_t stride_h, size_t stride_w,
                      size_t pad_h, size_t pad_w, size_t dil_h, size_t dil_w,
                      size_t out_h, size_t out_w, float *img_data) {
  /* col_data layout: [out_spatial, patch_size] row-major (same as forward im2col),
   * i.e. col_data[out_row * patch_size + col_idx]. */
  const size_t patch_size = c * k_h * k_w;

  for (size_t ohi = 0; ohi < out_h; ++ohi) {
    for (size_t owi = 0; owi < out_w; ++owi) {
      const size_t out_row = ohi * out_w + owi;
      for (size_t ci = 0; ci < c; ++ci) {
        for (size_t kh = 0; kh < k_h; ++kh) {
          for (size_t kw = 0; kw < k_w; ++kw) {
            const ptrdiff_t ih =
                (ptrdiff_t)(ohi * stride_h + kh * dil_h) - (ptrdiff_t)pad_h;
            const ptrdiff_t iw =
                (ptrdiff_t)(owi * stride_w + kw * dil_w) - (ptrdiff_t)pad_w;
            const size_t col_idx = ((ci * k_h + kh) * k_w + kw);

            if (ih >= 0 && iw >= 0 && (size_t)ih < h && (size_t)iw < w) {
              img_data[ci * h * w + (size_t)ih * w + (size_t)iw] +=
                  col_data[out_row * patch_size + col_idx];
            }
          }
        }
      }
    }
  }
}

/* ---- im2col helper for backward (builds col matrix for one batch element) ---- */

static void st_im2col_for_backward(const float *img_data, size_t c, size_t h,
                                   size_t w, size_t k_h, size_t k_w,
                                   size_t stride_h, size_t stride_w,
                                   size_t pad_h, size_t pad_w, size_t dil_h,
                                   size_t dil_w, size_t out_h, size_t out_w,
                                   float *col_data) {
  const size_t patch_size = c * k_h * k_w;
  const size_t out_spatial = out_h * out_w;

  for (size_t out_row = 0; out_row < out_spatial; ++out_row) {
    const size_t oh = out_row / out_w;
    const size_t ow = out_row % out_w;

    for (size_t ci = 0; ci < c; ++ci) {
      for (size_t kh = 0; kh < k_h; ++kh) {
        for (size_t kw = 0; kw < k_w; ++kw) {
          const ptrdiff_t ih =
              (ptrdiff_t)(oh * stride_h + kh * dil_h) - (ptrdiff_t)pad_h;
          const ptrdiff_t iw =
              (ptrdiff_t)(ow * stride_w + kw * dil_w) - (ptrdiff_t)pad_w;
          const size_t col_idx = (ci * k_h + kh) * k_w + kw;

          float v = 0.0f;
          if (ih >= 0 && iw >= 0 && (size_t)ih < h && (size_t)iw < w) {
            v = img_data[ci * h * w + (size_t)ih * w + (size_t)iw];
          }
          col_data[out_row * patch_size + col_idx] = v;
        }
      }
    }
  }
}

/* ---- Naive reference backward data (kept as fallback) ---- */

static bool st_conv2d_backward_data_naive(const FloatTensor *grad_output,
                                          const FloatTensor *weight,
                                          const StConv2dParams *local,
                                          FloatTensor *grad_input) {
  const size_t n = grad_output->shape[0];
  const size_t c_out = grad_output->shape[1];
  const size_t out_h = grad_output->shape[2];
  const size_t out_w = grad_output->shape[3];

  const size_t c_in = weight->shape[1];
  const size_t k_h = weight->shape[2];
  const size_t k_w = weight->shape[3];

  const size_t h = grad_input->shape[2];
  const size_t w = grad_input->shape[3];

  const size_t stride_h = local->stride_h;
  const size_t stride_w = local->stride_w;
  const size_t pad_h = local->pad_h;
  const size_t pad_w = local->pad_w;
  const size_t dil_h = local->dilation_h;
  const size_t dil_w = local->dilation_w;

#pragma omp parallel for schedule(static) if (n > 1)
  for (size_t ni = 0; ni < n; ++ni) {
    for (size_t co = 0; co < c_out; ++co) {
      for (size_t oh = 0; oh < out_h; ++oh) {
        for (size_t ow = 0; ow < out_w; ++ow) {
          const size_t go_idx =
              ((ni * c_out + co) * out_h + oh) * out_w + ow;
          const float go_val = grad_output->values[go_idx];

          for (size_t ci = 0; ci < c_in; ++ci) {
            for (size_t kh = 0; kh < k_h; ++kh) {
              for (size_t kw = 0; kw < k_w; ++kw) {
                const ptrdiff_t ih =
                    (ptrdiff_t)(oh * stride_h + kh * dil_h) -
                    (ptrdiff_t)pad_h;
                const ptrdiff_t iw =
                    (ptrdiff_t)(ow * stride_w + kw * dil_w) -
                    (ptrdiff_t)pad_w;

                if (ih < 0 || iw < 0 || (size_t)ih >= h ||
                    (size_t)iw >= w) {
                  continue;
                }

                const size_t gi_idx =
                    ((ni * c_in + ci) * h + (size_t)ih) * w + (size_t)iw;
                const size_t w_idx =
                    ((co * c_in + ci) * k_h + kh) * k_w + kw;
                grad_input->values[gi_idx] +=
                    go_val * weight->values[w_idx];
              }
            }
          }
        }
      }
    }
  }

  return true;
}

/* ---- GEMM-based backward data: weight_T × col → col2im ---- */

static bool st_conv2d_backward_data_gemm(const FloatTensor *grad_output,
                                         const FloatTensor *weight,
                                         const StConv2dParams *local,
                                         FloatTensor *grad_input) {
  const size_t n = grad_output->shape[0];
  const size_t c_out = grad_output->shape[1];
  const size_t out_h = grad_output->shape[2];
  const size_t out_w = grad_output->shape[3];

  const size_t c_in = weight->shape[1];
  const size_t k_h = weight->shape[2];
  const size_t k_w = weight->shape[3];

  const size_t h = grad_input->shape[2];
  const size_t w = grad_input->shape[3];

  const size_t out_spatial = out_h * out_w;
  const size_t patch_size = c_in * k_h * k_w;

  /* Weight [Cout, Cin, Kh, Kw] viewed as row-major [c_out, patch_size].
   * In the forward pass, weight is transposed to [patch_size, c_out] and
   * col × w_fwd = y. For backward data:
   * d_col = dy × W_nchw where dy = go^T[out_spatial, c_out]
   * and W_nchw = [c_out, patch_size], giving d_col [out_spatial, patch_size]. */
  FloatMatrix w_mat = {
      .rows = c_out, .cols = patch_size, .capacity = 0,
      .values = weight->values};

  /* d_col buffer: [out_spatial, patch_size] — same layout as forward im2col */
  StWorkspace *ws = st_workspace_get();
  st_workspace_reset(ws);
  float *col_buf = st_workspace_calloc(ws, out_spatial * patch_size);
  if (!col_buf) {
    log_error("Error: st_conv2d_backward_data_gemm allocation failed.");
    return false;
  }

  FloatMatrix d_col = {
      .rows = out_spatial, .cols = patch_size,
      .capacity = out_spatial * patch_size, .values = col_buf};

  for (size_t ni = 0; ni < n; ++ni) {
    /* grad_output_n is stored NCHW as [c_out, out_spatial]. */
    FloatMatrix go_mat = {
        .rows = c_out, .cols = out_spatial, .capacity = 0,
        .values = grad_output->values + ni * c_out * out_spatial};

    /* d_col = go^T × w_nchw
     *       = [out_spatial, c_out] × [c_out, patch_size]
     *       = [out_spatial, patch_size] */
    if (!sm_gemm(&d_col, 1.0f, &go_mat, SM_TRANSPOSE, &w_mat,
                 SM_NO_TRANSPOSE, 0.0f)) {
      log_error("Error: st_conv2d_backward_data_gemm GEMM failed.");
      return false;
    }

    /* col2im: scatter col_buf into grad_input[ni] */
    float *gi_n = grad_input->values + ni * c_in * h * w;
    memset(gi_n, 0, c_in * h * w * sizeof(float));
    st_col2im(col_buf, c_in, h, w, k_h, k_w, local->stride_h, local->stride_w,
              local->pad_h, local->pad_w, local->dilation_h, local->dilation_w,
              out_h, out_w, gi_n);
  }

  return true;
}

/* ---- Winograd F(2×2, 3×3) backward data for stride==1, dilation==1 ---- */

/*
 * Winograd F(2,3) transforms:
 * B^T = [[1, 0, -1, 0],   G = [[1,    0,   0  ],   A^T = [[1, 1, 1, 0],
 *        [0, 1,  1, 0],        [0.5,  0.5, 0.5],          [0, 1,-1, 1]]
 *        [0,-1,  1, 0],        [0.5, -0.5, 0.5],
 *        [0, 1,  0,-1]]        [0,    0,   1  ]]
 *
 * For backward-data with 3×3 kernel, we rotate the kernel 180° (transposed
 * convolution) and apply Winograd F(2,3) on tiles.
 * Input tile: 4×4, output tile: 2×2.
 */

static bool __attribute__((unused)) st_conv2d_backward_data_winograd_3x3(
    const FloatTensor *grad_output, const FloatTensor *weight,
    const StConv2dParams *local, FloatTensor *grad_input) {
  const size_t n = grad_output->shape[0];
  const size_t c_out = grad_output->shape[1];
  const size_t out_h = grad_output->shape[2];
  const size_t out_w = grad_output->shape[3];

  const size_t c_in = weight->shape[1];

  const size_t h = grad_input->shape[2];
  const size_t w = grad_input->shape[3];

  const size_t pad_go_h = out_h + 4;
  const size_t pad_go_w = out_w + 4;

  const size_t expected_h = out_h + 2 - 2 * local->pad_h;
  const size_t expected_w = out_w + 2 - 2 * local->pad_w;

  if (h != expected_h || w != expected_w) {
    return false;  /* Dimensions don't match — fallback. */
  }

  const size_t tile_out = 2;
  const size_t tile_in = 4;

  const size_t tiles_h = (h + tile_out - 1) / tile_out;
  const size_t tiles_w = (w + tile_out - 1) / tile_out;

  StWorkspace *ws = st_workspace_get();
  if (!ws) {
    log_error("Error: st_conv2d_backward_data_winograd_3x3 workspace unavailable.");
    return false;
  }
  st_workspace_reset(ws);

  float *w_rot = st_workspace_alloc(ws, c_in * c_out * 9);
  if (!w_rot) {
    log_error("Error: st_conv2d_backward_data_winograd_3x3 allocation failed.");
    return false;
  }

  for (size_t ci = 0; ci < c_in; ++ci) {
    for (size_t co = 0; co < c_out; ++co) {
      for (size_t kh = 0; kh < 3; ++kh) {
        for (size_t kw = 0; kw < 3; ++kw) {
          w_rot[((ci * c_out + co) * 3 + kh) * 3 + kw] =
              weight->values[((co * c_in + ci) * 3 + (2 - kh)) * 3 +
                             (2 - kw)];
        }
      }
    }
  }

  float *Gw = st_workspace_alloc(ws, c_in * c_out * 16);
  if (!Gw) {
    log_error("Error: st_conv2d_backward_data_winograd_3x3 allocation failed.");
    return false;
  }

  for (size_t ci = 0; ci < c_in; ++ci) {
    for (size_t co = 0; co < c_out; ++co) {
      const float *g = &w_rot[((ci * c_out + co) * 3) * 3];
      float tmp[4][3];

      for (size_t j = 0; j < 3; ++j) {
        tmp[0][j] = g[0 * 3 + j];
        tmp[1][j] = 0.5f * (g[0 * 3 + j] + g[1 * 3 + j] + g[2 * 3 + j]);
        tmp[2][j] = 0.5f * (g[0 * 3 + j] - g[1 * 3 + j] + g[2 * 3 + j]);
        tmp[3][j] = g[2 * 3 + j];
      }

      float *gw_tile = &Gw[(ci * c_out + co) * 16];
      for (size_t i = 0; i < 4; ++i) {
        gw_tile[i * 4 + 0] = tmp[i][0];
        gw_tile[i * 4 + 1] =
            0.5f * (tmp[i][0] + tmp[i][1] + tmp[i][2]);
        gw_tile[i * 4 + 2] =
            0.5f * (tmp[i][0] - tmp[i][1] + tmp[i][2]);
        gw_tile[i * 4 + 3] = tmp[i][2];
      }
    }
  }

  float *padded_go = st_workspace_calloc(ws, n * c_out * pad_go_h * pad_go_w);
  if (!padded_go) {
    log_error("Error: st_conv2d_backward_data_winograd_3x3 allocation failed.");
    return false;
  }

  for (size_t ni = 0; ni < n; ++ni) {
    for (size_t co = 0; co < c_out; ++co) {
      for (size_t oh = 0; oh < out_h; ++oh) {
        for (size_t ow_i = 0; ow_i < out_w; ++ow_i) {
          padded_go[((ni * c_out + co) * pad_go_h + (oh + 2)) * pad_go_w +
                    (ow_i + 2)] =
              grad_output->values[((ni * c_out + co) * out_h + oh) * out_w +
                                  ow_i];
        }
      }
    }
  }

#pragma omp parallel for schedule(static) if (n > 1)
  for (size_t ni = 0; ni < n; ++ni) {
    for (size_t ci = 0; ci < c_in; ++ci) {
      float *gi_plane = grad_input->values + (ni * c_in + ci) * h * w;

      for (size_t th = 0; th < tiles_h; ++th) {
        for (size_t tw = 0; tw < tiles_w; ++tw) {
          float out_tile[4] = {0};

          for (size_t co = 0; co < c_out; ++co) {
            float d[4][4];
            const size_t base_h = th * tile_out;
            const size_t base_w = tw * tile_out;

            for (size_t i = 0; i < tile_in; ++i) {
              for (size_t j = 0; j < tile_in; ++j) {
                const size_t ph = base_h + i;
                const size_t pw = base_w + j;
                if (ph < pad_go_h && pw < pad_go_w) {
                  d[i][j] = padded_go[((ni * c_out + co) * pad_go_h + ph) *
                                          pad_go_w +
                                      pw];
                } else {
                  d[i][j] = 0.0f;
                }
              }
            }

            float BtdB[4][4];
            float tmp2[4][4];
            for (size_t j = 0; j < 4; ++j) {
              tmp2[0][j] = d[0][j] - d[2][j];
              tmp2[1][j] = d[1][j] + d[2][j];
              tmp2[2][j] = -d[1][j] + d[2][j];
              tmp2[3][j] = d[1][j] - d[3][j];
            }
            for (size_t i = 0; i < 4; ++i) {
              BtdB[i][0] = tmp2[i][0] - tmp2[i][2];
              BtdB[i][1] = tmp2[i][1] + tmp2[i][2];
              BtdB[i][2] = -tmp2[i][1] + tmp2[i][2];
              BtdB[i][3] = tmp2[i][1] - tmp2[i][3];
            }

            const float *gw_tile = &Gw[(ci * c_out + co) * 16];
            float M[4][4];
            for (size_t i = 0; i < 4; ++i) {
              for (size_t j = 0; j < 4; ++j) {
                M[i][j] = BtdB[i][j] * gw_tile[i * 4 + j];
              }
            }

            float tmp3[2][4];
            for (size_t j = 0; j < 4; ++j) {
              tmp3[0][j] = M[0][j] + M[1][j] + M[2][j];
              tmp3[1][j] = M[1][j] - M[2][j] + M[3][j];
            }
            out_tile[0] += tmp3[0][0] + tmp3[0][1] + tmp3[0][2];
            out_tile[1] += tmp3[0][1] - tmp3[0][2] + tmp3[0][3];
            out_tile[2] += tmp3[1][0] + tmp3[1][1] + tmp3[1][2];
            out_tile[3] += tmp3[1][1] - tmp3[1][2] + tmp3[1][3];
          }

          for (size_t i = 0; i < tile_out; ++i) {
            for (size_t j = 0; j < tile_out; ++j) {
              const size_t oh_pos = th * tile_out + i;
              const size_t ow_pos = tw * tile_out + j;
              if (oh_pos < h && ow_pos < w) {
                gi_plane[oh_pos * w + ow_pos] += out_tile[i * tile_out + j];
              }
            }
          }
        }
      }
    }
  }

  return true;
}

/* ---- Backward: gradient w.r.t. input ---- */

bool st_conv2d_backward_data_nchw(const FloatTensor *grad_output,
                                  const FloatTensor *weight,
                                  const StConv2dParams *params,
                                  FloatTensor *grad_input) {
  /* ---- bf16 promotion ---- */
  const bool need_bf16 =
      (grad_output && grad_output->dtype == ST_DTYPE_BF16) ||
      (weight && weight->dtype == ST_DTYPE_BF16) ||
      (grad_input && grad_input->dtype == ST_DTYPE_BF16);

  if (need_bf16) {
    FloatTensor *go_f32 = (grad_output->dtype == ST_DTYPE_BF16)
                              ? st_to_f32(grad_output)
                              : (FloatTensor *)grad_output;
    FloatTensor *w_f32 = (weight->dtype == ST_DTYPE_BF16)
                             ? st_to_f32(weight)
                             : (FloatTensor *)weight;
    FloatTensor *gi_f32 = st_create(grad_input->ndim, grad_input->shape);
    if (!go_f32 || !w_f32 || !gi_f32) {
      if (go_f32 != grad_output) st_destroy(go_f32);
      if (w_f32 != weight) st_destroy(w_f32);
      st_destroy(gi_f32);
      return false;
    }

    bool ok = st_conv2d_backward_data_nchw(go_f32, w_f32, params, gi_f32);

    if (ok && grad_input->dtype == ST_DTYPE_BF16) {
      st_f32_to_bf16_bulk(gi_f32->values, (uint16_t *)grad_input->values,
                          grad_input->numel);
    } else if (ok) {
      memcpy(grad_input->values, gi_f32->values,
             grad_input->numel * sizeof(float));
    }

    if (go_f32 != grad_output) st_destroy(go_f32);
    if (w_f32 != weight) st_destroy(w_f32);
    st_destroy(gi_f32);
    return ok;
  }

  if (!st_conv2d_is_valid_tensor(grad_output, 4) ||
      !st_conv2d_is_valid_tensor(weight, 4) ||
      !st_conv2d_is_valid_tensor(grad_input, 4)) {
    log_error(
        "Error: st_conv2d_backward_data_nchw expects valid 4D tensors.");
    return false;
  }
  if (!st_is_contiguous(grad_output) || !st_is_contiguous(weight) ||
      !st_is_contiguous(grad_input)) {
    log_error(
        "Error: st_conv2d_backward_data_nchw requires contiguous tensors.");
    return false;
  }

  StConv2dParams local = st_conv2d_default_params();
  if (params) {
    local = *params;
  }

  const size_t n = grad_output->shape[0];
  const size_t c_out = grad_output->shape[1];
  const size_t out_h = grad_output->shape[2];
  const size_t out_w = grad_output->shape[3];

  const size_t w_c_out = weight->shape[0];
  const size_t c_in = weight->shape[1];
  const size_t k_h = weight->shape[2];
  const size_t k_w = weight->shape[3];

  if (c_out != w_c_out) {
    log_error("Error: st_conv2d_backward_data_nchw channel mismatch.");
    return false;
  }

  if (grad_input->shape[0] != n || grad_input->shape[1] != c_in) {
    log_error("Error: st_conv2d_backward_data_nchw grad_input shape mismatch.");
    return false;
  }

  memset(grad_input->values, 0, grad_input->numel * sizeof(float));

  const double macs = (double)n * (double)c_out * (double)out_h *
                      (double)out_w * (double)c_in * (double)k_h * (double)k_w;
  if (macs >= 1.0e3 && local.backend != ST_CONV_BACKEND_REFERENCE) {
    bool ok = st_conv2d_backward_data_gemm(grad_output, weight, &local,
                                           grad_input);
    if (ok) {
      return true;
    }
    memset(grad_input->values, 0, grad_input->numel * sizeof(float));
  }

  return st_conv2d_backward_data_naive(grad_output, weight, &local,
                                       grad_input);
}

/* ---- Naive reference backward weight (kept as fallback) ---- */

static bool st_conv2d_backward_weight_naive(const FloatTensor *input,
                                            const FloatTensor *grad_output,
                                            const StConv2dParams *local,
                                            FloatTensor *grad_weight) {
  const size_t n = input->shape[0];
  const size_t c_in = input->shape[1];
  const size_t h = input->shape[2];
  const size_t w = input->shape[3];

  const size_t c_out = grad_output->shape[1];
  const size_t out_h = grad_output->shape[2];
  const size_t out_w = grad_output->shape[3];

  const size_t k_h = grad_weight->shape[2];
  const size_t k_w = grad_weight->shape[3];

  const size_t stride_h = local->stride_h;
  const size_t stride_w = local->stride_w;
  const size_t pad_h = local->pad_h;
  const size_t pad_w = local->pad_w;
  const size_t dil_h = local->dilation_h;
  const size_t dil_w = local->dilation_w;

  for (size_t ni = 0; ni < n; ++ni) {
    for (size_t co = 0; co < c_out; ++co) {
      for (size_t oh = 0; oh < out_h; ++oh) {
        for (size_t ow = 0; ow < out_w; ++ow) {
          const size_t go_idx =
              ((ni * c_out + co) * out_h + oh) * out_w + ow;
          const float go_val = grad_output->values[go_idx];

          for (size_t ci = 0; ci < c_in; ++ci) {
            for (size_t kh = 0; kh < k_h; ++kh) {
              for (size_t kw = 0; kw < k_w; ++kw) {
                const ptrdiff_t ih =
                    (ptrdiff_t)(oh * stride_h + kh * dil_h) -
                    (ptrdiff_t)pad_h;
                const ptrdiff_t iw =
                    (ptrdiff_t)(ow * stride_w + kw * dil_w) -
                    (ptrdiff_t)pad_w;

                if (ih < 0 || iw < 0 || (size_t)ih >= h ||
                    (size_t)iw >= w) {
                  continue;
                }

                const size_t in_idx =
                    ((ni * c_in + ci) * h + (size_t)ih) * w + (size_t)iw;
                const size_t gw_idx =
                    ((co * c_in + ci) * k_h + kh) * k_w + kw;
                grad_weight->values[gw_idx] +=
                    go_val * input->values[in_idx];
              }
            }
          }
        }
      }
    }
  }

  return true;
}

/* ---- GEMM-based backward weight: grad_output_reshaped × col_T ---- */

static bool st_conv2d_backward_weight_gemm(const FloatTensor *input,
                                           const FloatTensor *grad_output,
                                           const StConv2dParams *local,
                                           FloatTensor *grad_weight) {
  const size_t n = input->shape[0];
  const size_t c_in = input->shape[1];
  const size_t h = input->shape[2];
  const size_t w = input->shape[3];

  const size_t c_out = grad_output->shape[1];
  const size_t out_h = grad_output->shape[2];
  const size_t out_w = grad_output->shape[3];

  const size_t k_h = grad_weight->shape[2];
  const size_t k_w = grad_weight->shape[3];

  const size_t out_spatial = out_h * out_w;
  const size_t patch_size = c_in * k_h * k_w;

  StWorkspace *ws = st_workspace_get();
  st_workspace_reset(ws);

  float *col_buf = st_workspace_alloc(ws, out_spatial * patch_size);
  if (!col_buf) {
    log_error("Error: st_conv2d_backward_weight_gemm allocation failed.");
    return false;
  }

  FloatMatrix gw_mat = {.rows = c_out, .cols = patch_size,
                        .capacity = c_out * patch_size,
                        .values = grad_weight->values};

  memset(grad_weight->values, 0, grad_weight->numel * sizeof(float));

  for (size_t ni = 0; ni < n; ++ni) {
    const float *in_n = input->values + ni * c_in * h * w;
    st_im2col_for_backward(in_n, c_in, h, w, k_h, k_w, local->stride_h,
                           local->stride_w, local->pad_h, local->pad_w,
                           local->dilation_h, local->dilation_w, out_h, out_w,
                           col_buf);

    FloatMatrix go_mat = {
        .rows = c_out, .cols = out_spatial, .capacity = 0,
        .values = grad_output->values + ni * c_out * out_spatial};
    FloatMatrix col_mat = {
        .rows = out_spatial, .cols = patch_size, .capacity = 0,
        .values = col_buf};

    if (!sm_gemm(&gw_mat, 1.0f, &go_mat, SM_NO_TRANSPOSE, &col_mat,
                 SM_NO_TRANSPOSE, 1.0f)) {
      log_error("Error: st_conv2d_backward_weight_gemm GEMM failed.");
      return false;
    }
  }

  return true;
}

/* ---- Backward: gradient w.r.t. weight ---- */

bool st_conv2d_backward_weight_nchw(const FloatTensor *input,
                                    const FloatTensor *grad_output,
                                    const StConv2dParams *params,
                                    FloatTensor *grad_weight) {
  /* ---- bf16 promotion ---- */
  const bool need_bf16 =
      (input && input->dtype == ST_DTYPE_BF16) ||
      (grad_output && grad_output->dtype == ST_DTYPE_BF16) ||
      (grad_weight && grad_weight->dtype == ST_DTYPE_BF16);

  if (need_bf16) {
    FloatTensor *in_f32 = (input->dtype == ST_DTYPE_BF16)
                              ? st_to_f32(input)
                              : (FloatTensor *)input;
    FloatTensor *go_f32 = (grad_output->dtype == ST_DTYPE_BF16)
                              ? st_to_f32(grad_output)
                              : (FloatTensor *)grad_output;
    FloatTensor *gw_f32 = st_create(grad_weight->ndim, grad_weight->shape);
    if (!in_f32 || !go_f32 || !gw_f32) {
      if (in_f32 != input) st_destroy(in_f32);
      if (go_f32 != grad_output) st_destroy(go_f32);
      st_destroy(gw_f32);
      return false;
    }

    bool ok = st_conv2d_backward_weight_nchw(in_f32, go_f32, params, gw_f32);

    if (ok && grad_weight->dtype == ST_DTYPE_BF16) {
      st_f32_to_bf16_bulk(gw_f32->values, (uint16_t *)grad_weight->values,
                          grad_weight->numel);
    } else if (ok) {
      memcpy(grad_weight->values, gw_f32->values,
             grad_weight->numel * sizeof(float));
    }

    if (in_f32 != input) st_destroy(in_f32);
    if (go_f32 != grad_output) st_destroy(go_f32);
    st_destroy(gw_f32);
    return ok;
  }

  if (!st_conv2d_is_valid_tensor(input, 4) ||
      !st_conv2d_is_valid_tensor(grad_output, 4) ||
      !st_conv2d_is_valid_tensor(grad_weight, 4)) {
    log_error(
        "Error: st_conv2d_backward_weight_nchw expects valid 4D tensors.");
    return false;
  }
  if (!st_is_contiguous(input) || !st_is_contiguous(grad_output) ||
      !st_is_contiguous(grad_weight)) {
    log_error(
        "Error: st_conv2d_backward_weight_nchw requires contiguous tensors.");
    return false;
  }

  StConv2dParams local = st_conv2d_default_params();
  if (params) {
    local = *params;
  }

  const size_t n = input->shape[0];
  const size_t c_in = input->shape[1];
  (void)input->shape[2];
  (void)input->shape[3];

  const size_t c_out = grad_output->shape[1];
  const size_t out_h = grad_output->shape[2];
  const size_t out_w = grad_output->shape[3];

  if (grad_weight->shape[0] != c_out || grad_weight->shape[1] != c_in) {
    log_error(
        "Error: st_conv2d_backward_weight_nchw grad_weight shape mismatch.");
    return false;
  }

  const size_t k_h = grad_weight->shape[2];
  const size_t k_w = grad_weight->shape[3];

  memset(grad_weight->values, 0, grad_weight->numel * sizeof(float));

  const double macs = (double)n * (double)c_out * (double)out_h *
                      (double)out_w * (double)c_in * (double)k_h * (double)k_w;
  if (macs >= 1.0e4 && local.backend != ST_CONV_BACKEND_REFERENCE) {
    bool ok = st_conv2d_backward_weight_gemm(input, grad_output, &local,
                                             grad_weight);
    if (ok) {
      return true;
    }
    memset(grad_weight->values, 0, grad_weight->numel * sizeof(float));
  }

  return st_conv2d_backward_weight_naive(input, grad_output, &local,
                                         grad_weight);
}

/* ---- Backward: gradient w.r.t. bias ---- */

bool st_conv2d_backward_bias(const FloatTensor *grad_output,
                             FloatTensor *grad_bias) {
  /* ---- bf16 promotion ---- */
  const bool need_bf16 =
      (grad_output && grad_output->dtype == ST_DTYPE_BF16) ||
      (grad_bias && grad_bias->dtype == ST_DTYPE_BF16);

  if (need_bf16) {
    FloatTensor *go_f32 = (grad_output->dtype == ST_DTYPE_BF16)
                              ? st_to_f32(grad_output)
                              : (FloatTensor *)grad_output;
    FloatTensor *gb_f32 = st_create(grad_bias->ndim, grad_bias->shape);
    if (!go_f32 || !gb_f32) {
      if (go_f32 != grad_output) st_destroy(go_f32);
      st_destroy(gb_f32);
      return false;
    }

    bool ok = st_conv2d_backward_bias(go_f32, gb_f32);

    if (ok && grad_bias->dtype == ST_DTYPE_BF16) {
      st_f32_to_bf16_bulk(gb_f32->values, (uint16_t *)grad_bias->values,
                          grad_bias->numel);
    } else if (ok) {
      memcpy(grad_bias->values, gb_f32->values,
             grad_bias->numel * sizeof(float));
    }

    if (go_f32 != grad_output) st_destroy(go_f32);
    st_destroy(gb_f32);
    return ok;
  }

  if (!st_conv2d_is_valid_tensor(grad_output, 4)) {
    log_error("Error: st_conv2d_backward_bias expects valid 4D grad_output.");
    return false;
  }
  if (grad_bias == NULL || grad_bias->values == NULL || grad_bias->ndim != 1 ||
      !st_is_contiguous(grad_bias)) {
    log_error(
        "Error: st_conv2d_backward_bias grad_bias must be contiguous 1D.");
    return false;
  }
  if (!st_is_contiguous(grad_output)) {
    log_error(
        "Error: st_conv2d_backward_bias requires contiguous grad_output.");
    return false;
  }

  const size_t n = grad_output->shape[0];
  const size_t c_out = grad_output->shape[1];
  const size_t out_h = grad_output->shape[2];
  const size_t out_w = grad_output->shape[3];

  if (grad_bias->shape[0] != c_out) {
    log_error("Error: st_conv2d_backward_bias grad_bias shape mismatch.");
    return false;
  }

  memset(grad_bias->values, 0, c_out * sizeof(float));

  const size_t out_spatial = out_h * out_w;

  for (size_t ni = 0; ni < n; ++ni) {
    for (size_t co = 0; co < c_out; ++co) {
      const float *plane =
          grad_output->values + (ni * c_out + co) * out_spatial;
      float sum = 0.0f;
#if defined(USE_ACCELERATE)
      vDSP_sve(plane, 1, &sum, (vDSP_Length)out_spatial);
#else
      for (size_t i = 0; i < out_spatial; ++i) {
        sum += plane[i];
      }
#endif
      grad_bias->values[co] += sum;
    }
  }

  return true;
}

bool st_conv_set_mps_thresholds(double macs_threshold,
                                size_t out_elems_threshold) {
  if (!isfinite(macs_threshold) || macs_threshold <= 0.0 ||
      out_elems_threshold == 0u) {
    return false;
  }

  g_mps_macs_threshold = macs_threshold;
  g_mps_out_elems_threshold = out_elems_threshold;
  atomic_store_explicit(&g_mps_thresholds_initialized, true,
                        memory_order_release);
  return true;
}

void st_conv_get_mps_thresholds(double *out_macs_threshold,
                                size_t *out_out_elems_threshold) {
  st_conv_init_mps_thresholds_once();
  if (out_macs_threshold != NULL) {
    *out_macs_threshold = g_mps_macs_threshold;
  }
  if (out_out_elems_threshold != NULL) {
    *out_out_elems_threshold = g_mps_out_elems_threshold;
  }
}

void st_conv_reload_mps_thresholds_from_env(void) {
  g_mps_macs_threshold = ST_CONV_MPS_MACS_THRESHOLD_DEFAULT;
  g_mps_out_elems_threshold = ST_CONV_MPS_OUT_ELEMS_THRESHOLD_DEFAULT;

  const char *macs_env = getenv("MMATRIX_ST_CONV_MPS_MACS_THRESHOLD");
  if (macs_env != NULL) {
    double parsed = 0.0;
    if (st_parse_positive_double(macs_env, &parsed)) {
      g_mps_macs_threshold = parsed;
    } else {
      log_error("Error: invalid MMATRIX_ST_CONV_MPS_MACS_THRESHOLD, using default.");
    }
  }

  const char *out_elems_env = getenv("MMATRIX_ST_CONV_MPS_OUT_ELEMS_THRESHOLD");
  if (out_elems_env != NULL) {
    size_t parsed = 0;
    if (st_parse_positive_size_t(out_elems_env, &parsed)) {
      g_mps_out_elems_threshold = parsed;
    } else {
      log_error(
          "Error: invalid MMATRIX_ST_CONV_MPS_OUT_ELEMS_THRESHOLD, using default.");
    }
  }

  atomic_store_explicit(&g_mps_thresholds_initialized, true,
                        memory_order_release);
}
