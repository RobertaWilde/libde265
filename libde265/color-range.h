/*
 * H.265 video codec.
 * Copyright (c) 2026 libde265 contributors
 *
 * This file is part of libde265.
 *
 * libde265 is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as
 * published by the Free Software Foundation, either version 3 of
 * the License, or (at your option) any later version.
 *
 * libde265 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with libde265.  If not, see <http://www.gnu.org/licenses/>.
 */

#ifndef LIBDE265_COLOR_RANGE_H
#define LIBDE265_COLOR_RANGE_H

/* Color-range consistency handling for decoded frames.
 *
 * The module turns the per-frame range markers of an H.265 stream
 * (VUI video_signal_type_present_flag / video_full_range_flag, see
 * ITU-T H.265 Annex E.2.1) into an explicit, auditable conversion plan:
 *
 *     +--------+------------+------------+------------------+
 *     | frame  | source     | target     | scaling method   |
 *     +--------+------------+------------+------------------+
 *     | 0      | limited    | full       | range            |
 *     | 1      | full       | limited    | range            |
 *     | 2      | limited    | limited    | bit-depth        |
 *     | ...    |            |            |                  |
 *     +--------+------------+------------+------------------+
 *
 * The whole table is built and every row's scaling method is decided
 * *before* any pixel is touched (de265_range_plan_build). Conversion
 * (de265_range_convert) only executes the pre-decided row. This prevents
 * the "limited <-> full round trip crushes the shadows" class of bugs
 * caused by converting with the wrong direction, applying the transform
 * twice, or ignoring the bit depth when scaling the nominal endpoints.
 *
 * Out-of-range samples (values outside the nominal interval of the
 * resolved source range and bit depth) are detected and reported per
 * plane while the conversion runs; they are clamped to the destination
 * bounds by default instead of being silently wrapped or truncated.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque decoded frame type from de265.h / image.h. */
struct de265_image;

/* Exported API marker. The module is compiled into libde265 with
 * LIBDE265_EXPORTS; when the header is used standalone the functions are
 * still globally visible on ELF targets. */
#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(LIBDE265_EXPORTS)
#    define DE265_RANGE_API __declspec(dllexport)
#  else
#    define DE265_RANGE_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define DE265_RANGE_API __attribute__((visibility("default")))
#else
#  define DE265_RANGE_API
#endif

#define DE265_RANGE_OK            0
#define DE265_RANGE_EINVAL       -1  /* invalid argument / inconsistent descriptor */
#define DE265_RANGE_ENOMEM       -2  /* allocation failure */
#define DE265_RANGE_EUNSUPPORTED  -3  /* bit depth / format not supported */

/* Color range of the samples in a frame, matching the H.265
 * video_full_range_flag semantics:
 *   LIMITED (flag == 0): studio/TV range. At bit depth b the nominal
 *       luma interval is [16*2^(b-8), 235*2^(b-8)] and the chroma
 *       interval is [16*2^(b-8), 240*2^(b-8)].
 *   FULL    (flag == 1): full/PC range, nominal interval [0, 2^b-1].
 *   UNKNOWN: no marker information; resolved by the inference policy
 *       while building the plan table.
 */
typedef enum de265_color_range {
  DE265_COLOR_RANGE_UNKNOWN = 0,
  DE265_COLOR_RANGE_LIMITED = 1,
  DE265_COLOR_RANGE_FULL    = 2
} de265_color_range;

/* The scaling method decided for a table row before conversion.
 * This is the "scaling method" column of the plan table. */
typedef enum de265_range_scale_method {
  DE265_RANGE_SCALE_INVALID        = 0,
  DE265_RANGE_SCALE_IDENTITY       = 1, /* ranges and bit depths equal: copy */
  DE265_RANGE_SCALE_RANGE          = 2, /* range mapping only, same depth */
  DE265_RANGE_SCALE_BITDEPTH       = 3, /* bit-depth rescale only, same range */
  DE265_RANGE_SCALE_RANGE_BITDEPTH = 4  /* range mapping + bit-depth rescale */
} de265_range_scale_method;

/* Policy used to resolve the source range when the range marker is
 * missing (no video_signal_type / VUI, or has_full_range_flag == 0). */
typedef enum de265_range_infer_policy {
  /* Spec default: H.265 initializes video_full_range_flag to 0, i.e.
   * missing marker means LIMITED range. */
  DE265_RANGE_INFER_LIMITED_SPEC = 0,
  /* Always assume FULL range when the marker is missing. */
  DE265_RANGE_INFER_FULL         = 1,
  /* Inspect the sample extrema/histogram and infer LIMITED vs FULL.
   * Falls back to DE265_RANGE_INFER_LIMITED_SPEC when ambiguous. */
  DE265_RANGE_INFER_FROM_SAMPLES = 2
} de265_range_infer_policy;

/* Bit-depth scaling / rounding behavior. */
typedef enum de265_range_rounding {
  DE265_RANGE_ROUND_NEAREST = 0, /* round to nearest, ties away from zero */
  DE265_RANGE_ROUND_TRUNC   = 1  /* truncate (fast, loses precision) */
} de265_range_rounding;

/* Options for plan construction and conversion. Pass NULL for defaults. */
typedef struct de265_range_options {
  de265_range_infer_policy infer_policy; /* default: LIMITED_SPEC */
  de265_range_rounding     rounding;     /* default: NEAREST */
  /* Clamp samples outside the destination legal interval. Default 1.
   * When 0, mapped values are clamped only to the destination element
   * range [0, 2^dst_bits-1] (required to keep buffers in bounds). */
  int clamp_to_nominal;
  /* Run out-of-range detection during de265_range_convert. Default 1. */
  int detect_oob;
  /* Reserved for future ABI growth; zero-initialize. */
  int reserved[4];
} de265_range_options;

/* Metadata describing one frame as input to the planner.
 * Pixel pointers are optional and only used by the sample-based
 * inference policy; the planner never modifies them. */
typedef struct de265_range_frame_desc {
  /* Table key: frame sequence number (e.g. decode order / POC index). */
  int frame_index;
  /* Optional presentation timestamp; carried through to the plan row. */
  int64_t pts;

  /* Range marker parsed from the bitstream. has_full_range_flag=0 means
   * the marker is absent (VUI video_signal_type not present). */
  int has_full_range_flag;
  int full_range_flag; /* value of video_full_range_flag when present */

  /* Optional explicit source range override. UNKNOWN derives the source
   * range from the marker and the inference policy. */
  de265_color_range source_range_hint;
  /* Requested target range. UNKNOWN keeps the resolved source range. */
  de265_color_range target_range;

  /* Source bit depths per plane (8..16). bit_depth_c <= 0 inherits
   * bit_depth_y (HEVC Main profile: both 8). */
  int bit_depth_y;
  int bit_depth_c;
  /* Target bit depths; <= 0 keeps the corresponding source depth. */
  int target_bit_depth_y;
  int target_bit_depth_c;

  /* de265_chroma value: 0 mono, 1 4:2:0, 2 4:2:2, 3 4:4:4. */
  int chroma_format;

  /* Optional sample buffers for DE265_RANGE_INFER_FROM_SAMPLES. Strides
   * are row pitches in *samples* (matches de265_image stride semantics). */
  const void* infer_plane[3];
  int         infer_stride_samples[3];
  int         infer_width[3];
  int         infer_height[3];
} de265_range_frame_desc;

/* Plane buffers for executing one plan row. Strides are row pitches in
 * samples; the byte pitch is stride * ((bit_depth+7)/8). Source and
 * destination may use different bit depths and therefore different
 * element sizes. */
typedef struct de265_range_frame_planes {
  const void* src[3];
  void*       dst[3];
  ptrdiff_t   src_stride_samples[3];
  ptrdiff_t   dst_stride_samples[3];
  int         width[3];   /* plane width in samples */
  int         height[3]; /* plane height in samples */
} de265_range_frame_planes;

/* Out-of-range statistics for one plane. "Nominal" refers to the resolved
 * source range and source bit depth (e.g. limited 8-bit luma:
 * legal interval [16,235]). */
typedef struct de265_range_plane_report {
  uint64_t samples_scanned;
  uint64_t oob_below;   /* samples < nominal black */
  uint64_t oob_above;   /* samples > nominal white */
  int      min_value;
  int      max_value;
  int      first_oob_x; /* coordinates of the first out-of-range sample, */
  int      first_oob_y; /* -1 if none */
} de265_range_plane_report;

typedef struct de265_range_report {
  de265_range_plane_report plane[3];
  uint64_t total_oob;
  int      planes_with_oob;
} de265_range_report;

/* One row of the plan table: the auditable decision for a single frame.
 * The fields are read-only after de265_range_plan_build returns. */
typedef struct de265_range_plan_entry {
  int                       frame_index;
  int64_t                   pts;
  de265_color_range         source_range;        /* resolved source range */
  de265_color_range         target_range;        /* resolved target range */
  de265_range_scale_method   method;             /* decided scaling method */
  int                       source_bit_depth[3];
  int                       target_bit_depth[3];
  int                       chroma_format;
  /* 1 if source_range was produced by inference because the marker was
   * missing; 0 if it came from an explicit marker/hint. */
  int                       source_range_inferred;
  de265_range_infer_policy   infer_policy;
  /* Opaque per-row transform state (LUTs/kernel parameters), owned by
   * the table. Do not touch. */
  void*                     internal;
} de265_range_plan_entry;

/* Opaque plan table: owns all rows and their transform state. */
typedef struct de265_range_plan_table de265_range_plan_table;

/* Return default options (infer LIMITED_SPEC, nearest rounding, clamp,
 * OOB scan enabled). */
DE265_RANGE_API de265_range_options de265_range_default_options(void);

/* Resolve the nominal legal interval [black, white] for a range and bit
 * depth. chroma_channel != 0 selects the chroma white endpoint 240*2^(b-8)
 * instead of the luma 235*2^(b-8). Returns DE265_RANGE_OK or
 * DE265_RANGE_EINVAL for unsupported bit depths. */
DE265_RANGE_API int de265_range_nominal_bounds(de265_color_range range,
                                               int bit_depth,
                                               int chroma_channel,
                                               int* black, int* white);

/* Human-readable names for logging / table dumps. */
DE265_RANGE_API const char* de265_range_name(de265_color_range range);
DE265_RANGE_API const char* de265_range_method_name(de265_range_scale_method method);

/* Build the complete "frame - source range - target range - scaling
 * method" table. Every row is planned (range resolution, bit-depth
 * scaling, method selection and LUT construction) before this function
 * returns; no pixel conversion happens here. Returns NULL on failure
 * (invalid descriptors or out-of-memory); on failure *out_error may be
 * set to a DE265_RANGE_* code when non-NULL. */
DE265_RANGE_API de265_range_plan_table*
de265_range_plan_build(const de265_range_frame_desc* frames, int num_frames,
                       const de265_range_options* options, int* out_error);

DE265_RANGE_API void de265_range_plan_free(de265_range_plan_table* table);

DE265_RANGE_API int de265_range_plan_count(const de265_range_plan_table* table);

/* Get row by table position (0..count-1). */
DE265_RANGE_API const de265_range_plan_entry*
de265_range_plan_get(const de265_range_plan_table* table, int index);

/* Look up a row by frame_index; returns NULL if absent. */
DE265_RANGE_API const de265_range_plan_entry*
de265_range_plan_find_frame(const de265_range_plan_table* table, int frame_index);

/* Write the table as a readable text table (one row per frame with the
 * four required columns plus bit depths). Returns the number of bytes
 * that would have been written (like snprintf); buf may be NULL. */
DE265_RANGE_API int de265_range_plan_dump(const de265_range_plan_table* table,
                                          char* buf, size_t buf_size);

/* Detect out-of-range samples in a single plane without converting.
 * range/bit_depth describe the source samples. */
DE265_RANGE_API int de265_range_detect_oob(de265_color_range range, int bit_depth,
                                          int chroma_channel,
                                          const void* data,
                                          int width, int height,
                                          ptrdiff_t stride_samples,
                                          de265_range_plane_report* report);

/* Execute one pre-planned row. The plan entry must belong to a table
 * returned by de265_range_plan_build and the table must stay alive.
 * Plan/decision happened at build time; this only scales pixels and
 * collects the OOB report. Returns DE265_RANGE_OK on success. */
DE265_RANGE_API int de265_range_convert(const de265_range_plan_entry* plan,
                                        const de265_range_frame_planes* planes,
                                        de265_range_report* report);

/* One-shot convenience: builds a one-row plan table (decision first),
 * converts the frame and frees the table. Equivalent to
 * de265_range_plan_build() + de265_range_convert() + free(). */
DE265_RANGE_API int de265_range_convert_frame(const de265_range_frame_desc* desc,
                                              const de265_range_frame_planes* planes,
                                              const de265_range_options* options,
                                              de265_range_report* report);

/* Bridge to a decoded libde265 image: builds the one-row plan from the
 * image's SPS bit depths and its VUI range marker (including whether the
 * marker is present via video_signal_type_present_flag), then converts
 * the image planes into caller-provided destination buffers. Only the
 * dst[] pointers of dst_planes are used; the destination shares the
 * image's plane geometry (stride/dimensions/bit depth), so each dst
 * buffer must hold at least stride_samples * plane_height samples (use
 * de265_get_image_plane()'s byte stride for allocation). */
DE265_RANGE_API int de265_range_convert_image(const struct de265_image* image,
                                              de265_color_range target_range,
                                              const de265_range_options* options,
                                              const de265_range_frame_planes* dst_planes,
                                              de265_range_report* report);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* LIBDE265_COLOR_RANGE_H */
