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

#include "color-range.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#define DE265_RANGE_HAVE_X86 1
#endif

namespace {

constexpr int kMinBitDepth = 8;
constexpr int kMaxBitDepth = 16;

int clamp_int(int value, int low, int high)
{
  if (value < low) return low;
  if (value > high) return high;
  return value;
}

bool valid_bit_depth(int bits)
{
  return bits >= kMinBitDepth && bits <= kMaxBitDepth;
}

int bytes_per_sample(int bit_depth)
{
  return (bit_depth + 7) / 8;
}

/* Nominal interval of a range/bit-depth combination. */
void nominal_bounds(de265_color_range range, int bit_depth, int chroma_channel,
                    int* black, int* white)
{
  const int shift = bit_depth - 8;
  if (range == DE265_COLOR_RANGE_FULL) {
    *black = 0;
    *white = (1 << bit_depth) - 1;
  } else {
    /* Limited range (video_full_range_flag == 0):
     * luma   16..235 scaled to the bit depth,
     * chroma 16..240 scaled to the bit depth (center code 128). */
    *black = 16 << shift;
    *white = (chroma_channel ? 240 : 235) << shift;
  }
}

int64_t round_div_signed(int64_t numerator, int64_t denominator)
{
  // denominator > 0; round to nearest, ties away from zero.
  if (numerator >= 0) {
    return (numerator + denominator / 2) / denominator;
  }
  return -((-numerator + denominator / 2) / denominator);
}

#if defined(DE265_RANGE_HAVE_X86)
bool avx2_available()
{
  static const bool supported = []() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") != 0;
  }();
  static const bool disabled = []() {
    const char* env = std::getenv("DE265_RANGE_NO_AVX2");
    return env != nullptr && env[0] == '1';
  }();
  return supported && !disabled;
}
#else
bool avx2_available() { return false; }
#endif

/* Per-plane transform state: the precomputed mapping LUT plus the fast
 * path parameters decided at plan-build time. */
struct PlaneTransform {
  int src_bit_depth = 8;
  int dst_bit_depth = 8;
  int src_black = 0;
  int src_white = 255;
  int dst_black = 0;
  int dst_white = 255;
  bool clamp_to_nominal = true;
  de265_range_rounding rounding = DE265_RANGE_ROUND_NEAREST;
  bool use_avx2_8_8 = false;
  bool use_avx2_8_16 = false;
  int dst_max = 255;

  /* LUT indexed by every possible source code value; entries are in
   * destination code units (fits uint16_t for dst bit depths <= 16). */
  std::vector<uint16_t> lut;

  /* Fixed-point affine parameters for the 8-bit -> 8-bit AVX2 kernel:
   * mapped = dst_black + ((clamped_x - src_black) * fp_k + fp_bias) >> fp_shift
   * with fp_k = floor(2^fp_shift * (dst_white-dst_black)/(src_white-src_black)). */
  int fp_k = 0;
  int fp_bias = 0;
  int fp_shift = 20;
};

void build_plane_lut(PlaneTransform& t)
{
  const int src_max = (1 << t.src_bit_depth) - 1;
  const int dst_max = (1 << t.dst_bit_depth) - 1;
  t.lut.assign(static_cast<size_t>(src_max) + 1, 0);
  t.dst_max = dst_max;

  const int64_t src_span = static_cast<int64_t>(t.src_white) - t.src_black;
  const int64_t dst_span = static_cast<int64_t>(t.dst_white) - t.dst_black;

  for (int x = 0; x <= src_max; ++x) {
    int mapped_input = x;
    if (t.clamp_to_nominal) {
      mapped_input = clamp_int(x, t.src_black, t.src_white);
    }
    const int64_t q = static_cast<int64_t>(mapped_input) - t.src_black;
    int64_t mapped;
    if (t.rounding == DE265_RANGE_ROUND_NEAREST) {
      mapped = static_cast<int64_t>(t.dst_black) + round_div_signed(q * dst_span, src_span);
    } else {
      mapped = static_cast<int64_t>(t.dst_black) + (q * dst_span) / src_span;
    }
    mapped = clamp_int(static_cast<int>(mapped), 0, dst_max);
    t.lut[static_cast<size_t>(x)] = static_cast<uint16_t>(mapped);
  }

  t.use_avx2_8_8 =
      t.src_bit_depth == 8 && t.dst_bit_depth == 8 &&
      t.clamp_to_nominal &&
      t.rounding == DE265_RANGE_ROUND_NEAREST &&
      src_span > 0 && dst_span > 0 &&
      avx2_available();

  if (t.use_avx2_8_8) {
    t.fp_shift = 20;
    const int64_t scale = (static_cast<int64_t>(1) << t.fp_shift);
    /* Ceiling reciprocal: the fixed-point approximation then never lands
     * below an exact half-integer tie, so the kernel reproduces the
     * half-away-from-zero reference rounding for every code value. The
     * upward error is < q/2^20 (well below the 1/(2*den) boundary gap
     * for 8-bit source spans). */
    t.fp_k = static_cast<int>((scale * dst_span + src_span - 1) / src_span);
    t.fp_bias = 1 << (t.fp_shift - 1);
  }

  /* 8-bit source -> 10-bit destination fast path. The 32-bit fixed-point
   * product stays below 2^31 for the 10-bit endpoint spans. */
  t.use_avx2_8_16 =
      t.src_bit_depth == 8 && t.dst_bit_depth == 10 &&
      t.clamp_to_nominal &&
      t.rounding == DE265_RANGE_ROUND_NEAREST &&
      src_span > 0 && dst_span > 0 &&
      avx2_available();

  if (t.use_avx2_8_16 && t.fp_k == 0) {
    t.fp_shift = 20;
    const int64_t scale = (static_cast<int64_t>(1) << t.fp_shift);
    t.fp_k = static_cast<int>((scale * dst_span + src_span - 1) / src_span);
    t.fp_bias = 1 << (t.fp_shift - 1);
  }
}

struct PlanRow {
  de265_range_plan_entry pub{};
  de265_range_options options = de265_range_default_options();
  std::array<PlaneTransform, 3> plane;
};

} // namespace

struct de265_range_plan_table {
  de265_range_options options;
  std::vector<std::unique_ptr<PlanRow>> rows;
};

extern "C" DE265_RANGE_API de265_range_options de265_range_default_options(void)
{
  de265_range_options opts{};
  opts.infer_policy = DE265_RANGE_INFER_LIMITED_SPEC;
  opts.rounding = DE265_RANGE_ROUND_NEAREST;
  opts.clamp_to_nominal = 1;
  opts.detect_oob = 1;
  return opts;
}

extern "C" DE265_RANGE_API int de265_range_nominal_bounds(de265_color_range range,
                                                          int bit_depth,
                                                          int chroma_channel,
                                                          int* black, int* white)
{
  if (!black || !white || !valid_bit_depth(bit_depth)) return DE265_RANGE_EINVAL;
  if (range != DE265_COLOR_RANGE_LIMITED && range != DE265_COLOR_RANGE_FULL) {
    return DE265_RANGE_EINVAL;
  }
  nominal_bounds(range, bit_depth, chroma_channel != 0, black, white);
  return DE265_RANGE_OK;
}

extern "C" DE265_RANGE_API const char* de265_range_name(de265_color_range range)
{
  switch (range) {
    case DE265_COLOR_RANGE_LIMITED: return "limited";
    case DE265_COLOR_RANGE_FULL:    return "full";
    case DE265_COLOR_RANGE_UNKNOWN: return "unknown";
  }
  return "invalid";
}

extern "C" DE265_RANGE_API const char* de265_range_method_name(de265_range_scale_method method)
{
  switch (method) {
    case DE265_RANGE_SCALE_IDENTITY:        return "identity";
    case DE265_RANGE_SCALE_RANGE:            return "range-mapping";
    case DE265_RANGE_SCALE_BITDEPTH:        return "bit-depth-scale";
    case DE265_RANGE_SCALE_RANGE_BITDEPTH:   return "range+bit-depth";
    case DE265_RANGE_SCALE_INVALID:          return "invalid";
  }
  return "invalid";
}

namespace {

/* Statistical inference for missing range markers. Scans the luma plane
 * and classifies the extrema/usage. Returns UNKNOWN when no samples are
 * available so the caller can apply the spec default. */
de265_color_range infer_range_from_samples(const de265_range_frame_desc& desc)
{
  const void* data = desc.infer_plane[0];
  const int width = desc.infer_width[0];
  const int height = desc.infer_height[0];
  const ptrdiff_t stride = desc.infer_stride_samples[0];
  if (!data || width <= 0 || height <= 0 || stride <= 0 ||
      !valid_bit_depth(desc.bit_depth_y)) {
    return DE265_COLOR_RANGE_UNKNOWN;
  }

  const int bits = desc.bit_depth_y;
  const int src_max = (1 << bits) - 1;
  const int scale = 1 << (bits - 8); /* one 8-bit code step in this depth */
  const int limited_black = 16 * scale;
  const int limited_white = 235 * scale;
  const int tolerance = 2 * scale;

  int minimum = src_max;
  int maximum = 0;

  if (bits <= 8) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (int y = 0; y < height; ++y) {
      const uint8_t* row = p + static_cast<size_t>(y) * stride;
      for (int x = 0; x < width; ++x) {
        minimum = std::min(minimum, static_cast<int>(row[x]));
        maximum = std::max(maximum, static_cast<int>(row[x]));
      }
    }
  } else {
    const uint16_t* p = static_cast<const uint16_t*>(data);
    for (int y = 0; y < height; ++y) {
      const uint16_t* row = p + static_cast<size_t>(y) * stride;
      for (int x = 0; x < width; ++x) {
        minimum = std::min(minimum, static_cast<int>(row[x]));
        maximum = std::max(maximum, static_cast<int>(row[x]));
      }
    }
  }

  /* Uses (almost) the full code extent -> full/PC range. */
  if (minimum <= tolerance && maximum >= src_max - tolerance) {
    return DE265_COLOR_RANGE_FULL;
  }
  /* Stays inside the nominal studio interval -> limited/TV range. */
  if (minimum >= limited_black - tolerance &&
      maximum <= limited_white + tolerance) {
    return DE265_COLOR_RANGE_LIMITED;
  }
  return DE265_COLOR_RANGE_UNKNOWN;
}

/* Resolve the source range for one descriptor. Sets inferred=1 when the
 * result comes from a missing marker + policy rather than an explicit
 * marker/hint. */
de265_color_range resolve_source_range(const de265_range_frame_desc& desc,
                                       const de265_range_options& options,
                                       int* inferred)
{
  *inferred = 0;
  if (desc.source_range_hint == DE265_COLOR_RANGE_LIMITED ||
      desc.source_range_hint == DE265_COLOR_RANGE_FULL) {
    return desc.source_range_hint;
  }
  if (desc.has_full_range_flag) {
    return desc.full_range_flag ? DE265_COLOR_RANGE_FULL
                                 : DE265_COLOR_RANGE_LIMITED;
  }

  /* Marker absent: apply the configured inference policy. */
  *inferred = 1;
  switch (options.infer_policy) {
    case DE265_RANGE_INFER_FULL:
      return DE265_COLOR_RANGE_FULL;
    case DE265_RANGE_INFER_FROM_SAMPLES: {
      const de265_color_range guessed = infer_range_from_samples(desc);
      if (guessed != DE265_COLOR_RANGE_UNKNOWN) return guessed;
      /* ambiguous content: spec default */
      return DE265_COLOR_RANGE_LIMITED;
    }
    case DE265_RANGE_INFER_LIMITED_SPEC:
    default:
      return DE265_COLOR_RANGE_LIMITED;
  }
}

bool valid_range_value(de265_color_range range)
{
  return range == DE265_COLOR_RANGE_UNKNOWN ||
         range == DE265_COLOR_RANGE_LIMITED ||
         range == DE265_COLOR_RANGE_FULL;
}

bool valid_method_inputs(const de265_range_frame_desc& desc)
{
  if (desc.chroma_format < 0 || desc.chroma_format > 3) return false;
  if (!valid_bit_depth(desc.bit_depth_y)) return false;
  if (desc.bit_depth_c != 0 && !valid_bit_depth(desc.bit_depth_c)) return false;
  if (desc.target_bit_depth_y != 0 && !valid_bit_depth(desc.target_bit_depth_y))
    return false;
  if (desc.target_bit_depth_c != 0 && !valid_bit_depth(desc.target_bit_depth_c))
    return false;
  if (!valid_range_value(desc.source_range_hint) ||
      !valid_range_value(desc.target_range)) {
    return false;
  }
  return true;
}

de265_range_scale_method decide_method(de265_color_range src, de265_color_range dst,
                                       const int src_bits[3], const int dst_bits[3],
                                       int plane_count)
{
  const bool range_changed = (src != dst);
  bool depth_changed = false;
  for (int c = 0; c < plane_count; ++c) {
    if (src_bits[c] != dst_bits[c]) depth_changed = true;
  }
  if (!range_changed && !depth_changed) return DE265_RANGE_SCALE_IDENTITY;
  if (range_changed && !depth_changed) return DE265_RANGE_SCALE_RANGE;
  if (!range_changed && depth_changed) return DE265_RANGE_SCALE_BITDEPTH;
  return DE265_RANGE_SCALE_RANGE_BITDEPTH;
}

/* ---- out-of-range scanning ------------------------------------------------ */

template <class Pixel>
void scan_oob_scalar(const Pixel* data, int width, int height,
                     ptrdiff_t stride_samples, int black, int white,
                     de265_range_plane_report* report)
{
  report->samples_scanned = 0;
  report->oob_below = 0;
  report->oob_above = 0;
  report->min_value = (1 << (sizeof(Pixel) * 8)) - 1;
  report->max_value = 0;
  report->first_oob_x = -1;
  report->first_oob_y = -1;

  for (int y = 0; y < height; ++y) {
    const Pixel* row = data + static_cast<size_t>(y) * stride_samples;
    for (int x = 0; x < width; ++x) {
      const int value = static_cast<int>(row[x]);
      ++report->samples_scanned;
      report->min_value = std::min(report->min_value, value);
      report->max_value = std::max(report->max_value, value);
      if (value < black) {
        ++report->oob_below;
        if (report->first_oob_x < 0) {
          report->first_oob_x = x;
          report->first_oob_y = y;
        }
      } else if (value > white) {
        ++report->oob_above;
        if (report->first_oob_x < 0) {
          report->first_oob_x = x;
          report->first_oob_y = y;
        }
      }
    }
  }
  if (report->samples_scanned == 0) {
    report->min_value = 0;
    report->max_value = 0;
  }
}

#if defined(DE265_RANGE_HAVE_X86)
__attribute__((target("avx2")))
void scan_oob_8_avx2(const uint8_t* data, int width, int height,
                     ptrdiff_t stride_samples, int black, int white,
                     de265_range_plane_report* report)
{
  report->samples_scanned = 0;
  report->oob_below = 0;
  report->oob_above = 0;
  report->min_value = 255;
  report->max_value = 0;
  report->first_oob_x = -1;
  report->first_oob_y = -1;

  const __m256i bias = _mm256_set1_epi8(static_cast<char>(0x80));
  const __m256i vb = _mm256_set1_epi8(static_cast<char>(black & 0xff));
  const __m256i vw = _mm256_set1_epi8(static_cast<char>(white & 0xff));
  const __m256i vb_xor = _mm256_xor_si256(vb, bias);
  const __m256i vw_xor = _mm256_xor_si256(vw, bias);
  __m256i vmin = _mm256_set1_epi8(static_cast<char>(0xff));
  __m256i vmax = _mm256_setzero_si256();

  for (int y = 0; y < height; ++y) {
    const uint8_t* row = data + static_cast<size_t>(y) * stride_samples;
    int x = 0;
    for (; x + 32 <= width; x += 32) {
      const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + x));
      report->samples_scanned += 32;
      vmin = _mm256_min_epu8(vmin, v);
      vmax = _mm256_max_epu8(vmax, v);
      const __m256i vx = _mm256_xor_si256(v, bias);
      const uint32_t below_mask = static_cast<uint32_t>(
          _mm256_movemask_epi8(_mm256_cmpgt_epi8(vb_xor, vx)));
      const uint32_t above_mask = static_cast<uint32_t>(
          _mm256_movemask_epi8(_mm256_cmpgt_epi8(vx, vw_xor)));
      report->oob_below += static_cast<uint64_t>(__builtin_popcount(below_mask));
      report->oob_above += static_cast<uint64_t>(__builtin_popcount(above_mask));
      if (report->first_oob_x < 0) {
        const uint32_t any = below_mask | above_mask;
        if (any) {
          report->first_oob_x = x + __builtin_ctz(any);
          report->first_oob_y = y;
        }
      }
    }
    for (; x < width; ++x) {
      const int value = row[x];
      ++report->samples_scanned;
      report->min_value = std::min(report->min_value, value);
      report->max_value = std::max(report->max_value, value);
      if (value < black || value > white) {
        if (value < black) ++report->oob_below;
        else ++report->oob_above;
        if (report->first_oob_x < 0) {
          report->first_oob_x = x;
          report->first_oob_y = y;
        }
      }
    }
  }

  uint8_t tmp[32];
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp), vmin);
  for (int i = 0; i < 32; ++i) report->min_value = std::min(report->min_value, static_cast<int>(tmp[i]));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp), vmax);
  for (int i = 0; i < 32; ++i) report->max_value = std::max(report->max_value, static_cast<int>(tmp[i]));
}

__attribute__((target("avx2")))
void scan_oob_16_avx2(const uint16_t* data, int width, int height,
                      ptrdiff_t stride_samples, int black, int white,
                      de265_range_plane_report* report)
{
  report->samples_scanned = 0;
  report->oob_below = 0;
  report->oob_above = 0;
  report->min_value = 65535;
  report->max_value = 0;
  report->first_oob_x = -1;
  report->first_oob_y = -1;

  const __m256i bias = _mm256_set1_epi16(static_cast<int16_t>(0x8000));
  const __m256i vb_xor = _mm256_xor_si256(_mm256_set1_epi16(static_cast<int16_t>(black)), bias);
  const __m256i vw_xor = _mm256_xor_si256(_mm256_set1_epi16(static_cast<int16_t>(white)), bias);
  __m256i vmin = _mm256_set1_epi16(static_cast<int16_t>(0xffff));
  __m256i vmax = _mm256_setzero_si256();

  for (int y = 0; y < height; ++y) {
    const uint16_t* row = data + static_cast<size_t>(y) * stride_samples;
    int x = 0;
    for (; x + 16 <= width; x += 16) {
      const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + x));
      report->samples_scanned += 16;
      vmin = _mm256_min_epu16(vmin, v);
      vmax = _mm256_max_epu16(vmax, v);
      const __m256i vx = _mm256_xor_si256(v, bias);
      /* Each 16-bit compare lane yields 0xFFFF or 0x0000, so movemask
       * has two equal bits per sample; divide the popcount by two. */
      const uint32_t below_mask = static_cast<uint32_t>(
          _mm256_movemask_epi8(_mm256_cmpgt_epi16(vb_xor, vx)));
      const uint32_t above_mask = static_cast<uint32_t>(
          _mm256_movemask_epi8(_mm256_cmpgt_epi16(vx, vw_xor)));
      const uint64_t below_count = __builtin_popcount(below_mask) / 2;
      const uint64_t above_count = __builtin_popcount(above_mask) / 2;
      report->oob_below += below_count;
      report->oob_above += above_count;
      if (report->first_oob_x < 0) {
        const uint32_t any = (below_mask | above_mask);
        if (any) {
          report->first_oob_x = x + static_cast<int>(__builtin_ctz(any) / 2);
          report->first_oob_y = y;
        }
      }
    }
    for (; x < width; ++x) {
      const int value = row[x];
      ++report->samples_scanned;
      report->min_value = std::min(report->min_value, value);
      report->max_value = std::max(report->max_value, value);
      if (value < black || value > white) {
        if (value < black) ++report->oob_below;
        else ++report->oob_above;
        if (report->first_oob_x < 0) {
          report->first_oob_x = x;
          report->first_oob_y = y;
        }
      }
    }
  }

  uint16_t tmp[16];
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp), vmin);
  for (int i = 0; i < 16; ++i) report->min_value = std::min(report->min_value, static_cast<int>(tmp[i]));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp), vmax);
  for (int i = 0; i < 16; ++i) report->max_value = std::max(report->max_value, static_cast<int>(tmp[i]));
}
#endif

void scan_plane_oob(de265_color_range range, int bit_depth, int chroma_channel,
                    const void* data, int width, int height,
                    ptrdiff_t stride_samples, de265_range_plane_report* report)
{
  int black = 0, white = 0;
  nominal_bounds(range, bit_depth, chroma_channel, &black, &white);

  if (bit_depth <= 8) {
#if defined(DE265_RANGE_HAVE_X86)
    if (avx2_available()) {
      scan_oob_8_avx2(static_cast<const uint8_t*>(data), width, height,
                      stride_samples, black, white, report);
      return;
    }
#endif
    scan_oob_scalar<uint8_t>(static_cast<const uint8_t*>(data), width, height,
                             stride_samples, black, white, report);
  } else {
#if defined(DE265_RANGE_HAVE_X86)
    if (avx2_available()) {
      scan_oob_16_avx2(static_cast<const uint16_t*>(data), width, height,
                       stride_samples, black, white, report);
      return;
    }
#endif
    scan_oob_scalar<uint16_t>(static_cast<const uint16_t*>(data), width, height,
                              stride_samples, black, white, report);
  }
}

/* ---- pixel conversion ---------------------------------------------------- */

template <class SrcPixel, class DstPixel>
void convert_plane_lut(const SrcPixel* src, DstPixel* dst, int width, int height,
                        ptrdiff_t src_stride, ptrdiff_t dst_stride,
                        const PlaneTransform& transform)
{
  const uint16_t* lut = transform.lut.data();
  for (int y = 0; y < height; ++y) {
    const SrcPixel* src_row = src + static_cast<size_t>(y) * src_stride;
    DstPixel* dst_row = dst + static_cast<size_t>(y) * dst_stride;
    for (int x = 0; x < width; ++x) {
      dst_row[x] = static_cast<DstPixel>(lut[static_cast<unsigned>(src_row[x])]);
    }
  }
}

void copy_plane_bytes(const void* src, void* dst, int width_samples, int height,
                      int bytes_per_pixel, ptrdiff_t src_stride_samples,
                      ptrdiff_t dst_stride_samples)
{
  const size_t row_bytes = static_cast<size_t>(width_samples) * bytes_per_pixel;
  const uint8_t* src_bytes = static_cast<const uint8_t*>(src);
  uint8_t* dst_bytes = static_cast<uint8_t*>(dst);
  for (int y = 0; y < height; ++y) {
    std::memcpy(dst_bytes + static_cast<size_t>(y) * dst_stride_samples * bytes_per_pixel,
                src_bytes + static_cast<size_t>(y) * src_stride_samples * bytes_per_pixel,
                row_bytes);
  }
}

#if defined(DE265_RANGE_HAVE_X86)
/* Fast 8-bit -> 8-bit affine range mapping. The fixed-point constants are
 * precise enough to reproduce the integer reference rounding for every
 * input code (verified exhaustively by the color-range test). */
__attribute__((target("avx2")))
void convert_8_8_avx2(const uint8_t* src, uint8_t* dst, int width, int height,
                      ptrdiff_t src_stride, ptrdiff_t dst_stride,
                      const PlaneTransform& t)
{
  const __m256i v_src_black = _mm256_set1_epi16(static_cast<int16_t>(t.src_black));
  const __m256i v_src_white = _mm256_set1_epi16(static_cast<int16_t>(t.src_white));
  const __m256i v_k = _mm256_set1_epi32(t.fp_k);
  const __m256i v_bias = _mm256_set1_epi32(t.fp_bias);
  const __m256i v_dst_black = _mm256_set1_epi32(t.dst_black);
  const __m256i v_zero = _mm256_setzero_si256();
  const __m256i v_255 = _mm256_set1_epi32(255);
  const int shift = t.fp_shift;

  for (int y = 0; y < height; ++y) {
    const uint8_t* src_row = src + static_cast<size_t>(y) * src_stride;
    uint8_t* dst_row = dst + static_cast<size_t>(y) * dst_stride;
    int x = 0;
    for (; x + 16 <= width; x += 16) {
      for (int group = 0; group < 2; ++group) {
        const uint8_t* group_src = src_row + x + group * 8;
        uint8_t* group_dst = dst_row + x + group * 8;

        const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(group_src));
        __m256i values = _mm256_cvtepu8_epi16(bytes);
        values = _mm256_max_epu16(values, v_src_black);
        values = _mm256_min_epu16(values, v_src_white);
        const __m256i q16 = _mm256_sub_epi16(values, v_src_black);
        const __m256i q32 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(q16));

        __m256i mapped = _mm256_mullo_epi32(q32, v_k);
        mapped = _mm256_add_epi32(mapped, v_bias);
        mapped = _mm256_srli_epi32(mapped, shift);
        mapped = _mm256_add_epi32(mapped, v_dst_black);
        mapped = _mm256_max_epi32(mapped, v_zero);
        mapped = _mm256_min_epi32(mapped, v_255);

        const __m128i low4 = _mm256_castsi256_si128(mapped);
        const __m128i high4 = _mm256_extracti128_si256(mapped, 1);
        const __m128i packed16 = _mm_packs_epi32(low4, high4);
        const __m128i packed8 = _mm_packus_epi16(packed16, packed16);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(group_dst), packed8);
      }
    }
    for (; x < width; ++x) {
      dst_row[x] = static_cast<uint8_t>(t.lut[src_row[x]]);
    }
  }
}

/* Fast 8-bit -> 10-bit affine range/bit-depth mapping with 16-bit output. */
__attribute__((target("avx2")))
void convert_8_16_avx2(const uint8_t* src, uint16_t* dst, int width, int height,
                      ptrdiff_t src_stride, ptrdiff_t dst_stride,
                      const PlaneTransform& t)
{
  const __m256i v_src_black = _mm256_set1_epi16(static_cast<int16_t>(t.src_black));
  const __m256i v_src_white = _mm256_set1_epi16(static_cast<int16_t>(t.src_white));
  const __m256i v_k = _mm256_set1_epi32(t.fp_k);
  const __m256i v_bias = _mm256_set1_epi32(t.fp_bias);
  const __m256i v_dst_black = _mm256_set1_epi32(t.dst_black);
  const __m256i v_zero = _mm256_setzero_si256();
  const __m256i v_dst_max = _mm256_set1_epi32(t.dst_max);
  const int shift = t.fp_shift;

  for (int y = 0; y < height; ++y) {
    const uint8_t* src_row = src + static_cast<size_t>(y) * src_stride;
    uint16_t* dst_row = dst + static_cast<size_t>(y) * dst_stride;
    int x = 0;
    for (; x + 16 <= width; x += 16) {
      for (int group = 0; group < 2; ++group) {
        const uint8_t* group_src = src_row + x + group * 8;
        uint16_t* group_dst = dst_row + x + group * 8;

        const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(group_src));
        __m256i values = _mm256_cvtepu8_epi16(bytes);
        values = _mm256_max_epu16(values, v_src_black);
        values = _mm256_min_epu16(values, v_src_white);
        const __m256i q16 = _mm256_sub_epi16(values, v_src_black);
        const __m256i q32 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(q16));

        __m256i mapped = _mm256_mullo_epi32(q32, v_k);
        mapped = _mm256_add_epi32(mapped, v_bias);
        mapped = _mm256_srli_epi32(mapped, shift);
        mapped = _mm256_add_epi32(mapped, v_dst_black);
        mapped = _mm256_max_epi32(mapped, v_zero);
        mapped = _mm256_min_epi32(mapped, v_dst_max);

        const __m128i low4 = _mm256_castsi256_si128(mapped);
        const __m128i high4 = _mm256_extracti128_si256(mapped, 1);
        const __m128i packed16 = _mm_packs_epi32(low4, high4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(group_dst), packed16);
      }
    }
    for (; x < width; ++x) {
      dst_row[x] = t.lut[src_row[x]];
    }
  }
}
#endif

void convert_plane(const PlanRow& row, int plane,
                   const de265_range_frame_planes* planes)
{
  const PlaneTransform& t = row.plane[plane];
  const int src_bits = row.pub.source_bit_depth[plane];
  const int dst_bits = row.pub.target_bit_depth[plane];
  const int width = planes->width[plane];
  const int height = planes->height[plane];

  const void* src = planes->src[plane];
  void* dst = planes->dst[plane];
  const ptrdiff_t src_stride = planes->src_stride_samples[plane];
  const ptrdiff_t dst_stride = planes->dst_stride_samples[plane];

  if (row.pub.method == DE265_RANGE_SCALE_IDENTITY && src_bits == dst_bits) {
    copy_plane_bytes(src, dst, width, height, bytes_per_sample(src_bits),
                     src_stride, dst_stride);
    return;
  }

#if defined(DE265_RANGE_HAVE_X86)
  if (t.use_avx2_8_8 && src_bits == 8 && dst_bits == 8) {
    convert_8_8_avx2(static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst),
                     width, height, src_stride, dst_stride, t);
    return;
  }
  if (t.use_avx2_8_16 && src_bits == 8 && dst_bits > 8) {
    convert_8_16_avx2(static_cast<const uint8_t*>(src), static_cast<uint16_t*>(dst),
                      width, height, src_stride, dst_stride, t);
    return;
  }
#endif

  if (src_bits <= 8 && dst_bits <= 8) {
    convert_plane_lut<uint8_t, uint8_t>(static_cast<const uint8_t*>(src),
                                         static_cast<uint8_t*>(dst),
                                         width, height, src_stride, dst_stride, t);
  } else if (src_bits <= 8 && dst_bits > 8) {
    convert_plane_lut<uint8_t, uint16_t>(static_cast<const uint8_t*>(src),
                                         static_cast<uint16_t*>(dst),
                                         width, height, src_stride, dst_stride, t);
  } else if (src_bits > 8 && dst_bits <= 8) {
    convert_plane_lut<uint16_t, uint8_t>(static_cast<const uint16_t*>(src),
                                          static_cast<uint8_t*>(dst),
                                          width, height, src_stride, dst_stride, t);
  } else {
    convert_plane_lut<uint16_t, uint16_t>(static_cast<const uint16_t*>(src),
                                          static_cast<uint16_t*>(dst),
                                          width, height, src_stride, dst_stride, t);
  }
}

void format_plan_row(const de265_range_plan_entry& e, std::string* out)
{
  char line[256];
  std::snprintf(line, sizeof(line),
               "%-6d %-12lld %-8s %-8s %-17s y:%d->%d c:%d->%d%s\n",
               e.frame_index,
               static_cast<long long>(e.pts),
               de265_range_name(e.source_range),
               de265_range_name(e.target_range),
               de265_range_method_name(e.method),
               e.source_bit_depth[0], e.target_bit_depth[0],
               e.source_bit_depth[1], e.target_bit_depth[1],
               e.source_range_inferred ? "  inferred" : "");
  out->append(line);
}

} // namespace

extern "C" DE265_RANGE_API de265_range_plan_table*
de265_range_plan_build(const de265_range_frame_desc* frames, int num_frames,
                       const de265_range_options* options, int* out_error)
{
  if (out_error) *out_error = DE265_RANGE_OK;
  if (num_frames < 0 || (num_frames > 0 && frames == nullptr)) {
    if (out_error) *out_error = DE265_RANGE_EINVAL;
    return nullptr;
  }

  const de265_range_options opts = options ? *options : de265_range_default_options();
  if (opts.infer_policy < DE265_RANGE_INFER_LIMITED_SPEC ||
      opts.infer_policy > DE265_RANGE_INFER_FROM_SAMPLES ||
      opts.rounding < DE265_RANGE_ROUND_NEAREST ||
      opts.rounding > DE265_RANGE_ROUND_TRUNC) {
    if (out_error) *out_error = DE265_RANGE_EINVAL;
    return nullptr;
  }

  std::unique_ptr<de265_range_plan_table> table(new (std::nothrow) de265_range_plan_table());
  if (!table) {
    if (out_error) *out_error = DE265_RANGE_ENOMEM;
    return nullptr;
  }
  table->options = opts;
  table->rows.reserve(static_cast<size_t>(num_frames));

  for (int i = 0; i < num_frames; ++i) {
    const de265_range_frame_desc& desc = frames[i];
    if (!valid_method_inputs(desc)) {
      if (out_error) *out_error = DE265_RANGE_EUNSUPPORTED;
      return nullptr;
    }

    std::unique_ptr<PlanRow> row(new (std::nothrow) PlanRow());
    if (!row) {
      if (out_error) *out_error = DE265_RANGE_ENOMEM;
      return nullptr;
    }
    row->options = opts;

    const int src_y = desc.bit_depth_y;
    const int src_c = desc.bit_depth_c > 0 ? desc.bit_depth_c : src_y;
    const int dst_y = desc.target_bit_depth_y > 0 ? desc.target_bit_depth_y : src_y;
    const int dst_c = desc.target_bit_depth_c > 0 ? desc.target_bit_depth_c : src_c;
    const int src_bits[3] = { src_y, src_c, src_c };
    const int dst_bits[3] = { dst_y, dst_c, dst_c };
    const int plane_count = (desc.chroma_format == 0) ? 1 : 3;

    int inferred = 0;
    const de265_color_range src_range = resolve_source_range(desc, opts, &inferred);
    const de265_color_range dst_range =
        desc.target_range == DE265_COLOR_RANGE_UNKNOWN ? src_range : desc.target_range;

    for (int c = 0; c < plane_count; ++c) {
      PlaneTransform& tr = row->plane[c];
      tr.src_bit_depth = src_bits[c];
      tr.dst_bit_depth = dst_bits[c];
      tr.clamp_to_nominal = opts.clamp_to_nominal != 0;
      tr.rounding = opts.rounding;
      nominal_bounds(src_range, src_bits[c], c != 0, &tr.src_black, &tr.src_white);
      nominal_bounds(dst_range, dst_bits[c], c != 0, &tr.dst_black, &tr.dst_white);
      build_plane_lut(tr);
    }

    de265_range_plan_entry& pub = row->pub;
    pub = de265_range_plan_entry{};
    pub.frame_index = desc.frame_index;
    pub.pts = desc.pts;
    pub.source_range = src_range;
    pub.target_range = dst_range;
    pub.method = decide_method(src_range, dst_range, src_bits, dst_bits, plane_count);
    for (int c = 0; c < 3; ++c) {
      pub.source_bit_depth[c] = src_bits[c];
      pub.target_bit_depth[c] = dst_bits[c];
    }
    pub.chroma_format = desc.chroma_format;
    pub.source_range_inferred = inferred;
    pub.infer_policy = opts.infer_policy;
    pub.internal = row.get();

    table->rows.push_back(std::move(row));
  }

  return table.release();
}

extern "C" DE265_RANGE_API void de265_range_plan_free(de265_range_plan_table* table)
{
  delete table;
}

extern "C" DE265_RANGE_API int de265_range_plan_count(const de265_range_plan_table* table)
{
  return table ? static_cast<int>(table->rows.size()) : 0;
}

extern "C" DE265_RANGE_API const de265_range_plan_entry*
de265_range_plan_get(const de265_range_plan_table* table, int index)
{
  if (!table || index < 0 || index >= static_cast<int>(table->rows.size())) return nullptr;
  return &table->rows[static_cast<size_t>(index)]->pub;
}

extern "C" DE265_RANGE_API const de265_range_plan_entry*
de265_range_plan_find_frame(const de265_range_plan_table* table, int frame_index)
{
  if (!table) return nullptr;
  for (const auto& row : table->rows) {
    if (row->pub.frame_index == frame_index) return &row->pub;
  }
  return nullptr;
}

extern "C" DE265_RANGE_API int de265_range_plan_dump(const de265_range_plan_table* table,
                                                      char* buf, size_t buf_size)
{
  std::string text;
  text += "frame  pts          source   target   method             bits(Y/C)      note\n";
  text += "-----  -----------  -------- -------- ------------------ -------------- ------------\n";
  if (table) {
    for (const auto& row : table->rows) {
      format_plan_row(row->pub, &text);
    }
  }
  if (buf && buf_size > 0) {
    const size_t copy = std::min(buf_size - 1, text.size());
    std::memcpy(buf, text.data(), copy);
    buf[copy] = '\0';
  }
  return static_cast<int>(text.size());
}

extern "C" DE265_RANGE_API int de265_range_detect_oob(de265_color_range range,
                                                      int bit_depth,
                                                      int chroma_channel,
                                                      const void* data,
                                                      int width, int height,
                                                      ptrdiff_t stride_samples,
                                                      de265_range_plane_report* report)
{
  if (!data || !report || width <= 0 || height <= 0 || stride_samples <= 0 ||
      !valid_bit_depth(bit_depth) ||
      (range != DE265_COLOR_RANGE_LIMITED && range != DE265_COLOR_RANGE_FULL)) {
    return DE265_RANGE_EINVAL;
  }
  scan_plane_oob(range, bit_depth, chroma_channel, data, width, height,
                 stride_samples, report);
  return DE265_RANGE_OK;
}

extern "C" DE265_RANGE_API int de265_range_convert(const de265_range_plan_entry* plan,
                                                   const de265_range_frame_planes* planes,
                                                   de265_range_report* report)
{
  if (!plan || !planes || !plan->internal) return DE265_RANGE_EINVAL;
  PlanRow* row = static_cast<PlanRow*>(plan->internal);

  const int plane_count = (plan->chroma_format == 0) ? 1 : 3;
  for (int c = 0; c < plane_count; ++c) {
    if (!planes->src[c] || !planes->dst[c] ||
        planes->width[c] <= 0 || planes->height[c] <= 0 ||
        planes->src_stride_samples[c] <= 0 || planes->dst_stride_samples[c] <= 0) {
      return DE265_RANGE_EINVAL;
    }
  }

  de265_range_report local_report{};
  de265_range_report* stats = report ? report : &local_report;
  if (report) std::memset(report, 0, sizeof(*report));

  for (int c = 0; c < plane_count; ++c) {
    if (row->options.detect_oob) {
      scan_plane_oob(plan->source_range, plan->source_bit_depth[c], c != 0,
                     planes->src[c], planes->width[c], planes->height[c],
                     planes->src_stride_samples[c], &stats->plane[c]);
    }
    convert_plane(*row, c, planes);
    stats->total_oob += stats->plane[c].oob_below + stats->plane[c].oob_above;
    if (stats->plane[c].oob_below + stats->plane[c].oob_above > 0) {
      ++stats->planes_with_oob;
    }
  }

  return DE265_RANGE_OK;
}

extern "C" DE265_RANGE_API int de265_range_convert_frame(const de265_range_frame_desc* desc,
                                                         const de265_range_frame_planes* planes,
                                                         const de265_range_options* options,
                                                         de265_range_report* report)
{
  int error = DE265_RANGE_OK;
  de265_range_plan_table* table =
      de265_range_plan_build(desc, 1, options, &error);
  if (!table) return error;

  const de265_range_plan_entry* plan = de265_range_plan_get(table, 0);
  const int result = de265_range_convert(plan, planes, report);
  de265_range_plan_free(table);
  return result;
}
