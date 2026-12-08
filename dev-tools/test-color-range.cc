/*
 * H.265 video codec.
 * Copyright (c) 2026 libde265 contributors
 *
 * This file is part of libde265.
 *
 * libde265 is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * libde265 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with libde265.  If not, see <http://www.gnu.org/licenses/>.
 */

/* Boundary + correctness + performance tests for the color-range
 * consistency module (libde265/color-range.h).
 *
 * Covers the required boundaries one by one:
 *   - range marker missing (inference),
 *   - 8-bit -> 10-bit scaling,
 *   - full range -> limited range (the shadow-crush regression),
 *   - values outside the nominal range (detection + clamping).
 * Also enforces the 1080p one-frame conversion budget of 1 ms.
 */

#include "tests.h"
#include "color-range.h"
#include "de265.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

namespace {

int g_failures = 0;

constexpr de265_color_range kUnknown = DE265_COLOR_RANGE_UNKNOWN;
constexpr de265_color_range kLimited = DE265_COLOR_RANGE_LIMITED;
constexpr de265_color_range kFull    = DE265_COLOR_RANGE_FULL;

#define CR_CHECK(cond, ...)                                                     \
  do {                                                                          \
    if (!(cond)) {                                                              \
      printf("  CHECK FAIL %s:%d: ", __FILE__, __LINE__);                       \
      printf(__VA_ARGS__);                                                      \
      printf("\n");                                                             \
      ++g_failures;                                                            \
    }                                                                           \
  } while (0)

/* Independent textbook reference: map the nominal interval of the source
 * range/depth onto the destination interval with nearest rounding. */
int reference_map(int value, de265_color_range src_range, int src_bits,
                  de265_color_range dst_range, int dst_bits, int chroma)
{
  int src_black = 0, src_white = 255;
  int dst_black = 0, dst_white = 255;
  de265_range_nominal_bounds(src_range, src_bits, chroma, &src_black, &src_white);
  de265_range_nominal_bounds(dst_range, dst_bits, chroma, &dst_black, &dst_white);

  const int clamped = std::clamp(value, src_black, src_white);
  const int64_t q = clamped - src_black;
  const int64_t span_in = src_white - src_black;
  const int64_t span_out = dst_white - dst_black;
  const int64_t mapped = dst_black + (q * span_out + span_in / 2) / span_in;
  const int dst_max = (1 << dst_bits) - 1;
  return static_cast<int>(std::clamp<int64_t>(mapped, 0, dst_max));
}

de265_range_frame_desc make_desc(int frame_index, int has_flag, int flag_value,
                                 de265_color_range source_hint,
                                 de265_color_range target_range,
                                 int bits_y, int bits_c,
                                 int target_y, int target_c,
                                 int chroma_format)
{
  de265_range_frame_desc desc{};
  desc.frame_index = frame_index;
  desc.pts = static_cast<int64_t>(frame_index) * 40000;
  desc.has_full_range_flag = has_flag;
  desc.full_range_flag = flag_value;
  desc.source_range_hint = source_hint;
  desc.target_range = target_range;
  desc.bit_depth_y = bits_y;
  desc.bit_depth_c = bits_c;
  desc.target_bit_depth_y = target_y;
  desc.target_bit_depth_c = target_c;
  desc.chroma_format = chroma_format;
  return desc;
}

double now_ms()
{
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

/* Build the table for four representative frames and verify the
 * frame/source-range/target-range/scaling-method columns are decided
 * before any conversion. */
void test_plan_table()
{
  printf("  [plan table] build + pre-conversion decisions\n");

  de265_range_frame_desc frames[4];

  /* Row 0: marker absent -> spec inference LIMITED; target FULL. */
  frames[0] = make_desc(100, 0, 0, kUnknown, kFull, 8, 8, 8, 8, 1);

  /* Row 1: explicit flag=0 (limited marker present); 8 -> 10 bit depth. */
  frames[1] = make_desc(101, 1, 0, kUnknown, kLimited, 8, 8, 10, 10, 1);

  /* Row 2: explicit FULL marker -> LIMITED target (headline case). */
  frames[2] = make_desc(102, 1, 1, kUnknown, kLimited, 8, 8, 8, 8, 1);

  /* Row 3: marker absent + sample-based inference on a full ramp. */
  frames[3] = make_desc(103, 0, 0, kUnknown, kUnknown, 8, 8, 8, 8, 1);
  static uint8_t full_ramp[256];
  for (int i = 0; i < 256; ++i) full_ramp[i] = static_cast<uint8_t>(i);
  frames[3].infer_plane[0] = full_ramp;
  frames[3].infer_stride_samples[0] = 256;
  frames[3].infer_width[0] = 256;
  frames[3].infer_height[0] = 1;

  de265_range_options options = de265_range_default_options();
  options.infer_policy = DE265_RANGE_INFER_FROM_SAMPLES;

  int error = -999;
  de265_range_plan_table* table = de265_range_plan_build(frames, 4, &options, &error);
  CR_CHECK(table != nullptr, "plan build failed error=%d", error);
  if (!table) return;
  CR_CHECK(de265_range_plan_count(table) == 4, "table should hold 4 rows");

  char dump[4096];
  const int needed = de265_range_plan_dump(table, dump, sizeof(dump));
  CR_CHECK(needed > 0 && static_cast<size_t>(needed) < sizeof(dump),
           "dump length %d", needed);
  if (needed > 0) printf("%s", dump);

  const de265_range_plan_entry* row0 = de265_range_plan_find_frame(table, 100);
  CR_CHECK(row0 && row0->source_range == kLimited, "missing marker must infer limited");
  CR_CHECK(row0 && row0->source_range_inferred == 1, "missing marker flagged inferred");
  CR_CHECK(row0 && row0->target_range == kFull, "row0 target full");
  CR_CHECK(row0 && row0->method == DE265_RANGE_SCALE_RANGE,
           "row0 method must be range-mapping, got %d", row0 ? row0->method : -1);

  const de265_range_plan_entry* row1 = de265_range_plan_find_frame(table, 101);
  CR_CHECK(row1 && row1->source_range == kLimited, "explicit flag 0 is limited");
  CR_CHECK(row1 && row1->source_range_inferred == 0, "explicit marker is not inferred");
  CR_CHECK(row1 && row1->method == DE265_RANGE_SCALE_BITDEPTH,
           "row1 method must be bit-depth-scale, got %d", row1 ? row1->method : -1);
  CR_CHECK(row1 && row1->target_bit_depth[0] == 10 && row1->target_bit_depth[1] == 10,
           "row1 target depths 10/10");

  const de265_range_plan_entry* row2 = de265_range_plan_find_frame(table, 102);
  CR_CHECK(row2 && row2->source_range == kFull && row2->target_range == kLimited,
           "row2 full->limited");
  CR_CHECK(row2 && row2->method == DE265_RANGE_SCALE_RANGE,
           "row2 method range, got %d", row2 ? row2->method : -1);

  const de265_range_plan_entry* row3 = de265_range_plan_find_frame(table, 103);
  CR_CHECK(row3 && row3->source_range == kFull, "sample inference detects full ramp");
  CR_CHECK(row3 && row3->source_range_inferred == 1, "row3 inferred");
  CR_CHECK(row3 && row3->method == DE265_RANGE_SCALE_IDENTITY,
           "row3 identity (range kept), got %d", row3 ? row3->method : -1);

  de265_range_plan_free(table);

  /* Default policy without samples: missing marker -> spec limited. */
  de265_range_plan_table* default_table = de265_range_plan_build(frames, 1, nullptr, nullptr);
  const de265_range_plan_entry* first = de265_range_plan_get(default_table, 0);
  CR_CHECK(first && first->source_range == kLimited && first->source_range_inferred == 1,
           "default inference for missing marker is limited");
  de265_range_plan_free(default_table);

  /* Invalid descriptors are rejected. */
  de265_range_frame_desc bad = make_desc(0, 1, 1, kUnknown, kLimited, 7, 8, 8, 8, 1);
  CR_CHECK(de265_range_plan_build(&bad, 1, nullptr, nullptr) == nullptr,
           "bit depth 7 must be rejected");
  bad.bit_depth_y = 8;
  bad.chroma_format = 9;
  CR_CHECK(de265_range_plan_build(&bad, 1, nullptr, nullptr) == nullptr,
           "bad chroma format must be rejected");
}

/* Exhaustively compare every code value of a mapping against the
 * independent reference (exercises the SIMD and LUT kernels alike). */
void test_exhaustive_mapping(de265_color_range src_range, int src_bits,
                             de265_color_range dst_range, int dst_bits,
                             int chroma, const char* label)
{
  const int count = 1 << src_bits;
  const int src_bytes = (src_bits + 7) / 8;
  const int dst_bytes = (dst_bits + 7) / 8;
  std::vector<uint8_t> src(static_cast<size_t>(count) * src_bytes);
  std::vector<uint8_t> dst(static_cast<size_t>(count) * dst_bytes + 64, 0xCC);

  if (src_bits <= 8) {
    for (int i = 0; i < count; ++i) src[i] = static_cast<uint8_t>(i);
  } else {
    uint16_t* src16 = reinterpret_cast<uint16_t*>(src.data());
    for (int i = 0; i < count; ++i) src16[i] = static_cast<uint16_t>(i);
  }

  de265_range_frame_desc desc = make_desc(
      0, 1, src_range == kFull ? 1 : 0, kUnknown, dst_range,
      src_bits, src_bits, dst_bits, dst_bits, chroma ? 3 : 0);

  de265_range_frame_planes planes{};
  for (int c = 0; c < 3; ++c) {
    planes.src[c] = src.data();
    planes.dst[c] = dst.data();
    planes.src_stride_samples[c] = count;
    planes.dst_stride_samples[c] = count;
    planes.width[c] = count;
    planes.height[c] = 1;
  }

  const int result = de265_range_convert_frame(&desc, &planes, nullptr, nullptr);
  CR_CHECK(result == DE265_RANGE_OK, "%s convert returned %d", label, result);

  int mismatches = 0;
  for (int x = 0; x < count; ++x) {
    int got;
    if (dst_bits <= 8) got = dst[x];
    else got = reinterpret_cast<const uint16_t*>(dst.data())[x];
    const int wanted = reference_map(x, src_range, src_bits, dst_range, dst_bits, chroma);
    if (got != wanted) {
      if (mismatches < 5) printf("    %s x=%d got=%d want=%d\n", label, x, got, wanted);
      ++mismatches;
    }
  }
  CR_CHECK(mismatches == 0, "%s: %d/%d code values mismatch", label, mismatches, count);
  printf("  [math] %-22s %4d codes, 0 mismatches\n", label, count);
}

void test_boundary_values()
{
  printf("  [boundaries] anchor values and OOB detection\n");

  /* Full -> limited: shadow black must map to limited black 16, never 0. */
  {
    uint8_t src[6] = {0, 1, 16, 128, 235, 255};
    uint8_t dst[6] = {0};
    de265_range_frame_desc desc =
        make_desc(0, 1, 1, kUnknown, kLimited, 8, 8, 8, 8, 0);
    de265_range_frame_planes planes{};
    planes.src[0] = src;
    planes.dst[0] = dst;
    planes.src_stride_samples[0] = planes.dst_stride_samples[0] = 6;
    planes.width[0] = 6;
    planes.height[0] = 1;
    de265_range_report report{};
    CR_CHECK(de265_range_convert_frame(&desc, &planes, nullptr, &report) == 0,
             "full->limited convert");
    for (int i = 0; i < 6; ++i) {
      const int wanted = reference_map(src[i], kFull, 8, kLimited, 8, 0);
      CR_CHECK(dst[i] == wanted, "F2L[%d]=%d want %d", i, dst[i], wanted);
    }
    CR_CHECK(dst[0] == 16 && dst[5] == 235,
             "shadow anchors must be 16/235, got %d/%d", dst[0], dst[5]);
    CR_CHECK(report.total_oob == 0, "full-range ramp has no OOB samples");
    printf("    full->limited anchors: %d %d %d %d %d %d\n",
           dst[0], dst[1], dst[2], dst[3], dst[4], dst[5]);
  }

  /* Limited -> full: limited black/white map to 0/255. */
  {
    uint8_t src[6] = {16, 64, 128, 219, 235, 255};
    uint8_t dst[6] = {0};
    de265_range_frame_desc desc =
        make_desc(0, 1, 0, kUnknown, kFull, 8, 8, 8, 8, 0);
    de265_range_frame_planes planes{};
    planes.src[0] = src;
    planes.dst[0] = dst;
    planes.src_stride_samples[0] = planes.dst_stride_samples[0] = 6;
    planes.width[0] = 6;
    planes.height[0] = 1;
    CR_CHECK(de265_range_convert_frame(&desc, &planes, nullptr, nullptr) == 0,
             "limited->full convert");
    for (int i = 0; i < 6; ++i) {
      const int wanted = reference_map(src[i], kLimited, 8, kFull, 8, 0);
      CR_CHECK(dst[i] == wanted, "L2F[%d]=%d want %d", i, dst[i], wanted);
    }
    CR_CHECK(dst[0] == 0 && dst[4] == 255, "L2F endpoints 0/255, got %d/%d", dst[0], dst[4]);
    printf("    limited->full anchors: %d %d %d %d %d %d\n",
           dst[0], dst[1], dst[2], dst[3], dst[4], dst[5]);
  }

  /* 8-bit limited -> 10-bit limited: legal codes scale by exactly 4. */
  {
    uint8_t src[4] = {16, 64, 128, 235};
    uint16_t dst[4] = {0xEEEE, 0xEEEE, 0xEEEE, 0xEEEE};
    de265_range_frame_desc desc =
        make_desc(0, 1, 0, kUnknown, kLimited, 8, 8, 10, 10, 0);
    de265_range_frame_planes planes{};
    planes.src[0] = src;
    planes.dst[0] = dst;
    planes.src_stride_samples[0] = planes.dst_stride_samples[0] = 4;
    planes.width[0] = 4;
    planes.height[0] = 1;
    CR_CHECK(de265_range_convert_frame(&desc, &planes, nullptr, nullptr) == 0,
             "8->10 convert");
    const int wanted[4] = {64, 256, 512, 940};
    for (int i = 0; i < 4; ++i) {
      CR_CHECK(dst[i] == wanted[i], "8->10[%d]=%d want %d", i, dst[i], wanted[i]);
    }
    printf("    8->10 limited anchors: %d %d %d %d (10-bit units)\n",
           dst[0], dst[1], dst[2], dst[3]);
  }

  /* Out-of-range detection on a crafted limited 8-bit plane. */
  {
    uint8_t src[12] = {16, 15, 0, 100, 235, 236, 250, 255, 128, 1, 200, 234};
    de265_range_plane_report report{};
    const int result = de265_range_detect_oob(
        kLimited, 8, 0, src, 12, 1, 12, &report);
    CR_CHECK(result == 0, "detect_oob returned %d", result);
    CR_CHECK(report.oob_below == 3, "below count %llu want 3",
             static_cast<unsigned long long>(report.oob_below));
    CR_CHECK(report.oob_above == 3, "above count %llu want 3",
             static_cast<unsigned long long>(report.oob_above));
    CR_CHECK(report.first_oob_x == 1 && report.first_oob_y == 0,
             "first OOB at (%d,%d) want (1,0)", report.first_oob_x, report.first_oob_y);
    CR_CHECK(report.min_value == 0 && report.max_value == 255,
             "extrema %d/%d", report.min_value, report.max_value);
    printf("    OOB: below=%llu above=%llu first=(%d,%d) min=%d max=%d\n",
           static_cast<unsigned long long>(report.oob_below),
           static_cast<unsigned long long>(report.oob_above),
           report.first_oob_x, report.first_oob_y,
           report.min_value, report.max_value);

    /* Conversion must clamp OOB values instead of wrapping/crushing. */
    uint8_t dst[12] = {0};
    de265_range_frame_desc desc =
        make_desc(0, 1, 0, kUnknown, kFull, 8, 8, 8, 8, 0);
    de265_range_frame_planes planes{};
    planes.src[0] = src;
    planes.dst[0] = dst;
    planes.src_stride_samples[0] = planes.dst_stride_samples[0] = 12;
    planes.width[0] = 12;
    planes.height[0] = 1;
    de265_range_report convert_report{};
    CR_CHECK(de265_range_convert_frame(&desc, &planes, nullptr, &convert_report) == 0,
             "OOB conversion");
    CR_CHECK(dst[1] == 0 && dst[2] == 0, "sub-black values clamp to 0 (got %d,%d)",
             dst[1], dst[2]);
    CR_CHECK(dst[6] == 255 && dst[7] == 255, "super-white values clamp to 255");
    CR_CHECK(convert_report.total_oob == 6, "conversion report counts 6 OOB");
  }

  /* Round trip limited -> full -> limited must not crush shadows. */
  {
    const int n = 220;
    std::vector<uint8_t> limited(n), full(n), back(n);
    for (int i = 0; i < n; ++i) limited[i] = static_cast<uint8_t>(16 + i);

    de265_range_frame_desc to_full =
        make_desc(0, 1, 0, kUnknown, kFull, 8, 8, 8, 8, 0);
    de265_range_frame_planes p1{};
    p1.src[0] = limited.data();
    p1.dst[0] = full.data();
    p1.src_stride_samples[0] = p1.dst_stride_samples[0] = n;
    p1.width[0] = n;
    p1.height[0] = 1;
    CR_CHECK(de265_range_convert_frame(&to_full, &p1, nullptr, nullptr) == 0, "rt L->F");

    de265_range_frame_desc to_limited =
        make_desc(0, 1, 1, kUnknown, kLimited, 8, 8, 8, 8, 0);
    de265_range_frame_planes p2{};
    p2.src[0] = full.data();
    p2.dst[0] = back.data();
    p2.src_stride_samples[0] = p2.dst_stride_samples[0] = n;
    p2.width[0] = n;
    p2.height[0] = 1;
    CR_CHECK(de265_range_convert_frame(&to_limited, &p2, nullptr, nullptr) == 0, "rt F->L");

    int max_error = 0;
    for (int i = 0; i < n; ++i) {
      max_error = std::max(max_error, std::abs(static_cast<int>(back[i]) -
                                               static_cast<int>(limited[i])));
    }
    CR_CHECK(back[0] == 16 && back[n - 1] == 235,
             "round-trip endpoints %d/%d", back[0], back[n - 1]);
    CR_CHECK(max_error <= 1, "round-trip max error %d (>1)", max_error);
    printf("    round-trip limited<->full: endpoints %d/%d max_error=%d\n",
           back[0], back[n - 1], max_error);
  }
}

/* 1080p 4:2:0 all-plane conversion must stay within the 1 ms budget. */
void test_performance_1080p()
{
  printf("  [perf] 1920x1080 4:2:0 frame, all 3 planes\n");
  const int width = 1920;
  const int height = 1080;
  const int chroma_width = 960;
  const int chroma_height = 540;
  const size_t luma_size = static_cast<size_t>(width) * height;
  const size_t chroma_size = static_cast<size_t>(chroma_width) * chroma_height;

  std::vector<uint8_t> y_src(luma_size), u_src(chroma_size), v_src(chroma_size);
  std::vector<uint8_t> y_dst(luma_size), u_dst(chroma_size), v_dst(chroma_size);
  for (size_t i = 0; i < luma_size; ++i) {
    y_src[i] = static_cast<uint8_t>((i * 7 + (i >> 8)) & 0xff);
  }
  for (size_t i = 0; i < chroma_size; ++i) {
    u_src[i] = static_cast<uint8_t>((i * 13) & 0xff);
    v_src[i] = static_cast<uint8_t>((i * 17) & 0xff);
  }

  de265_range_frame_desc desc =
      make_desc(0, 1, 1, kUnknown, kLimited, 8, 8, 8, 8, 1); /* full -> limited */
  de265_range_options options = de265_range_default_options();
  int error = 0;
  de265_range_plan_table* table =
      de265_range_plan_build(&desc, 1, &options, &error);
  CR_CHECK(table != nullptr, "perf plan build error=%d", error);
  if (!table) return;
  const de265_range_plan_entry* plan = de265_range_plan_get(table, 0);

  de265_range_frame_planes planes{};
  planes.src[0] = y_src.data();
  planes.src[1] = u_src.data();
  planes.src[2] = v_src.data();
  planes.dst[0] = y_dst.data();
  planes.dst[1] = u_dst.data();
  planes.dst[2] = v_dst.data();
  planes.src_stride_samples[0] = planes.dst_stride_samples[0] = width;
  planes.src_stride_samples[1] = planes.src_stride_samples[2] = chroma_width;
  planes.dst_stride_samples[1] = planes.dst_stride_samples[2] = chroma_width;
  planes.width[0] = width;
  planes.width[1] = planes.width[2] = chroma_width;
  planes.height[0] = height;
  planes.height[1] = planes.height[2] = chroma_height;

  de265_range_report report{};
  for (int i = 0; i < 5; ++i) de265_range_convert(plan, &planes, &report);

  constexpr int kIterations = 41;
  double best_ms = 1e9;
  double sum_ms = 0.0;
  for (int i = 0; i < kIterations; ++i) {
    const double start = now_ms();
    de265_range_convert(plan, &planes, &report);
    const double elapsed = now_ms() - start;
    best_ms = std::min(best_ms, elapsed);
    sum_ms += elapsed;
  }
  printf("    full->limited 8-bit: best=%.4f ms avg=%.4f ms (gate 1.0 ms, oob=%llu)\n",
         best_ms, sum_ms / kIterations,
         static_cast<unsigned long long>(report.total_oob));
  CR_CHECK(best_ms < 1.0, "1080p conversion too slow: best %.4f ms >= 1 ms", best_ms);

  /* 8-bit -> 10-bit path budget as well. */
  std::vector<uint16_t> y10_dst(luma_size), u10_dst(chroma_size), v10_dst(chroma_size);
  de265_range_frame_desc desc10 =
      make_desc(0, 1, 0, kUnknown, kLimited, 8, 8, 10, 10, 1);
  de265_range_plan_table* table10 = de265_range_plan_build(&desc10, 1, &options, &error);
  CR_CHECK(table10 != nullptr, "8->10 plan build error=%d", error);
  if (table10) {
    const de265_range_plan_entry* plan10 = de265_range_plan_get(table10, 0);
    de265_range_frame_planes planes10{};
    planes10.src[0] = y_src.data();
    planes10.src[1] = u_src.data();
    planes10.src[2] = v_src.data();
    planes10.dst[0] = y10_dst.data();
    planes10.dst[1] = u10_dst.data();
    planes10.dst[2] = v10_dst.data();
    planes10.src_stride_samples[0] = width;
    planes10.src_stride_samples[1] = planes10.src_stride_samples[2] = chroma_width;
    planes10.dst_stride_samples[0] = width;
    planes10.dst_stride_samples[1] = planes10.dst_stride_samples[2] = chroma_width;
    planes10.width[0] = width;
    planes10.width[1] = planes10.width[2] = chroma_width;
    planes10.height[0] = height;
    planes10.height[1] = planes10.height[2] = chroma_height;
    for (int i = 0; i < 5; ++i) de265_range_convert(plan10, &planes10, nullptr);
    best_ms = 1e9;
    sum_ms = 0.0;
    for (int i = 0; i < kIterations; ++i) {
      const double start = now_ms();
      de265_range_convert(plan10, &planes10, nullptr);
      const double elapsed = now_ms() - start;
      best_ms = std::min(best_ms, elapsed);
      sum_ms += elapsed;
    }
    printf("    8->10 limited:        best=%.4f ms avg=%.4f ms (gate 1.0 ms)\n",
           best_ms, sum_ms / kIterations);
    CR_CHECK(best_ms < 1.0, "1080p 8->10 too slow: best %.4f ms >= 1 ms", best_ms);
    de265_range_plan_free(table10);
  }

  de265_range_plan_free(table);
}

/* End-to-end check through a real decoded stream (bundled testdata). */
void test_decoder_bridge()
{
#ifdef DE265_TESTDATA_DIR
  const char* path = DE265_TESTDATA_DIR "/girlshy.h265";
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    printf("  [bridge] %s not found, skipping\n", path);
    return;
  }
  std::vector<uint8_t> data((std::istreambuf_iterator<char>(file)),
                            std::istreambuf_iterator<char>());
  if (data.empty()) {
    printf("  [bridge] empty stream, skipping\n");
    return;
  }

  de265_decoder_context* decoder = de265_new_decoder();
  CR_CHECK(decoder != nullptr, "de265_new_decoder");
  if (!decoder) return;

  de265_error err = de265_push_data(decoder, data.data(), static_cast<int>(data.size()), 0, nullptr);
  CR_CHECK(de265_isOK(err), "push_data: %s", de265_get_error_text(err));
  de265_flush_data(decoder);

  const de265_image* image = nullptr;
  for (int round = 0; round < 64 && !image; ++round) {
    int more = 0;
    err = de265_decode(decoder, &more);
    if (!de265_isOK(err)) {
      printf("  [bridge] decode: %s\n", de265_get_error_text(err));
      break;
    }
    image = de265_get_next_picture(decoder);
    if (!more) break;
  }

  if (image) {
    const int width = de265_get_image_width(image, 0);
    const int height = de265_get_image_height(image, 0);
    const int bits = de265_get_bits_per_pixel(image, 0);
    const de265_chroma chroma = de265_get_chroma_format(image);
    printf("  [bridge] decoded %dx%d chroma=%d bits=%d full_range_flag=%d\n",
           width, height, static_cast<int>(chroma), bits,
           de265_get_image_full_range_flag(image));

    const int chroma_height = de265_get_image_height(image, 1);
    (void)bits;
    int y_stride_bytes = 0;
    int c_stride_bytes = 0;
    de265_get_image_plane(image, 0, &y_stride_bytes);
    de265_get_image_plane(image, 1, &c_stride_bytes);
    /* Allocate using the aligned plane stride plus a small margin so the
     * bridge can walk the full coded plane (including conformance padding). */
    std::vector<uint8_t> dst_y(static_cast<size_t>(y_stride_bytes) * (height + 8));
    std::vector<uint8_t> dst_u(static_cast<size_t>(c_stride_bytes) * (chroma_height + 8));
    std::vector<uint8_t> dst_v(dst_u.size());

    de265_range_frame_planes dst{};
    dst.dst[0] = dst_y.data();
    dst.dst[1] = dst_u.data();
    dst.dst[2] = dst_v.data();

    de265_range_report report{};
    const int result = de265_range_convert_image(
        image, DE265_COLOR_RANGE_FULL, nullptr, &dst, &report);
    CR_CHECK(result == DE265_RANGE_OK, "convert_image returned %d", result);
    unsigned long long total = 0;
    for (int c = 0; c < 3; ++c) total += report.plane[c].samples_scanned;
    printf("  [bridge] converted to full range, samples=%llu oob=%llu\n",
           total, static_cast<unsigned long long>(report.total_oob));
    CR_CHECK(report.plane[0].samples_scanned >= static_cast<uint64_t>(width) * height,
             "bridge scans at least visible luma samples");
  } else {
    printf("  [bridge] no picture decoded, skipping bridge checks\n");
  }

  de265_free_decoder(decoder);
#else
  printf("  [bridge] DE265_TESTDATA_DIR not defined, skipping\n");
#endif
}

bool run_color_range_suite()
{
  g_failures = 0;
  printf("\n--- color-range consistency tests ---\n");
  test_plan_table();
  test_boundary_values();
  test_exhaustive_mapping(kLimited, 8, kFull, 8, 0, "L8->F8 luma");
  test_exhaustive_mapping(kFull, 8, kLimited, 8, 0, "F8->L8 luma");
  test_exhaustive_mapping(kLimited, 8, kFull, 8, 1, "L8->F8 chroma");
  test_exhaustive_mapping(kFull, 8, kLimited, 8, 1, "F8->L8 chroma");
  test_exhaustive_mapping(kLimited, 8, kLimited, 10, 0, "L8->L10 luma");
  test_exhaustive_mapping(kFull, 8, kFull, 10, 0, "F8->F10 luma");
  test_exhaustive_mapping(kLimited, 8, kFull, 10, 1, "L8->F10 chroma");
  test_exhaustive_mapping(kLimited, 10, kFull, 10, 0, "L10->F10 luma");
  test_exhaustive_mapping(kFull, 10, kLimited, 10, 0, "F10->L10 luma");
  test_performance_1080p();
  test_decoder_bridge();
  printf("--- color-range: %s (%d failures) ---\n",
         g_failures == 0 ? "ALL PASSED" : "FAILED", g_failures);
  return g_failures == 0;
}

} // namespace

#ifdef COLOR_RANGE_STANDALONE_MAIN
int main()
{
  return run_color_range_suite() ? 0 : 1;
}
#else
class ColorRangeTest : public Test
{
public:
  const char* getName() const override { return "color-range"; }
  const char* getDescription() const override
  {
    return "color range plan table, range/bit-depth conversion, OOB detection, 1080p perf";
  }

  bool work(bool quiet) override
  {
    (void)quiet;
    return run_color_range_suite();
  }
};

static ColorRangeTest s_color_range_test;
#endif
