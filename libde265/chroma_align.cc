#include "libde265/chroma_align.h"

#include <algorithm>
#include <cstdint>

namespace {

constexpr int kFixedOne = 1 << 16;
constexpr int kEdgeAffinityThreshold = 32;
constexpr int kEdgeAffinityScale = 32;

int clamp_int(int value, int low, int high)
{
  return std::max(low, std::min(high, value));
}

int scale_to_eight_bits(int value, int bit_depth)
{
  if (bit_depth <= 8) {
    return clamp_int(value, 0, 255);
  }

  const int shift = bit_depth - 8;
  const int rounded = (value + (1 << (shift - 1))) >> shift;
  return clamp_int(rounded, 0, 255);
}

struct PlaneView {
  const uint8_t* data = nullptr;
  int stride_bytes = 0;
  int width = 0;
  int height = 0;
  int bit_depth = 8;

  int at(int x, int y) const
  {
    x = clamp_int(x, 0, width - 1);
    y = clamp_int(y, 0, height - 1);

    const uint8_t* row = data + static_cast<size_t>(y) * stride_bytes;
    if (bit_depth > 8) {
      const uint16_t* row16 = reinterpret_cast<const uint16_t*>(row);
      return scale_to_eight_bits(row16[x], bit_depth);
    }

    return row[x];
  }
};

void chroma_subsampling(de265_chroma format, int& sub_x, int& sub_y)
{
  switch (format) {
  case de265_chroma_420:
    sub_x = 2;
    sub_y = 2;
    break;
  case de265_chroma_422:
    sub_x = 2;
    sub_y = 1;
    break;
  case de265_chroma_444:
  case de265_chroma_mono:
  default:
    sub_x = 1;
    sub_y = 1;
    break;
  }
}

int chroma_coordinate_q16(int luma_position, int subsampling, int location)
{
  if (location == DE265_CHROMA_ALIGN_LOCATION_CENTER && subsampling > 1) {
    const int numerator = 2 * luma_position - (subsampling - 1);
    return static_cast<int>(
        static_cast<int64_t>(numerator) * (kFixedOne / 2) / subsampling);
  }

  return static_cast<int>(
      static_cast<int64_t>(luma_position) * kFixedOne / subsampling);
}

int fixed_multiply_round(int coefficient, int delta)
{
  const int64_t product = static_cast<int64_t>(coefficient) * delta;
  if (product >= 0) {
    return static_cast<int>((product + kFixedOne / 2) >> 16);
  }
  return static_cast<int>(-((-product + kFixedOne / 2) >> 16));
}

int full_range_luma(int value, bool full_range)
{
  if (full_range) {
    return value;
  }
  return clamp_int((value - 16) * 255 / 219, 0, 255);
}

int full_range_chroma(int value, bool full_range)
{
  if (full_range) {
    return value;
  }
  const int mapped = ((value - 128) * 255 + 112) / 224 + 128;
  return clamp_int(mapped, 0, 255);
}

void convert_yuv_to_rgb(int y, int cb, int cr, int matrix,
                        bool full_range, uint8_t rgb[3])
{
  y = full_range_luma(y, full_range);
  const int cb_delta = full_range_chroma(cb, full_range) - 128;
  const int cr_delta = full_range_chroma(cr, full_range) - 128;

  int red;
  int green;
  int blue;

  switch (matrix) {
  case DE265_CHROMA_ALIGN_MATRIX_BT709:
    red = y + fixed_multiply_round(103206, cr_delta);
    green = y - fixed_multiply_round(12276, cb_delta)
              - fixed_multiply_round(30679, cr_delta);
    blue = y + fixed_multiply_round(121609, cb_delta);
    break;
  case DE265_CHROMA_ALIGN_MATRIX_BT2020:
    red = y + fixed_multiply_round(96639, cr_delta);
    green = y - fixed_multiply_round(10784, cb_delta)
              - fixed_multiply_round(37444, cr_delta);
    blue = y + fixed_multiply_round(123299, cb_delta);
    break;
  case DE265_CHROMA_ALIGN_MATRIX_BT601:
  default:
    red = y + fixed_multiply_round(91881, cr_delta);
    green = y - fixed_multiply_round(22553, cb_delta)
              - fixed_multiply_round(46802, cr_delta);
    blue = y + fixed_multiply_round(116130, cb_delta);
    break;
  }

  rgb[0] = static_cast<uint8_t>(clamp_int(red, 0, 255));
  rgb[1] = static_cast<uint8_t>(clamp_int(green, 0, 255));
  rgb[2] = static_cast<uint8_t>(clamp_int(blue, 0, 255));
}

int sample_bilinear(const PlaneView& plane, int qx, int qy)
{
  qx = clamp_int(qx, 0, (plane.width - 1) * kFixedOne);
  qy = clamp_int(qy, 0, (plane.height - 1) * kFixedOne);

  const int x0 = qx >> 16;
  const int y0 = qy >> 16;
  const int fx = qx & (kFixedOne - 1);
  const int fy = qy & (kFixedOne - 1);
  const int x1 = std::min(x0 + 1, plane.width - 1);
  const int y1 = std::min(y0 + 1, plane.height - 1);
  const int wx0 = kFixedOne - fx;
  const int wy0 = kFixedOne - fy;

  const int64_t accumulated =
      static_cast<int64_t>(plane.at(x0, y0)) * wx0 * wy0 +
      static_cast<int64_t>(plane.at(x1, y0)) * fx * wy0 +
      static_cast<int64_t>(plane.at(x0, y1)) * wx0 * fy +
      static_cast<int64_t>(plane.at(x1, y1)) * fx * fy;

  return static_cast<int>((accumulated + (1LL << 31)) >> 32);
}

void sample_edge_guided(const PlaneView& luma,
                        const PlaneView& cb_plane,
                        const PlaneView& cr_plane,
                        int x, int y, int width, int height,
                        int sub_x, int sub_y, int location,
                        int& cb_value, int& cr_value)
{
  const int qx = chroma_coordinate_q16(x, sub_x, location);
  const int qy = chroma_coordinate_q16(y, sub_y, location);

  const int clamped_qx = clamp_int(qx, 0, (cb_plane.width - 1) * kFixedOne);
  const int clamped_qy = clamp_int(qy, 0, (cb_plane.height - 1) * kFixedOne);

  const int cx0 = clamped_qx >> 16;
  const int cy0 = clamped_qy >> 16;
  const int fx = clamped_qx & (kFixedOne - 1);
  const int fy = clamped_qy & (kFixedOne - 1);
  const int cx1 = std::min(cx0 + 1, cb_plane.width - 1);
  const int cy1 = std::min(cy0 + 1, cb_plane.height - 1);

  const int wx[2] = { kFixedOne - fx, fx };
  const int wy[2] = { kFixedOne - fy, fy };
  const int cx[2] = { cx0, cx1 };
  const int cy[2] = { cy0, cy1 };

  const int current_luma = luma.at(x, y);
  int64_t cb_sum = 0;
  int64_t cr_sum = 0;
  int64_t weight_sum = 0;

  for (int yi = 0; yi < 2; ++yi) {
    for (int xi = 0; xi < 2; ++xi) {
      int anchor_x = cx[xi] * sub_x;
      int anchor_y = cy[yi] * sub_y;
      if (location == DE265_CHROMA_ALIGN_LOCATION_CENTER) {
        anchor_x += sub_x / 2;
        anchor_y += sub_y / 2;
      }
      anchor_x = clamp_int(anchor_x, 0, width - 1);
      anchor_y = clamp_int(anchor_y, 0, height - 1);

      const int luma_distance =
          std::abs(current_luma - luma.at(anchor_x, anchor_y));
      const int affinity =
          luma_distance >= kEdgeAffinityThreshold
              ? 0
              : kEdgeAffinityScale - luma_distance;
      const int64_t bilinear_weight =
          static_cast<int64_t>(wx[xi]) * wy[yi];
      const int64_t weight = bilinear_weight * affinity;

      if (weight > 0) {
        cb_sum += static_cast<int64_t>(cb_plane.at(cx[xi], cy[yi])) * weight;
        cr_sum += static_cast<int64_t>(cr_plane.at(cx[xi], cy[yi])) * weight;
        weight_sum += weight;
      }
    }
  }

  if (weight_sum == 0) {
    cb_value = sample_bilinear(cb_plane, qx, qy);
    cr_value = sample_bilinear(cr_plane, qx, qy);
    return;
  }

  cb_value = static_cast<int>((cb_sum + weight_sum / 2) / weight_sum);
  cr_value = static_cast<int>((cr_sum + weight_sum / 2) / weight_sum);
  cb_value = clamp_int(cb_value, 0, 255);
  cr_value = clamp_int(cr_value, 0, 255);
}

int validate_plane(const de265_chroma_align_plane* plane)
{
  if (plane == nullptr || plane->data == nullptr ||
      plane->stride_bytes <= 0 || plane->width <= 0 ||
      plane->height <= 0 || plane->bit_depth < 8 || plane->bit_depth > 16) {
    return DE265_CHROMA_ALIGN_BAD_ARG;
  }
  return DE265_CHROMA_ALIGN_OK;
}

}  // namespace

extern "C" int de265_chroma_align_to_rgb24(
    int width,
    int height,
    de265_chroma chroma_format,
    const de265_chroma_align_plane* luma_plane,
    const de265_chroma_align_plane* cb_plane,
    const de265_chroma_align_plane* cr_plane,
    uint8_t* rgb,
    int rgb_stride_bytes,
    int mode,
    int location,
    int matrix,
    int full_range)
{
  if (width <= 0 || height <= 0 || rgb == nullptr ||
      rgb_stride_bytes < width * 3 || luma_plane == nullptr) {
    return DE265_CHROMA_ALIGN_BAD_ARG;
  }
  if (mode < DE265_CHROMA_ALIGN_NEAREST ||
      mode > DE265_CHROMA_ALIGN_EDGE_GUIDED ||
      location < DE265_CHROMA_ALIGN_LOCATION_AUTO ||
      location > DE265_CHROMA_ALIGN_LOCATION_TOPLEFT ||
      matrix < DE265_CHROMA_ALIGN_MATRIX_AUTO ||
      matrix > DE265_CHROMA_ALIGN_MATRIX_BT2020 ||
      (full_range != DE265_CHROMA_ALIGN_RANGE_LIMITED &&
       full_range != DE265_CHROMA_ALIGN_RANGE_FULL)) {
    return DE265_CHROMA_ALIGN_BAD_ARG;
  }

  const int luma_check = validate_plane(luma_plane);
  if (luma_check != DE265_CHROMA_ALIGN_OK) {
    return luma_check;
  }

  if (chroma_format == de265_chroma_mono) {
    const PlaneView luma_view{
        static_cast<const uint8_t*>(luma_plane->data),
        luma_plane->stride_bytes,
        luma_plane->width,
        luma_plane->height,
        luma_plane->bit_depth};

    for (int y = 0; y < height; ++y) {
      uint8_t* output_row = rgb + static_cast<size_t>(y) * rgb_stride_bytes;
      for (int x = 0; x < width; ++x) {
        const uint8_t gray = static_cast<uint8_t>(luma_view.at(x, y));
        output_row[x * 3] = gray;
        output_row[x * 3 + 1] = gray;
        output_row[x * 3 + 2] = gray;
      }
    }
    return DE265_CHROMA_ALIGN_OK;
  }

  const int cb_check = validate_plane(cb_plane);
  const int cr_check = validate_plane(cr_plane);
  if (cb_check != DE265_CHROMA_ALIGN_OK) {
    return cb_check;
  }
  if (cr_check != DE265_CHROMA_ALIGN_OK) {
    return cr_check;
  }

  int sub_x;
  int sub_y;
  chroma_subsampling(chroma_format, sub_x, sub_y);

  const int resolved_location =
      location == DE265_CHROMA_ALIGN_LOCATION_AUTO
          ? DE265_CHROMA_ALIGN_LOCATION_LEFT
          : location;
  const int resolved_matrix =
      matrix == DE265_CHROMA_ALIGN_MATRIX_AUTO
          ? DE265_CHROMA_ALIGN_MATRIX_BT601
          : matrix;
  const bool use_full_range =
      full_range == DE265_CHROMA_ALIGN_RANGE_FULL;

  const PlaneView luma_view{
      static_cast<const uint8_t*>(luma_plane->data),
      luma_plane->stride_bytes,
      luma_plane->width,
      luma_plane->height,
      luma_plane->bit_depth};
  const PlaneView cb_view{
      static_cast<const uint8_t*>(cb_plane->data),
      cb_plane->stride_bytes,
      cb_plane->width,
      cb_plane->height,
      cb_plane->bit_depth};
  const PlaneView cr_view{
      static_cast<const uint8_t*>(cr_plane->data),
      cr_plane->stride_bytes,
      cr_plane->width,
      cr_plane->height,
      cr_plane->bit_depth};

  for (int y = 0; y < height; ++y) {
    uint8_t* output_row = rgb + static_cast<size_t>(y) * rgb_stride_bytes;

    for (int x = 0; x < width; ++x) {
      const int luma = luma_view.at(x, y);
      int cb_value;
      int cr_value;

      if (mode == DE265_CHROMA_ALIGN_NEAREST) {
        const int cx = clamp_int(x / sub_x, 0, cb_view.width - 1);
        const int cy = clamp_int(y / sub_y, 0, cb_view.height - 1);
        cb_value = cb_view.at(cx, cy);
        cr_value = cr_view.at(cx, cy);
      } else if (mode == DE265_CHROMA_ALIGN_BILINEAR) {
        const int qx = chroma_coordinate_q16(x, sub_x, resolved_location);
        const int qy = chroma_coordinate_q16(y, sub_y, resolved_location);
        cb_value = sample_bilinear(cb_view, qx, qy);
        cr_value = sample_bilinear(cr_view, qx, qy);
      } else {
        sample_edge_guided(luma_view, cb_view, cr_view, x, y, width, height,
                           sub_x, sub_y, resolved_location,
                           cb_value, cr_value);
      }

      convert_yuv_to_rgb(luma, cb_value, cr_value, resolved_matrix,
                         use_full_range, output_row + x * 3);
    }
  }

  return DE265_CHROMA_ALIGN_OK;
}

extern "C" int de265_chroma_align_image_to_rgb24(
    const de265_image* image,
    uint8_t* rgb,
    int rgb_stride_bytes,
    int mode,
    int location,
    int matrix,
    int full_range)
{
  if (image == nullptr || rgb == nullptr || rgb_stride_bytes <= 0) {
    return DE265_CHROMA_ALIGN_BAD_ARG;
  }

  const int width = de265_get_image_width(image, 0);
  const int height = de265_get_image_height(image, 0);
  const de265_chroma chroma_format = de265_get_chroma_format(image);
  if (width <= 0 || height <= 0) {
    return DE265_CHROMA_ALIGN_BAD_ARG;
  }

  de265_chroma_align_plane planes[3] = {};
  for (int channel = 0; channel < 3; ++channel) {
    int stride_bytes = 0;
    const uint8_t* plane_data =
        de265_get_image_plane(image, channel, &stride_bytes);
    planes[channel].data = plane_data;
    planes[channel].stride_bytes = stride_bytes;
    planes[channel].width = de265_get_image_width(image, channel);
    planes[channel].height = de265_get_image_height(image, channel);
    planes[channel].bit_depth = de265_get_bits_per_pixel(image, channel);
  }

  int resolved_range = full_range;
  if (resolved_range == DE265_CHROMA_ALIGN_RANGE_AUTO) {
    resolved_range = de265_get_image_full_range_flag(image)
                         ? DE265_CHROMA_ALIGN_RANGE_FULL
                         : DE265_CHROMA_ALIGN_RANGE_LIMITED;
  }

  int resolved_matrix = matrix;
  if (resolved_matrix == DE265_CHROMA_ALIGN_MATRIX_AUTO) {
    switch (de265_get_image_matrix_coefficients(image)) {
    case 1:
      resolved_matrix = DE265_CHROMA_ALIGN_MATRIX_BT709;
      break;
    case 9:
      resolved_matrix = DE265_CHROMA_ALIGN_MATRIX_BT2020;
      break;
    default:
      resolved_matrix = DE265_CHROMA_ALIGN_MATRIX_BT601;
      break;
    }
  }

  const de265_chroma_align_plane* cb =
      chroma_format == de265_chroma_mono ? nullptr : &planes[1];
  const de265_chroma_align_plane* cr =
      chroma_format == de265_chroma_mono ? nullptr : &planes[2];

  return de265_chroma_align_to_rgb24(
      width, height, chroma_format, &planes[0], cb, cr, rgb,
      rgb_stride_bytes, mode, location, resolved_matrix, resolved_range);
}
