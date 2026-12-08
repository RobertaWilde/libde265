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

/* Bridge between the decoder's de265_image (SPS bit depths + VUI range
 * marker) and the generic color-range plan/conversion API in color-range.cc. */

#include "color-range.h"

#include <cstdint>

#include "image.h"

extern "C" DE265_RANGE_API int de265_range_convert_image(const de265_image* image,
                                                         de265_color_range target_range,
                                                         const de265_range_options* options,
                                                         const de265_range_frame_planes* dst_planes,
                                                         de265_range_report* report)
{
  if (!image || !dst_planes) return DE265_RANGE_EINVAL;
  if (target_range != DE265_COLOR_RANGE_LIMITED &&
      target_range != DE265_COLOR_RANGE_FULL &&
      target_range != DE265_COLOR_RANGE_UNKNOWN) {
    return DE265_RANGE_EINVAL;
  }

  de265_range_frame_desc desc{};
  desc.frame_index = static_cast<int>(image->get_ID());
  desc.pts = image->pts;
  const video_usability_information& vui = image->get_sps().vui;
  /* video_signal_type_present_flag is exactly the "range marker present"
   * signal; when it is false the range is unknown and the planner applies
   * the inference policy (spec default: limited). */
  desc.has_full_range_flag = vui.video_signal_type_present_flag ? 1 : 0;
  desc.full_range_flag = vui.video_full_range_flag ? 1 : 0;
  desc.target_range = target_range;
  desc.bit_depth_y = image->get_bit_depth(0);
  desc.bit_depth_c = image->get_bit_depth(1);
  desc.chroma_format = static_cast<int>(image->get_chroma_format());

  de265_range_frame_planes planes{};
  for (int c = 0; c < 3; ++c) {
    planes.src[c] = image->get_image_plane(c);
    planes.src_stride_samples[c] = image->get_image_stride(c);
    planes.width[c] = image->get_width(c);
    planes.height[c] = image->get_height(c);
    planes.dst[c] = dst_planes->dst[c];
    /* The bridge only performs range mapping at the image's native bit
     * depths, so destination planes share the source geometry (row pitch
     * and dimensions); only the destination pointers are caller-provided. */
    planes.dst_stride_samples[c] = planes.src_stride_samples[c];
  }

  return de265_range_convert_frame(&desc, &planes, options, report);
}
