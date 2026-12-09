#ifndef LIBDE265_CHROMA_ALIGN_H
#define LIBDE265_CHROMA_ALIGN_H

#include <libde265/de265.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum de265_chroma_align_mode {
  DE265_CHROMA_ALIGN_NEAREST = 0,
  DE265_CHROMA_ALIGN_BILINEAR = 1,
  DE265_CHROMA_ALIGN_EDGE_GUIDED = 2
};

enum de265_chroma_align_location {
  DE265_CHROMA_ALIGN_LOCATION_AUTO = -1,
  DE265_CHROMA_ALIGN_LOCATION_LEFT = 0,
  DE265_CHROMA_ALIGN_LOCATION_CENTER = 1,
  DE265_CHROMA_ALIGN_LOCATION_TOPLEFT = 2
};

enum de265_chroma_align_matrix {
  DE265_CHROMA_ALIGN_MATRIX_AUTO = -1,
  DE265_CHROMA_ALIGN_MATRIX_BT601 = 0,
  DE265_CHROMA_ALIGN_MATRIX_BT709 = 1,
  DE265_CHROMA_ALIGN_MATRIX_BT2020 = 2
};

enum de265_chroma_align_range {
  DE265_CHROMA_ALIGN_RANGE_AUTO = -1,
  DE265_CHROMA_ALIGN_RANGE_LIMITED = 0,
  DE265_CHROMA_ALIGN_RANGE_FULL = 1
};

typedef struct de265_chroma_align_plane {
  const void* data;
  int stride_bytes;
  int width;
  int height;
  int bit_depth;
} de265_chroma_align_plane;

#define DE265_CHROMA_ALIGN_OK 0
#define DE265_CHROMA_ALIGN_BAD_ARG (-1)
#define DE265_CHROMA_ALIGN_UNSUPPORTED (-2)

LIBDE265_API int de265_chroma_align_to_rgb24(
    int width,
    int height,
    de265_chroma chroma_format,
    const de265_chroma_align_plane* luma,
    const de265_chroma_align_plane* cb,
    const de265_chroma_align_plane* cr,
    uint8_t* rgb,
    int rgb_stride_bytes,
    int mode,
    int location,
    int matrix,
    int full_range);

LIBDE265_API int de265_chroma_align_image_to_rgb24(
    const de265_image* image,
    uint8_t* rgb,
    int rgb_stride_bytes,
    int mode,
    int location,
    int matrix,
    int full_range);

#ifdef __cplusplus
}
#endif

#endif
