#include "libde265/chroma_align.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(condition)                                                      \
  do {                                                                         \
    if (!(condition)) {                                                        \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition);         \
      ++g_failures;                                                           \
    }                                                                          \
  } while (0)

double monotonic_ms()
{
  timespec timestamp{};
  clock_gettime(CLOCK_MONOTONIC, &timestamp);
  return static_cast<double>(timestamp.tv_sec) * 1000.0 +
         static_cast<double>(timestamp.tv_nsec) / 1.0e6;
}

struct BytePlane {
  std::vector<uint8_t> storage;
  int stride = 0;
  int width = 0;
  int height = 0;

  de265_chroma_align_plane view(int bit_depth = 8) const
  {
    return de265_chroma_align_plane{
        storage.data(), stride, width, height, bit_depth};
  }
};

BytePlane make_plane(int width, int height, int stride_alignment,
                     const std::function<void(int, int, uint8_t*)>& fill)
{
  BytePlane plane;
  plane.width = width;
  plane.height = height;
  plane.stride = (width + stride_alignment - 1) / stride_alignment *
                 stride_alignment;
  plane.storage.assign(static_cast<size_t>(plane.stride) * height, 0);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      uint8_t value = 0;
      fill(x, y, &value);
      plane.storage[static_cast<size_t>(y) * plane.stride + x] = value;
    }
  }
  return plane;
}

struct RedGreenScene {
  int width;
  int height;
  int split;
  BytePlane y;
  BytePlane cb;
  BytePlane cr;
};

RedGreenScene make_red_green_scene(int width, int height, int split,
                                   bool horizontal)
{
  RedGreenScene scene{width, height, split, {}, {}, {}};
  const int chroma_width = (width + 1) / 2;
  const int chroma_height = (height + 1) / 2;

  scene.y = make_plane(width, height, 16,
                       [&](int x, int y, uint8_t* value) {
                         const bool red_side =
                             horizontal ? y < split : x < split;
                         *value = red_side ? 76 : 150;
                       });
  scene.cb = make_plane(chroma_width, chroma_height, 16,
                        [&](int x, int y, uint8_t* value) {
                          const int luma_coordinate = horizontal ? 2 * y
                                                                  : 2 * x;
                          const bool red_side = luma_coordinate < split;
                          *value = red_side ? 85 : 44;
                        });
  scene.cr = make_plane(chroma_width, chroma_height, 16,
                        [&](int x, int y, uint8_t* value) {
                          const int luma_coordinate = horizontal ? 2 * y
                                                                  : 2 * x;
                          const bool red_side = luma_coordinate < split;
                          *value = red_side ? 255 : 21;
                        });
  return scene;
}

void check_red_green_scene(const RedGreenScene& scene, int mode)
{
  std::vector<uint8_t> rgb(static_cast<size_t>(scene.width) * scene.height * 3);
  const de265_chroma_align_plane y_view = scene.y.view();
  const de265_chroma_align_plane cb_view = scene.cb.view();
  const de265_chroma_align_plane cr_view = scene.cr.view();
  const int rc = de265_chroma_align_to_rgb24(
      scene.width, scene.height, de265_chroma_420,
      &y_view, &cb_view, &cr_view,
      rgb.data(), scene.width * 3, mode,
      DE265_CHROMA_ALIGN_LOCATION_LEFT,
      DE265_CHROMA_ALIGN_MATRIX_BT601,
      DE265_CHROMA_ALIGN_RANGE_FULL);
  CHECK(rc == DE265_CHROMA_ALIGN_OK);

  int mismatches = 0;
  for (int y = 0; y < scene.height; ++y) {
    for (int x = 0; x < scene.width; ++x) {
      const uint8_t* pixel =
          rgb.data() + (static_cast<size_t>(y) * scene.width + x) * 3;
      const bool red_side =
          scene.split == 0 ? false
                           : (scene.height > scene.width
                                  ? y < scene.split
                                  : x < scene.split);
      const std::array<uint8_t, 3> expected =
          red_side ? std::array<uint8_t, 3>{254, 0, 0}
                   : std::array<uint8_t, 3>{0, 255, 1};
      if (std::memcmp(pixel, expected.data(), 3) != 0) {
        ++mismatches;
        if (mismatches <= 8) {
          std::printf("    mismatch at (%d,%d): got (%u,%u,%u) expected "
                      "(%u,%u,%u)\n",
                      x, y, pixel[0], pixel[1], pixel[2], expected[0],
                      expected[1], expected[2]);
        }
      }
    }
  }
  CHECK(mismatches == 0);
}

void test_red_green_alignment()
{
  std::printf("  red/green vertical block alignment\n");
  const RedGreenScene vertical = make_red_green_scene(64, 48, 32, false);
  check_red_green_scene(vertical, DE265_CHROMA_ALIGN_NEAREST);
  check_red_green_scene(vertical, DE265_CHROMA_ALIGN_EDGE_GUIDED);

  std::printf("  red/green horizontal block alignment\n");
  const RedGreenScene horizontal = make_red_green_scene(48, 64, 32, true);
  check_red_green_scene(horizontal, DE265_CHROMA_ALIGN_NEAREST);
  check_red_green_scene(horizontal, DE265_CHROMA_ALIGN_EDGE_GUIDED);

  std::vector<uint8_t> bilinear_rgb(
      static_cast<size_t>(vertical.width) * vertical.height * 3);
  const de265_chroma_align_plane vertical_y_view = vertical.y.view();
  const de265_chroma_align_plane vertical_cb_view = vertical.cb.view();
  const de265_chroma_align_plane vertical_cr_view = vertical.cr.view();
  CHECK(de265_chroma_align_to_rgb24(
            vertical.width, vertical.height, de265_chroma_420,
            &vertical_y_view, &vertical_cb_view, &vertical_cr_view,
            bilinear_rgb.data(), vertical.width * 3,
            DE265_CHROMA_ALIGN_BILINEAR,
            DE265_CHROMA_ALIGN_LOCATION_LEFT,
            DE265_CHROMA_ALIGN_MATRIX_BT601,
            DE265_CHROMA_ALIGN_RANGE_FULL) == DE265_CHROMA_ALIGN_OK);

  int mixed_edge_pixels = 0;
  for (int y = 0; y < vertical.height; ++y) {
    for (int x = 0; x < vertical.width; ++x) {
      const uint8_t* pixel =
          bilinear_rgb.data() +
          (static_cast<size_t>(y) * vertical.width + x) * 3;
      const bool red_side = x < vertical.split;
      const int expected_green = red_side ? 0 : 255;
      if (std::abs(static_cast<int>(pixel[1]) - expected_green) > 2) {
        ++mixed_edge_pixels;
      }
    }
  }
  CHECK(mixed_edge_pixels > 0);
}

int reference_channel(int y, int cb, int cr, int channel)
{
  const int cb_delta = cb - 128;
  const int cr_delta = cr - 128;
  int value;
  if (channel == 0) {
    value = y + static_cast<int>(1.402 * cr_delta + 0.5);
  } else if (channel == 1) {
    value = y - static_cast<int>(0.344136 * cb_delta + 0.5) -
            static_cast<int>(0.714136 * cr_delta + 0.5);
  } else {
    value = y + static_cast<int>(1.772 * cb_delta + 0.5);
  }
  return std::max(0, std::min(255, value));
}

void test_extreme_saturation()
{
  std::printf("  extreme saturated chroma clamping\n");
  const int width = 16;
  const int height = 16;
  const int chroma_width = 8;
  const int chroma_height = 8;
  const BytePlane y = make_plane(width, height, 16,
                                  [](int, int, uint8_t* value) {
                                    *value = 128;
                                  });

  const int chroma_codes[4][2] = {
      {0, 0}, {0, 255}, {255, 0}, {255, 255}};

  for (const auto& codes : chroma_codes) {
    const BytePlane cb = make_plane(chroma_width, chroma_height, 16,
                                    [&](int, int, uint8_t* value) {
                                      *value = static_cast<uint8_t>(codes[0]);
                                    });
    const BytePlane cr = make_plane(chroma_width, chroma_height, 16,
                                    [&](int, int, uint8_t* value) {
                                      *value = static_cast<uint8_t>(codes[1]);
                                    });
    const de265_chroma_align_plane y_view = y.view();
    const de265_chroma_align_plane cb_view = cb.view();
    const de265_chroma_align_plane cr_view = cr.view();
    std::vector<uint8_t> rgb(static_cast<size_t>(width) * height * 3);
    CHECK(de265_chroma_align_to_rgb24(
              width, height, de265_chroma_420, &y_view, &cb_view,
              &cr_view, rgb.data(), width * 3,
              DE265_CHROMA_ALIGN_EDGE_GUIDED,
              DE265_CHROMA_ALIGN_LOCATION_CENTER,
              DE265_CHROMA_ALIGN_MATRIX_BT601,
              DE265_CHROMA_ALIGN_RANGE_FULL) == DE265_CHROMA_ALIGN_OK);

    const std::array<uint8_t, 3> expected = {
        static_cast<uint8_t>(reference_channel(128, codes[0], codes[1], 0)),
        static_cast<uint8_t>(reference_channel(128, codes[0], codes[1], 1)),
        static_cast<uint8_t>(reference_channel(128, codes[0], codes[1], 2))};
    const uint8_t* pixel = rgb.data();
    for (int channel = 0; channel < 3; ++channel) {
      CHECK(std::abs(static_cast<int>(pixel[channel]) -
                     static_cast<int>(expected[channel])) <= 1);
    }
  }
}

void test_high_bit_depth()
{
  std::printf("  10-bit red/green alignment\n");
  const int width = 32;
  const int height = 32;
  const int chroma_width = 16;
  const int chroma_height = 16;
  std::vector<uint16_t> y_storage(static_cast<size_t>(width) * height);
  std::vector<uint16_t> cb_storage(static_cast<size_t>(chroma_width) *
                                  chroma_height);
  std::vector<uint16_t> cr_storage(static_cast<size_t>(chroma_width) *
                                  chroma_height);

  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const bool red = x < width / 2;
      y_storage[static_cast<size_t>(y) * width + x] = red ? 304 : 600;
    }
  }
  for (int y = 0; y < chroma_height; ++y) {
    for (int x = 0; x < chroma_width; ++x) {
      const bool red = 2 * x < width / 2;
      cb_storage[static_cast<size_t>(y) * chroma_width + x] =
          red ? 340 : 176;
      cr_storage[static_cast<size_t>(y) * chroma_width + x] =
          red ? 1020 : 84;
    }
  }

  de265_chroma_align_plane y_view{y_storage.data(), width * 2, width,
                                  height, 10};
  de265_chroma_align_plane cb_view{cb_storage.data(), chroma_width * 2,
                                   chroma_width, chroma_height, 10};
  de265_chroma_align_plane cr_view{cr_storage.data(), chroma_width * 2,
                                   chroma_width, chroma_height, 10};
  std::vector<uint8_t> rgb(static_cast<size_t>(width) * height * 3);
  CHECK(de265_chroma_align_to_rgb24(
            width, height, de265_chroma_420, &y_view, &cb_view, &cr_view,
            rgb.data(), width * 3, DE265_CHROMA_ALIGN_EDGE_GUIDED,
            DE265_CHROMA_ALIGN_LOCATION_LEFT,
            DE265_CHROMA_ALIGN_MATRIX_BT601,
            DE265_CHROMA_ALIGN_RANGE_FULL) == DE265_CHROMA_ALIGN_OK);

  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const uint8_t* pixel =
          rgb.data() + (static_cast<size_t>(y) * width + x) * 3;
      const std::array<uint8_t, 3> expected =
          x < width / 2 ? std::array<uint8_t, 3>{254, 0, 0}
                        : std::array<uint8_t, 3>{0, 255, 1};
      CHECK(std::memcmp(pixel, expected.data(), 3) == 0);
    }
  }
}

void test_arguments()
{
  std::printf("  argument validation\n");
  const BytePlane plane = make_plane(4, 4, 16, [](int, int, uint8_t*) {});
  const de265_chroma_align_plane plane_view = plane.view();
  std::vector<uint8_t> rgb(4 * 4 * 3);
  CHECK(de265_chroma_align_to_rgb24(
            4, 4, de265_chroma_420, nullptr, &plane_view, &plane_view,
            rgb.data(), 12, DE265_CHROMA_ALIGN_EDGE_GUIDED,
            DE265_CHROMA_ALIGN_LOCATION_LEFT,
            DE265_CHROMA_ALIGN_MATRIX_BT601,
            DE265_CHROMA_ALIGN_RANGE_FULL) == DE265_CHROMA_ALIGN_BAD_ARG);
  CHECK(de265_chroma_align_to_rgb24(
            4, 4, de265_chroma_420, &plane_view, &plane_view,
            &plane_view, rgb.data(), 11,
            DE265_CHROMA_ALIGN_EDGE_GUIDED,
            DE265_CHROMA_ALIGN_LOCATION_LEFT,
            DE265_CHROMA_ALIGN_MATRIX_BT601,
            DE265_CHROMA_ALIGN_RANGE_FULL) == DE265_CHROMA_ALIGN_BAD_ARG);
  CHECK(de265_chroma_align_to_rgb24(
            4, 4, de265_chroma_420, &plane_view, &plane_view,
            &plane_view, rgb.data(), 12, 99,
            DE265_CHROMA_ALIGN_LOCATION_LEFT,
            DE265_CHROMA_ALIGN_MATRIX_BT601,
            DE265_CHROMA_ALIGN_RANGE_FULL) == DE265_CHROMA_ALIGN_BAD_ARG);
}

void benchmark_conversion()
{
  const int width = 1920;
  const int height = 1080;
  const int chroma_width = width / 2;
  const int chroma_height = height / 2;
  const BytePlane y = make_plane(width, height, 64,
                                 [&](int x, int y, uint8_t* value) {
                                   *value = static_cast<uint8_t>((x + y) & 255);
                                 });
  const BytePlane cb = make_plane(chroma_width, chroma_height, 64,
                                  [&](int x, int y, uint8_t* value) {
                                    *value = static_cast<uint8_t>((x * 3 + y) & 255);
                                  });
  const BytePlane cr = make_plane(chroma_width, chroma_height, 64,
                                  [&](int x, int y, uint8_t* value) {
                                    *value = static_cast<uint8_t>((x + y * 5) & 255);
                                  });
  const de265_chroma_align_plane y_view = y.view();
  const de265_chroma_align_plane cb_view = cb.view();
  const de265_chroma_align_plane cr_view = cr.view();
  std::vector<uint8_t> rgb(static_cast<size_t>(width) * height * 3);

  const int modes[] = {DE265_CHROMA_ALIGN_NEAREST,
                       DE265_CHROMA_ALIGN_BILINEAR,
                       DE265_CHROMA_ALIGN_EDGE_GUIDED};
  const char* names[] = {"nearest", "bilinear", "edge-guided"};

  for (int mode_index = 0; mode_index < 3; ++mode_index) {
    const int mode = modes[mode_index];
    CHECK(de265_chroma_align_to_rgb24(
              width, height, de265_chroma_420, &y_view, &cb_view, &cr_view,
              rgb.data(), width * 3, mode,
              DE265_CHROMA_ALIGN_LOCATION_LEFT,
              DE265_CHROMA_ALIGN_MATRIX_BT709,
              DE265_CHROMA_ALIGN_RANGE_FULL) == DE265_CHROMA_ALIGN_OK);

    const double start = monotonic_ms();
    constexpr int iterations = 5;
    for (int iteration = 0; iteration < iterations; ++iteration) {
      CHECK(de265_chroma_align_to_rgb24(
                width, height, de265_chroma_420, &y_view, &cb_view,
                &cr_view, rgb.data(), width * 3, mode,
                DE265_CHROMA_ALIGN_LOCATION_LEFT,
                DE265_CHROMA_ALIGN_MATRIX_BT709,
                DE265_CHROMA_ALIGN_RANGE_FULL) == DE265_CHROMA_ALIGN_OK);
    }
    const double elapsed = monotonic_ms() - start;
    const double frame_ms = elapsed / iterations;
    const double megapixels_per_second =
        static_cast<double>(width * height) / 1.0e6 / (frame_ms / 1000.0);
    std::printf("  BENCH %-12s frame_ms=%.3f mpix_s=%.1f\n",
                names[mode_index], frame_ms, megapixels_per_second);
  }
}

}  // namespace

int main()
{
  std::printf("chroma-align-test\n");
  test_arguments();
  test_red_green_alignment();
  test_extreme_saturation();
  test_high_bit_depth();
  benchmark_conversion();
  std::printf("chroma-align-test: %d failure(s)\n", g_failures);
  return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
