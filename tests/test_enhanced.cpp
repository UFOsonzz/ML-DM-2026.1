#include "enhanced.hpp"
#include "enhanced_io.hpp"
#include <iostream>
#include <unistd.h>
using namespace helmet;
using namespace helmet::enhanced;
void require(bool value, const char *what) {
  if (!value)
    throw std::runtime_error(what);
}
float distance(const Feature &a, const Feature &b) {
  float sum = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    sum += (a[i] - b[i]) * (a[i] - b[i]);
  return std::sqrt(sum);
}
int main() try {
  image::Gray a(64, 64), b(64, 64);
  for (int y = 0; y < 64; ++y)
    for (int x = 0; x < 64; ++x) {
      a(y, x) = x >= 24 ? 255 : 0;
      b(y, x) = x >= 25 ? 255 : 0;
    }
  auto hard_a = HogGrid<HeadLayout, false, false>(a).window(0, 0),
       hard_b = HogGrid<HeadLayout, false, false>(b).window(0, 0);
  auto soft_a = HogGrid<HeadLayout, false, true>(a).window(0, 0),
       soft_b = HogGrid<HeadLayout, false, true>(b).window(0, 0);
  require(distance(soft_a, soft_b) < distance(hard_a, hard_b),
          "Spatial interpolation should reduce cell-boundary shift artifacts");
  image::Gray gray(64, 64);
  std::fill(gray.pixels.begin(), gray.pixels.end(), 80);
  ColorImage rgb{64, 64, std::vector<image::RGBPixel>(4096, {20, 100, 200})};
  auto feature = describe_rich(gray, rgb);
  for (float v : feature)
    require(std::isfinite(v), "Finite rich feature");
  require(std::all_of(feature.begin(), feature.begin() + 2 * hog_dim,
                      [](float v) { return v == 0; }),
          "Constant patches have zero HOG");
  float lbp_norm = 0;
  for (int i = 2 * hog_dim + color_dim; i < rich_dim; ++i)
    lbp_norm += feature[i] * feature[i];
  require(std::abs(lbp_norm - .25f) < 1e-5f, "LBP group normalization");
  require(uniform_lbp()[0] != uniform_lbp()[255] && uniform_lbp()[0] < 58 &&
              uniform_lbp()[255] < 58 && uniform_lbp()[85] == 58,
          "Uniform and nonuniform LBP mapping");
  require(rider_support({40, 20, 20, 20}, {20, 60, 60, 50}),
          "Head above bike support");
  require(!rider_support({300, 0, 20, 20}, {20, 60, 60, 50}),
          "Distant head must not get bike support");
  auto color_small = resize_color(rgb, 32, 32);
  require(color_small.width == 32 && color_small.pixels[0] == rgb.pixels[0],
          "Constant RGB resize");
  auto proposals = propose(rgb, 64, 64, true);
  require(proposals.heads.size() == proposals.fine.size(),
          "Proposal origin flags aligned");
  auto path = std::filesystem::temp_directory_path() /
              ("helmet-jpeg-test-" + std::to_string(::getpid()) + ".jpg");
  {
    FILE *f = std::fopen(path.c_str(), "wb");
    require(f, "JPEG temp file");
    jpeg_compress_struct codec{};
    jpeg_error_mgr error{};
    codec.err = jpeg_std_error(&error);
    jpeg_create_compress(&codec);
    jpeg_stdio_dest(&codec, f);
    codec.image_width = 64;
    codec.image_height = 64;
    codec.input_components = 3;
    codec.in_color_space = JCS_RGB;
    jpeg_set_defaults(&codec);
    jpeg_set_quality(&codec, 100, TRUE);
    jpeg_start_compress(&codec, TRUE);
    while (codec.next_scanline < codec.image_height) {
      JSAMPROW row = reinterpret_cast<JSAMPROW>(rgb.pixels.data() +
                                                codec.next_scanline * 64);
      jpeg_write_scanlines(&codec, &row, 1);
    }
    jpeg_finish_compress(&codec);
    jpeg_destroy_compress(&codec);
    std::fclose(f);
  }
  auto decoded = read_color(path.string());
  require(decoded.width == 64 && decoded.height == 64, "JPEG dimensions");
  for (int c = 0; c < 3; ++c)
    require(std::abs(int(decoded.pixels[0][c]) - int(rgb.pixels[0][c])) <= 3,
            "JPEG RGB decode");
  {
    std::ofstream f(path, std::ios::binary);
    f << "invalid";
  }
  bool rejected = false;
  try {
    read_color(path.string());
  } catch (const std::exception &) {
    rejected = true;
  }
  require(rejected, "Invalid JPEG throws without exiting");
  std::filesystem::remove(path);
  std::cout
      << "Enhanced HOG, HSV/LBP, small ROI, context and JPEG tests passed\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
