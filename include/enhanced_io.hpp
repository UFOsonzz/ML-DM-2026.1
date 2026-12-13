#pragma once
#include "region_proposal.hpp"
#include <csetjmp>
#include <cstdlib>
#include <filesystem>
#include <jpeglib.h>
#include <memory>
namespace helmet::enhanced {
struct JpegError {
  jpeg_error_mgr base;
  std::jmp_buf jump;
  char message[JMSG_LENGTH_MAX]{};
};
inline void jpeg_failure(j_common_ptr codec) {
  auto *error = reinterpret_cast<JpegError *>(codec->err);
  (*codec->err->format_message)(codec, error->message);
  std::longjmp(error->jump, 1);
}
struct FileCloser {
  void operator()(FILE *file) const { std::fclose(file); }
};
inline ColorImage read_color(const std::string &path) {
  auto extension = std::filesystem::path(path).extension().string();
  if (extension != ".jpg" && extension != ".jpeg" && extension != ".JPG")
    return ColorImage::read(path);
  std::unique_ptr<FILE, FileCloser> file(std::fopen(path.c_str(), "rb"));
  if (!file)
    throw std::runtime_error("Cannot read JPEG: " + path);
  auto codec = std::make_unique<jpeg_decompress_struct>();
  auto error = std::make_unique<JpegError>();
  codec->err = jpeg_std_error(&error->base);
  error->base.error_exit = jpeg_failure;
  unsigned char *volatile buffer = nullptr;
  if (setjmp(error->jump)) {
    std::free(buffer);
    jpeg_destroy_decompress(codec.get());
    throw std::runtime_error(std::string("JPEG decode failed: ") +
                             error->message);
  }
  jpeg_create_decompress(codec.get());
  jpeg_stdio_src(codec.get(), file.get());
  jpeg_read_header(codec.get(), TRUE);
  codec->out_color_space = JCS_RGB;
  jpeg_start_decompress(codec.get());
  if (codec->output_width == 0 || codec->output_height == 0 ||
      codec->output_width > 640 || codec->output_height > 640 ||
      codec->output_components != 3) {
    jpeg_destroy_decompress(codec.get());
    throw std::runtime_error(
        "Enhanced JPEG must have maximum side <=640; resize before inference");
  }
  const int width = int(codec->output_width),
            height = int(codec->output_height);
  buffer = static_cast<unsigned char *>(
      std::malloc(std::size_t(width) * height * 3));
  if (!buffer) {
    jpeg_destroy_decompress(codec.get());
    throw std::bad_alloc();
  }
  while (codec->output_scanline < codec->output_height) {
    JSAMPROW row = buffer + std::size_t(codec->output_scanline) * width * 3;
    jpeg_read_scanlines(codec.get(), &row, 1);
  }
  jpeg_finish_decompress(codec.get());
  jpeg_destroy_decompress(codec.get());
  std::unique_ptr<unsigned char, decltype(&std::free)> owned(buffer,
                                                             &std::free);
  ColorImage out{width, height,
                 std::vector<image::RGBPixel>(std::size_t(width) * height)};
  std::copy_n(buffer, std::size_t(width) * height * 3,
              reinterpret_cast<unsigned char *>(out.pixels.data()));
  return out;
}
} // namespace helmet::enhanced
