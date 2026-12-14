#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
namespace image {
using RGBPixel = std::array<std::uint8_t, 3>;
struct Gray {
    int width{}, height{};
    std::vector<float> pixels;
    Gray() = default;
    Gray(int w, int h) : width(w), height(h) {
        if (w <= 0 || h <= 0 || std::uint64_t(w) * h > 100000000)
            throw std::runtime_error("Invalid image dimensions");
        pixels.resize(std::size_t(w) * h);
    }
    float &operator()(int y, int x) {
        return pixels[std::size_t(y) * width + x];
    }
    float operator()(int y, int x) const {
        return pixels[std::size_t(y) * width + x];
    }
};
Gray read_pgm(const std::string &path);
Gray crop_resize(const Gray &src, float x, float y, float w, float h, int ow, int oh);
}
#include "detail/image.tpp"
