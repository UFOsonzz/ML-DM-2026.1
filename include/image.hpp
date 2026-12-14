#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <ranges>
#include <stdexcept>
#include <string>
#include <vector>
namespace image {
using RGBPixel = std::array<std::uint8_t, 3>;
using GreyPixel = float;
template <std::size_t N, std::size_t M> using RGBImage = std::array<std::array<RGBPixel, M>, N>;
template <std::size_t N, std::size_t M> using GreyImage = std::array<std::array<GreyPixel, M>, N>;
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
inline constexpr float convert_rgb_to_grey(const RGBPixel &p) noexcept {
    return .299f * p[0] + .587f * p[1] + .114f * p[2];
}
Gray read_pgm(const std::string &path);
Gray crop_resize(const Gray &src, float x, float y, float w, float h, int ow, int oh);
}
#include "detail/image.tpp"
