#pragma once
#include "image.hpp"
#include "orientation.hpp"
#include <numbers>
#include <span>
namespace helmet {
template <int Width = 64, int Height = 64, int Cell = 8, int Bins = 9> struct HogLayout {
    static_assert(Width % Cell == 0 && Height % Cell == 0 && Width >= 2 * Cell &&
                  Height >= 2 * Cell && Bins >= 2);
    static constexpr int width = Width, height = Height, cell = Cell, bins = Bins;
    static constexpr int block_size = 4 * Bins, cols = Width / Cell - 1, rows = Height / Cell - 1,
                         dimensions = cols * rows * block_size;
    using Feature = std::array<float, dimensions>;
};
using HeadLayout = HogLayout<>;
template <class Layout = HeadLayout, bool FastAngle = default_fast_angle, bool Spatial = false>
struct HogGrid {
    int cols{}, rows{};
    std::vector<float> blocks;
    explicit HogGrid(const image::Gray &image);
    [[nodiscard]] typename Layout::Feature window(int x, int y) const;
    [[nodiscard]] float score(int x, int y, std::span<const float> weights, float bias) const;
};
template <class Layout = HeadLayout> auto describe(const image::Gray &image) {
    if (image.width != Layout::width || image.height != Layout::height)
        throw std::runtime_error("HOG window shape mismatch");
    return HogGrid<Layout>(image).window(0, 0);
}
}
#include "detail/HOG.tpp"
