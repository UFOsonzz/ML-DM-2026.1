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
class HOG {
  public:
    static HOG &get_instance() {
        static HOG instance;
        return instance;
    }
    template <std::size_t N, std::size_t M, std::size_t B>
    auto run_hog(const image::RGBImage<N, M> &src) const {
        image::Gray gray(M, N);
        for (std::size_t y = 0; y < N; ++y)
            for (std::size_t x = 0; x < M; ++x)
                gray(y, x) = image::convert_rgb_to_grey(src[y][x]);
        return helmet::describe<helmet::HogLayout<M, N, 8, B>>(gray);
    }
};
#include "detail/HOG.tpp"
