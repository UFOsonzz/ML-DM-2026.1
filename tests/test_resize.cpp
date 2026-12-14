#include "image.hpp"
#include <iostream>

int main() try {
    image::Gray input(2, 2);
    input.pixels = {0, 10, 20, 30};
    auto identity = image::crop_resize(input, 0, 0, 2, 2, 2, 2);
    if (identity.pixels != input.pixels)
        throw std::runtime_error("Identity crop changed pixels");
    auto enlarged = image::crop_resize(input, 0, 0, 2, 2, 4, 4);
    const std::array<float, 16> expected{0,  2.5f,  7.5f,  10, 5,  7.5f,  12.5f, 15,
                                         15, 17.5f, 22.5f, 25, 20, 22.5f, 27.5f, 30};
    for (std::size_t i = 0; i < expected.size(); ++i)
        if (std::abs(enlarged.pixels[i] - expected[i]) > 1e-6f)
            throw std::runtime_error("Bilinear interpolation mismatch");
    auto clamped = image::crop_resize(input, -4, -4, 1, 1, 3, 2);
    for (auto value : clamped.pixels)
        if (value != 0)
            throw std::runtime_error("Crop boundary was not clamped");
    std::cout << "Runtime crop/resize passed\n";
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
