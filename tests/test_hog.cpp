#include "HOG.hpp"
#include <iostream>

template <bool Spatial> void check_unsigned_gradient() {
    image::Gray forward(64, 64), reverse(64, 64);
    for (int y = 0; y < 64; ++y)
        for (int x = 0; x < 64; ++x) {
            forward(y, x) = float(y);
            reverse(y, x) = 63.f - y;
        }
    auto a =
        helmet::HogGrid<helmet::HeadLayout, helmet::default_fast_angle, Spatial>(forward).window(0,
                                                                                                 0);
    auto b =
        helmet::HogGrid<helmet::HeadLayout, helmet::default_fast_angle, Spatial>(reverse).window(0,
                                                                                                 0);
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!std::isfinite(a[i]) || a[i] < 0 || std::abs(a[i] - b[i]) > 1e-5f)
            throw std::runtime_error("Unsigned HOG gradient mismatch");
}

int main() try {
    static_assert(helmet::HeadLayout::dimensions == 1764);
    check_unsigned_gradient<false>();
    check_unsigned_gradient<true>();
    std::cout << "Legacy and spatial head HOG passed\n";
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
