#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
namespace helmet {
// Piecewise-linear atan on [0,1]. The interpolation error is bounded by
// max|atan''(x)| * step^2 / 8 < 8e-8 radians (before float roundoff).
inline float unsigned_angle_lookup(float gx, float gy) noexcept {
    static const std::array<float, 1025> table = [] {
        std::array<float, 1025> values{};
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = std::atan(float(i) / 1024);
        return values;
    }();
    float ax = std::abs(gx), ay = std::abs(gy), maximum = std::max(ax, ay);
    if (maximum == 0)
        return 0;
    float index = std::min(ax, ay) / maximum * 1024;
    int lower = std::min(int(index), 1023);
    float fraction = index - lower;
    float angle = table[lower] + fraction * (table[lower + 1] - table[lower]);
    if (ay > ax)
        angle = std::numbers::pi_v<float> / 2 - angle;
    if ((gx < 0) != (gy < 0))
        angle = std::numbers::pi_v<float> - angle;
    return angle;
}
#ifdef HELMET_FAST_ANGLE
inline constexpr bool default_fast_angle = true;
#else
inline constexpr bool default_fast_angle = false;
#endif
}
