#pragma once
#include "detector.hpp"

namespace helmet {
inline Feature hybrid_feature(const image::Gray &gray, Box box) {
    auto patch = image::crop_resize(gray, box.x, box.y, box.w, box.h, 64, 64);
    auto feature = HogGrid<HeadLayout, default_fast_angle, true>(patch).window(0, 0);
    for (auto &value : feature)
        value /= 7;
    return feature;
}
}
