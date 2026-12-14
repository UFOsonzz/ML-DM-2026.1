#include "HOG.hpp"
#include <iostream>
int main() {
    image::RGBImage<128, 128> im{};
    for (int y = 0; y < 128; ++y)
        for (int x = 0; x < 128; ++x)
            im[y][x] = {static_cast<unsigned char>(x), 0, 0};
    auto feature = HOG::get_instance().run_hog<128, 128, 9>(im);
    static_assert(feature.size() == 8100);
    for (float value : feature)
        if (!std::isfinite(value) || value < 0)
            return 1;
    std::cout << "128x128 HOG compatibility passed\n";
}
