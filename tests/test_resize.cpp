#include "image.hpp"
#include <iostream>
int main() {
    image::RGBImage<3, 5> im{};
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 5; ++x)
            im[y][x] = {static_cast<unsigned char>(y * 5 + x), 0, 0};
    auto resized = image::resize<7, 11>(im);
    for (int y = 0; y < 7; ++y)
        for (int x = 0; x < 11; ++x)
            if (resized[y][x] != im[y * 3 / 7][x * 5 / 11])
                return 1;
    std::cout << "Non-square nearest-neighbor resize passed\n";
}
