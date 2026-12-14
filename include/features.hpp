#pragma once
#include "detector.hpp"
#include <filesystem>
namespace helmet {
struct FeatureData {
    std::vector<float> x;
    std::vector<int> y;
    void save(const std::string &path) const {
        static_assert(sizeof(float) == 4 && sizeof(int) == 4);
        std::ofstream f(path, std::ios::binary);
        const std::uint64_t marker = 0x484f474645415431ULL, n = y.size(),
                            d = HeadLayout::dimensions;
        f.write(reinterpret_cast<const char *>(&marker), 8);
        f.write(reinterpret_cast<const char *>(&n), 8);
        f.write(reinterpret_cast<const char *>(&d), 8);
        f.write(reinterpret_cast<const char *>(y.data()), std::streamsize(y.size() * sizeof(int)));
        f.write(reinterpret_cast<const char *>(x.data()),
                std::streamsize(x.size() * sizeof(float)));
        if (!f)
            throw std::runtime_error("Feature cache write failed");
    }
    static FeatureData load(const std::string &path) {
        std::ifstream f(path, std::ios::binary);
        std::uint64_t marker{}, n{}, d{};
        f.read(reinterpret_cast<char *>(&marker), 8);
        f.read(reinterpret_cast<char *>(&n), 8);
        f.read(reinterpret_cast<char *>(&d), 8);
        if (!f || marker != 0x484f474645415431ULL || d != HeadLayout::dimensions || n == 0 ||
            n > 10000000 || std::filesystem::file_size(path) != 24 + n * 4 + n * d * 4)
            throw std::runtime_error("Invalid feature cache");
        FeatureData data;
        data.x.resize(n * d);
        data.y.resize(n);
        f.read(reinterpret_cast<char *>(data.y.data()), std::streamsize(n * 4));
        f.read(reinterpret_cast<char *>(data.x.data()), std::streamsize(n * d * 4));
        if (!f)
            throw std::runtime_error("Truncated feature cache");
        return data;
    }
};
}
