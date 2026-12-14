#pragma once
namespace image {
inline Gray read_pgm(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    auto token = [&]() {
        std::string s;
        while (f >> s) {
            if (s[0] != '#')
                return s;
            f.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
        }
        throw std::runtime_error("Truncated PGM: " + path);
    };
    if (token() != "P5")
        throw std::runtime_error("Expected binary P5 PGM: " + path);
    int w = std::stoi(token()), h = std::stoi(token()), max = std::stoi(token());
    if (max != 255)
        throw std::runtime_error("PGM maxval must be 255");
    char separator{};
    f.get(separator);
    if (separator == '\r' && f.peek() == '\n')
        f.get();
    Gray out(w, h);
    std::vector<unsigned char> bytes(out.pixels.size());
    if (!f.read(reinterpret_cast<char *>(bytes.data()), std::streamsize(bytes.size())))
        throw std::runtime_error("Truncated PGM pixels");
    std::transform(bytes.begin(), bytes.end(), out.pixels.begin(),
                   [](unsigned char x) { return float(x); });
    return out;
}
inline Gray crop_resize(const Gray &src, float x, float y, float w, float h, int ow, int oh) {
    if (!(w > 0 && h > 0) || !std::isfinite(x + y + w + h))
        throw std::runtime_error("Invalid crop");
    Gray out(ow, oh);
    for (int j = 0; j < oh; ++j) {
        float sy = std::clamp(y + (j + .5f) * h / oh - .5f, 0.f, float(src.height - 1));
        int y0 = int(sy), y1 = std::min(y0 + 1, src.height - 1);
        float fy = sy - y0;
#pragma omp simd
        for (int i = 0; i < ow; ++i) {
            float sx = std::clamp(x + (i + .5f) * w / ow - .5f, 0.f, float(src.width - 1));
            int x0 = int(sx), x1 = std::min(x0 + 1, src.width - 1);
            float fx = sx - x0;
            out(j, i) = (1 - fy) * ((1 - fx) * src(y0, x0) + fx * src(y0, x1)) +
                        fy * ((1 - fx) * src(y1, x0) + fx * src(y1, x1));
        }
    }
    return out;
}
}
