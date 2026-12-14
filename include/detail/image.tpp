#pragma once
namespace image {
template <std::size_t NN, std::size_t NM, std::size_t N, std::size_t M>
[[nodiscard]] RGBImage<NN, NM> resize(const RGBImage<N, M> &src) {
    static_assert(NN && NM && N && M);
    RGBImage<NN, NM> out{};
    constexpr auto columns = [] {
        std::array<std::size_t, NM> a{};
        for (std::size_t x = 0; x < NM; ++x)
            a[x] = x * M / NM;
        return a;
    }();
    for (std::size_t y = 0; y < NN; ++y)
        for (std::size_t x = 0; x < NM; ++x)
            out[y][x] = src[y * N / NN][columns[x]];
    return out;
}
template <std::size_t N, std::size_t M>
[[nodiscard]] GreyImage<N, M> convert_rgb_to_grey_img(const RGBImage<N, M> &src) noexcept {
    GreyImage<N, M> out{};
    for (std::size_t y = 0; y < N; ++y)
        for (std::size_t x = 0; x < M; ++x)
            out[y][x] = convert_rgb_to_grey(src[y][x]);
    return out;
}
template <std::size_t N, std::size_t M> void print_image(const RGBImage<N, M> &src) {
    for (const auto &row : src) {
        for (const auto &p : row)
            std::printf("\033[38;2;%d;%d;%dm0\033[0m", p[0], p[1], p[2]);
        std::puts("");
    }
}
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
