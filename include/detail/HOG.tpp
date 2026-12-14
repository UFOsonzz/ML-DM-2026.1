#pragma once
namespace helmet {
template <class L, bool FastAngle, bool Spatial>
HogGrid<L, FastAngle, Spatial>::HogGrid(const image::Gray &im) {
    int cx = im.width / L::cell, cy = im.height / L::cell;
    if (cx < 2 || cy < 2)
        throw std::runtime_error("Image too small for HOG");
    cols = cx - 1;
    rows = cy - 1;
    std::vector<float> hist(std::size_t(cx) * cy * L::bins, 0.f);
    if constexpr (Spatial) {
        // Each worker owns one patch.
        std::vector<int> left(im.width), top(im.height);
        std::vector<float> fx(im.width), fy(im.height);
        for (int x = 0; x < im.width; ++x) {
            float u = (x + .5f) / L::cell - .5f;
            left[x] = int(std::floor(u));
            fx[x] = u - left[x];
        }
        for (int y = 0; y < im.height; ++y) {
            float u = (y + .5f) / L::cell - .5f;
            top[y] = int(std::floor(u));
            fy[y] = u - top[y];
        }
        for (int y = 0; y < im.height; ++y)
            for (int x = 0; x < im.width; ++x) {
                float gx = im(y, std::min(x + 1, im.width - 1)) - im(y, std::max(x - 1, 0));
                float gy = im(std::min(y + 1, im.height - 1), x) - im(std::max(y - 1, 0), x);
                float a;
                if constexpr (FastAngle)
                    a = unsigned_angle_lookup(gx, gy) * (L::bins / std::numbers::pi_v<float>);
                else
                    a = std::atan2(gy, gx) * (L::bins / std::numbers::pi_v<float>);
                if (a < 0)
                    a += L::bins;
                if (a >= L::bins)
                    a -= L::bins;
                int bin = int(a);
                float fraction = a - bin, mag = std::sqrt(gx * gx + gy * gy);
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx) {
                        int xx = left[x] + dx, yy = top[y] + dy;
                        if (xx < 0 || xx >= cx || yy < 0 || yy >= cy)
                            continue;
                        float weight = mag * (dx ? fx[x] : 1 - fx[x]) * (dy ? fy[y] : 1 - fy[y]);
                        auto dst = hist.data() + (yy * cx + xx) * L::bins;
                        dst[bin] += weight * (1 - fraction);
                        dst[(bin + 1) % L::bins] += weight * fraction;
                    }
            }
    } else {
        // Cell tiles need no atomics.
        for (int ty = 0; ty < cy; ++ty)
            for (int tx = 0; tx < cx; ++tx) {
                float *dst = hist.data() + (ty * cx + tx) * L::bins;
                for (int y = ty * L::cell; y < (ty + 1) * L::cell; ++y)
                    for (int x = tx * L::cell; x < (tx + 1) * L::cell; ++x) {
                        float gx = im(y, std::min(x + 1, im.width - 1)) - im(y, std::max(x - 1, 0));
                        float gy =
                            im(std::min(y + 1, im.height - 1), x) - im(std::max(y - 1, 0), x);
                        float a;
                        if constexpr (FastAngle)
                            a = unsigned_angle_lookup(gx, gy) *
                                (L::bins / std::numbers::pi_v<float>);
                        else
                            a = std::atan2(gy, gx) * (L::bins / std::numbers::pi_v<float>);
                        if (a < 0)
                            a += L::bins;
                        if (a >= L::bins)
                            a -= L::bins;
                        int bin = int(a);
                        float fraction = a - bin, mag = std::sqrt(gx * gx + gy * gy);
                        dst[bin] += mag * (1 - fraction);
                        dst[(bin + 1) % L::bins] += mag * fraction;
                    }
            }
    }
    blocks.resize(std::size_t(cols) * rows * L::block_size);
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x) {
            float *out = blocks.data() + (y * cols + x) * L::block_size;
            for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx)
                    std::copy_n(hist.data() + ((y + dy) * cx + x + dx) * L::bins, L::bins,
                                out + (dy * 2 + dx) * L::bins);
            float norm = 1e-6f;
#pragma omp simd reduction(+ : norm)
            for (int k = 0; k < L::block_size; ++k)
                norm += out[k] * out[k];
            float inv = 1 / std::sqrt(norm);
            norm = 1e-6f;
            for (int k = 0; k < L::block_size; ++k) {
                out[k] = std::min(.2f, out[k] * inv);
                norm += out[k] * out[k];
            }
            inv = 1 / std::sqrt(norm);
#pragma omp simd
            for (int k = 0; k < L::block_size; ++k)
                out[k] *= inv;
        }
}
template <class L, bool FastAngle, bool Spatial>
typename L::Feature HogGrid<L, FastAngle, Spatial>::window(int x, int y) const {
    if (x < 0 || y < 0 || x + L::cols > cols || y + L::rows > rows)
        throw std::runtime_error("HOG window outside grid");
    typename L::Feature out{};
    for (int j = 0; j < L::rows; ++j)
        std::copy_n(blocks.data() + ((y + j) * cols + x) * L::block_size, L::cols * L::block_size,
                    out.data() + j * L::cols * L::block_size);
    return out;
}
template <class L, bool FastAngle, bool Spatial>
float HogGrid<L, FastAngle, Spatial>::score(int x, int y, std::span<const float> w,
                                            float bias) const {
    if (w.size() != L::dimensions || x < 0 || y < 0 || x + L::cols > cols || y + L::rows > rows)
        throw std::runtime_error("Invalid HOG scoring shape");
    float s = bias;
    for (int j = 0; j < L::rows; ++j) {
        const float *p = blocks.data() + ((y + j) * cols + x) * L::block_size;
        const float *q = w.data() + j * L::cols * L::block_size;
        float part = 0;
#pragma omp simd reduction(+ : part)
        for (int k = 0; k < L::cols * L::block_size; ++k)
            part += p[k] * q[k];
        s += part;
    }
    return s;
}
}
