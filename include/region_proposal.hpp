#pragma once
#include "detector.hpp"
#include <queue>
#include <set>
#include <tuple>
namespace helmet {
// Compact graph segmentation and adjacent-region merging.
struct ColorImage {
    int width{}, height{};
    std::vector<image::RGBPixel> pixels;
    static ColorImage read(const std::string &path) {
        std::ifstream f(path, std::ios::binary);
        std::string magic;
        int w{}, h{}, maximum{};
        if (!(f >> magic >> w >> h >> maximum) || magic != "P6" || maximum != 255 || w < 1 ||
            h < 1 || w > 640 || h > 640)
            throw std::runtime_error("Expected P6 RGB image, maximum side <=640");
        if (f.get() == '\r' && f.peek() == '\n')
            f.get();
        ColorImage out{w, h, std::vector<image::RGBPixel>(std::size_t(w) * h)};
        f.read(reinterpret_cast<char *>(out.pixels.data()), std::streamsize(w * h * 3));
        if (!f)
            throw std::runtime_error("Truncated PPM");
        return out;
    }
};
struct Region {
    int x0{}, y0{}, x1{}, y1{}, size{};
    bool active = true;
    std::array<float, 24> histogram{};
    std::set<int> neighbors;
};
struct RegionProposer {
    float min_aspect = .25f, max_aspect = 1.8f, min_height = 12, max_height = 640;
    struct Edge {
        int a, b;
        float weight;
    };
    struct UnionFind {
        std::vector<int> parent, size;
        std::vector<float> internal;
        explicit UnionFind(int n) : parent(n), size(n, 1), internal(n) {
            std::iota(parent.begin(), parent.end(), 0);
        }
        int root(int x) {
            while (x != parent[x]) {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        }
        void join(int a, int b, float weight) {
            a = root(a);
            b = root(b);
            if (a == b)
                return;
            if (size[a] < size[b])
                std::swap(a, b);
            parent[b] = a;
            size[a] += size[b];
            internal[a] = weight;
        }
    };
    std::vector<Box> operator()(const ColorImage &im, int target_width, int target_height) const {
        if (im.pixels.size() != std::size_t(im.width) * im.height || target_width < 1 ||
            target_height < 1)
            throw std::runtime_error("Invalid region image");
        const int width = im.width, height = im.height, n = width * height;
        std::vector<Edge> edges;
        edges.reserve(std::size_t(n) * 4);
        auto distance = [&](int a, int b) {
            float sum = 0;
            for (int c = 0; c < 3; ++c) {
                float d = float(im.pixels[a][c]) - im.pixels[b][c];
                sum += d * d;
            }
            return std::sqrt(sum);
        };
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                for (auto [dx, dy] :
                     std::array<std::pair<int, int>, 4>{{{1, 0}, {0, 1}, {1, 1}, {-1, 1}}}) {
                    int xx = x + dx, yy = y + dy;
                    if (xx >= 0 && xx < width && yy < height) {
                        int a = y * width + x, b = yy * width + xx;
                        edges.push_back({a, b, distance(a, b)});
                    }
                }
        std::stable_sort(edges.begin(), edges.end(),
                         [](const Edge &a, const Edge &b) { return a.weight < b.weight; });
        std::set<std::tuple<int, int, int, int>> unique;
        auto add = [&](int x0, int y0, int x1, int y1) {
            int w = x1 - x0, h = y1 - y0;
            float ratio = float(w) / std::max(1, h), scaled_h = float(h) * target_height / height;
            if (w >= 3 && h >= 3 && ratio >= min_aspect && ratio <= max_aspect &&
                scaled_h >= min_height && scaled_h <= max_height)
                unique.emplace(x0, y0, x1, y1);
        };
        for (float k : {40.f, 120.f, 300.f}) {
            UnionFind uf(n);
            for (auto e : edges) {
                int a = uf.root(e.a), b = uf.root(e.b);
                if (a != b && e.weight <= std::min(uf.internal[a] + k / uf.size[a],
                                                   uf.internal[b] + k / uf.size[b]))
                    uf.join(a, b, e.weight);
            }
            for (auto e : edges) {
                int a = uf.root(e.a), b = uf.root(e.b);
                if (a != b && (uf.size[a] < 20 || uf.size[b] < 20))
                    uf.join(a, b, e.weight);
            }
            std::vector<int> ids(n, -1);
            std::vector<Region> regions;
            regions.reserve(n / 5);
            std::vector<int> labels(n);
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x) {
                    int p = y * width + x, root = uf.root(p);
                    // Dense root ids allow direct lookup.
                    if (ids[root] == -1) {
                        ids[root] = int(regions.size());
                        regions.push_back({x, y, x + 1, y + 1, 0, true, {}, {}});
                    }
                    int id = ids[root];
                    labels[p] = id;
                    auto &r = regions[id];
                    r.x0 = std::min(r.x0, x);
                    r.y0 = std::min(r.y0, y);
                    r.x1 = std::max(r.x1, x + 1);
                    r.y1 = std::max(r.y1, y + 1);
                    ++r.size;
                    for (int c = 0; c < 3; ++c)
                        ++r.histogram[c * 8 + im.pixels[p][c] / 32];
                }
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x) {
                    int a = labels[y * width + x];
                    for (auto [dx, dy] : std::array<std::pair<int, int>, 2>{{{1, 0}, {0, 1}}})
                        if (x + dx < width && y + dy < height) {
                            int b = labels[(y + dy) * width + x + dx];
                            if (a != b) {
                                regions[a].neighbors.insert(b);
                                regions[b].neighbors.insert(a);
                            }
                        }
                }
            for (auto &r : regions)
                for (auto &v : r.histogram)
                    v /= r.size;
            auto area = [](const Region &r) { return (r.x1 - r.x0) * (r.y1 - r.y0); };
            auto similarity = [&](int a, int b) {
                const auto &r = regions[a];
                const auto &s = regions[b];
                float color = 0;
                for (int j = 0; j < 24; ++j)
                    color += std::min(r.histogram[j], s.histogram[j]) / 3;
                int bounding = (std::max(r.x1, s.x1) - std::min(r.x0, s.x0)) *
                               (std::max(r.y1, s.y1) - std::min(r.y0, s.y0));
                return color + 1.f - float(r.size + s.size) / n + 1.f -
                       float(bounding - r.size - s.size) / n;
            };
            struct Pair {
                float score;
                int a, b;
                bool operator<(const Pair &s) const {
                    return std::tie(score, a, b) < std::tie(s.score, s.a, s.b);
                }
            };
            std::priority_queue<Pair> queue;
            for (int a = 0; a < int(regions.size()); ++a)
                for (int b : regions[a].neighbors)
                    if (a < b)
                        queue.push({similarity(a, b), a, b});
            while (!queue.empty()) {
                auto pair = queue.top();
                queue.pop();
                if (!regions[pair.a].active || !regions[pair.b].active)
                    continue;
                // Copy fields before append: the contiguous vector can reallocate.
                const auto a = regions[pair.a], b = regions[pair.b];
                Region r{std::min(a.x0, b.x0),
                         std::min(a.y0, b.y0),
                         std::max(a.x1, b.x1),
                         std::max(a.y1, b.y1),
                         a.size + b.size,
                         true,
                         {},
                         {}};
                for (int j = 0; j < 24; ++j)
                    r.histogram[j] = (a.histogram[j] * a.size + b.histogram[j] * b.size) / r.size;
                for (int id : a.neighbors)
                    if (regions[id].active && id != pair.b)
                        r.neighbors.insert(id);
                for (int id : b.neighbors)
                    if (regions[id].active && id != pair.a)
                        r.neighbors.insert(id);
                regions[pair.a].active = regions[pair.b].active = false;
                int id = int(regions.size());
                regions.push_back(std::move(r));
                for (int other : regions[id].neighbors) {
                    regions[other].neighbors.erase(pair.a);
                    regions[other].neighbors.erase(pair.b);
                    regions[other].neighbors.insert(id);
                    queue.push({similarity(id, other), id, other});
                }
            }
            for (const auto &r : regions) {
                if (r.size < 20 || float(r.size) / area(r) < .15f)
                    continue;
                add(r.x0, r.y0, r.x1, r.y1);
                int px = (r.x1 - r.x0) / 10, py = (r.y1 - r.y0) / 10;
                add(std::max(0, r.x0 - px), std::max(0, r.y0 - py), std::min(width, r.x1 + px),
                    std::min(height, r.y1 + py));
                // Tall connected regions may represent a rider: propose its top.
                if (r.y1 - r.y0 > 1.5f * (r.x1 - r.x0))
                    for (float fraction : {.25f, .4f})
                        add(r.x0, r.y0, r.x1, r.y0 + int((r.y1 - r.y0) * fraction));
            }
        }
        std::vector<Box> out;
        out.reserve(unique.size());
        for (auto [x0, y0, x1, y1] : unique)
            out.push_back({float(x0) * target_width / width, float(y0) * target_height / height,
                           float(x1 - x0) * target_width / width,
                           float(y1 - y0) * target_height / height});
        return out;
    }
};
} // namespace helmet
