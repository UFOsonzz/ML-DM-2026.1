#pragma once
#include "region_proposal.hpp"
#include <bit>
#include <filesystem>
#include <memory>
namespace helmet::enhanced {
using SmallLayout = HogLayout<32, 32, 4>;
static_assert(SmallLayout::dimensions == HeadLayout::dimensions);
inline constexpr int hog_dim = 1764, color_dim = 64, lbp_dim = 236,
                     rich_dim = 2 * hog_dim + color_dim + lbp_dim;
using Rich = std::array<float, rich_dim>;
inline ColorImage resize_color(const ColorImage &src, int w, int h) {
  ColorImage out{w, h, std::vector<image::RGBPixel>(std::size_t(w) * h)};
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      float sy = std::clamp((y + .5f) * src.height / h - .5f, 0.f,
                            float(src.height - 1)),
            sx = std::clamp((x + .5f) * src.width / w - .5f, 0.f,
                            float(src.width - 1));
      int iy = int(sy), ix = int(sx), iy1 = std::min(iy + 1, src.height - 1),
          ix1 = std::min(ix + 1, src.width - 1);
      float fy = sy - iy, fx = sx - ix;
      for (int c = 0; c < 3; ++c) {
        float v = (1 - fy) * ((1 - fx) * src.pixels[iy * src.width + ix][c] +
                              fx * src.pixels[iy * src.width + ix1][c]) +
                  fy * ((1 - fx) * src.pixels[iy1 * src.width + ix][c] +
                        fx * src.pixels[iy1 * src.width + ix1][c]);
        out.pixels[y * w + x][c] =
            std::uint8_t(std::clamp(std::lround(v), 0L, 255L));
      }
    }
  return out;
}
inline ColorImage color_patch(const ColorImage &src, Box b, int w, int h,
                              int frame_width, int frame_height) {
  ColorImage out{w, h, std::vector<image::RGBPixel>(std::size_t(w) * h)};
  float bx = b.x * src.width / frame_width,
        by = b.y * src.height / frame_height,
        bw = b.w * src.width / frame_width,
        bh = b.h * src.height / frame_height;
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      float sy = std::clamp(by + (y + .5f) * bh / h - .5f, 0.f,
                            float(src.height - 1)),
            sx = std::clamp(bx + (x + .5f) * bw / w - .5f, 0.f,
                            float(src.width - 1));
      int iy = int(sy), ix = int(sx), iy1 = std::min(iy + 1, src.height - 1),
          ix1 = std::min(ix + 1, src.width - 1);
      float fy = sy - iy, fx = sx - ix;
      for (int c = 0; c < 3; ++c) {
        float v = (1 - fy) * ((1 - fx) * src.pixels[iy * src.width + ix][c] +
                              fx * src.pixels[iy * src.width + ix1][c]) +
                  fy * ((1 - fx) * src.pixels[iy1 * src.width + ix][c] +
                        fx * src.pixels[iy1 * src.width + ix1][c]);
        out.pixels[y * w + x][c] =
            std::uint8_t(std::clamp(std::lround(v), 0L, 255L));
      }
    }
  return out;
}
inline Feature head_feature(const image::Gray &gray, Box box, bool small) {
  if (small) {
    auto patch = image::crop_resize(gray, box.x, box.y, box.w, box.h, 32, 32);
    return HogGrid<SmallLayout, default_fast_angle, true>(patch).window(0, 0);
  }
  auto patch = image::crop_resize(gray, box.x, box.y, box.w, box.h, 64, 64);
  return HogGrid<HeadLayout, default_fast_angle, true>(patch).window(0, 0);
}
inline const std::array<int, 256> &uniform_lbp() {
  static const auto table = []() {
    std::array<int, 256> out{};
    int next = 0;
    for (int p = 0; p < 256; ++p) {
      unsigned r = ((unsigned(p) << 1) | (unsigned(p) >> 7)) & 255;
      int changes = std::popcount(unsigned(p) ^ r);
      out[p] = changes <= 2 ? next++ : 58;
    }
    if (next != 58)
      throw std::logic_error("Uniform LBP bins");
    return out;
  }();
  return table;
}
inline Rich describe_rich(image::Gray patch, ColorImage rgb, bool flip = false,
                          float brightness = 1) {
  if (patch.width != 64 || patch.height != 64 || rgb.width != 64 ||
      rgb.height != 64)
    throw std::runtime_error("Rich patch shape");
  if (flip)
    for (int y = 0; y < 64; ++y)
      for (int x = 0; x < 32; ++x) {
        std::swap(patch(y, x), patch(y, 63 - x));
        std::swap(rgb.pixels[y * 64 + x], rgb.pixels[y * 64 + 63 - x]);
      }
  if (brightness != 1)
    for (int i = 0; i < 4096; ++i) {
      patch.pixels[i] = std::clamp(patch.pixels[i] * brightness, 0.f, 255.f);
      for (auto &c : rgb.pixels[i])
        c = std::uint8_t(std::clamp(std::lround(c * brightness), 0L, 255L));
    }
  Rich out{};
  auto old = describe(patch),
       spatial =
           HogGrid<HeadLayout, default_fast_angle, true>(patch).window(0, 0);
  for (int i = 0; i < hog_dim; ++i) {
    out[i] = old[i] / 7;
    out[hog_dim + i] = spatial[i] / 7;
  }
  std::array<float, color_dim> colors{};
  std::array<float, lbp_dim> textures{};
  for (int y = 0; y < 64; ++y)
    for (int x = 0; x < 64; ++x) {
      int cell = (y / 32) * 2 + x / 32;
      const auto p = rgb.pixels[y * 64 + x];
      float r = p[0] / 255.f, g = p[1] / 255.f, b = p[2] / 255.f,
            hi = std::max({r, g, b}), lo = std::min({r, g, b}), delta = hi - lo,
            s = hi > 0 ? delta / hi : 0, h = 0;
      if (delta > 1e-7f) {
        if (hi == r)
          h = (g - b) / delta;
        else if (hi == g)
          h = (b - r) / delta + 2;
        else
          h = (r - g) / delta + 4;
        h /= 6;
        if (h < 0)
          h += 1;
      }
      colors[cell * 16 + std::min(7, int(h * 8))] += s;
      colors[cell * 16 + 8 + std::min(3, int(s * 4))] += 1;
      colors[cell * 16 + 12 + std::min(3, int(hi * 4))] += 1;
      if (y > 0 && x > 0 && y < 63 && x < 63) {
        int pattern = 0, k = 0;
        for (auto [dx, dy] : std::array<std::pair<int, int>, 8>{{{-1, -1},
                                                                 {0, -1},
                                                                 {1, -1},
                                                                 {1, 0},
                                                                 {1, 1},
                                                                 {0, 1},
                                                                 {-1, 1},
                                                                 {-1, 0}}}) {
          pattern |= (patch(y + dy, x + dx) >= patch(y, x)) << k;
          ++k;
        }
        ++textures[cell * 59 + uniform_lbp()[pattern]];
      }
    }
  for (int cell = 0; cell < 4; ++cell) {
    for (auto [start, count] :
         std::array<std::pair<int, int>, 3>{{{0, 8}, {8, 4}, {12, 4}}}) {
      float sum = 1e-12f;
      for (int j = 0; j < count; ++j)
        sum += colors[cell * 16 + start + j];
      for (int j = 0; j < count; ++j)
        out[2 * hog_dim + cell * 16 + start + j] =
            .5f * std::sqrt(colors[cell * 16 + start + j] / sum) /
            std::sqrt(12.f);
    }
    float sum = 1e-12f;
    for (int j = 0; j < 59; ++j)
      sum += textures[cell * 59 + j];
    for (int j = 0; j < 59; ++j)
      out[2 * hog_dim + color_dim + cell * 59 + j] =
          .25f * std::sqrt(textures[cell * 59 + j] / sum);
  }
  return out;
}
inline Rich rich_feature(const image::Gray &gray, const ColorImage &rgb,
                         Box box, bool flip = false, float brightness = 1) {
  return describe_rich(
      image::crop_resize(gray, box.x, box.y, box.w, box.h, 64, 64),
      color_patch(rgb, box, 64, 64, gray.width, gray.height), flip, brightness);
}
inline float extent(Box b) { return std::max(b.w, b.h); }
struct CandidateSet {
  std::vector<Box> heads, bikes;
  std::vector<char> fine;
  std::size_t coarse_count{};
};
inline std::vector<Box> small_regions(const ColorImage &im, int target_width,
                                      int target_height) {
  int w = im.width, h = im.height, n = w * h;
  std::vector<RegionProposer::Edge> edges;
  edges.reserve(std::size_t(n) * 4);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      for (auto [dx, dy] : std::array<std::pair<int, int>, 4>{
               {{1, 0}, {0, 1}, {1, 1}, {-1, 1}}}) {
        int xx = x + dx, yy = y + dy;
        if (xx < 0 || xx >= w || yy >= h)
          continue;
        int a = y * w + x, b = yy * w + xx;
        float distance = 0;
        for (int c = 0; c < 3; ++c) {
          float d = float(im.pixels[a][c]) - im.pixels[b][c];
          distance += d * d;
        }
        edges.push_back({a, b, std::sqrt(distance)});
      }
  std::stable_sort(edges.begin(), edges.end(),
                   [](auto a, auto b) { return a.weight < b.weight; });
  RegionProposer::UnionFind uf(n);
  for (auto e : edges) {
    int a = uf.root(e.a), b = uf.root(e.b);
    if (a != b && e.weight <= std::min(uf.internal[a] + 100.f / uf.size[a],
                                       uf.internal[b] + 100.f / uf.size[b]))
      uf.join(a, b, e.weight);
  }
  for (auto e : edges) {
    int a = uf.root(e.a), b = uf.root(e.b);
    if (a != b && (uf.size[a] < 8 || uf.size[b] < 8))
      uf.join(a, b, e.weight);
  }
  struct Bounds {
    int x0, y0, x1, y1;
  };
  std::vector<Bounds> bounds(n, {w, h, 0, 0});
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      auto &b = bounds[uf.root(y * w + x)];
      b.x0 = std::min(b.x0, x);
      b.y0 = std::min(b.y0, y);
      b.x1 = std::max(b.x1, x + 1);
      b.y1 = std::max(b.y1, y + 1);
    }
  std::set<std::array<int, 4>> unique;
  auto add = [&](Bounds b) {
    for (float padding : {0.f, .15f}) {
      int px = int((b.x1 - b.x0) * padding), py = int((b.y1 - b.y0) * padding);
      int x0 = std::max(0, b.x0 - px), y0 = std::max(0, b.y0 - py),
          x1 = std::min(w, b.x1 + px), y1 = std::min(h, b.y1 + py);
      float bw = float(x1 - x0) * target_width / w,
            bh = float(y1 - y0) * target_height / h;
      if (bw >= 6 && bh >= 8 && std::max(bw, bh) <= 96 && bw / bh >= .25f &&
          bw / bh <= 1.8f)
        unique.insert({x0, y0, x1, y1});
    }
  };
  for (int i = 0; i < n; ++i)
    if (uf.root(i) == i)
      add(bounds[i]);
  std::set<std::pair<int, int>> adjacent;
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      for (auto [dx, dy] : std::array<std::pair<int, int>, 2>{{{1, 0}, {0, 1}}})
        if (x + dx < w && y + dy < h) {
          int a = uf.root(y * w + x), b = uf.root((y + dy) * w + x + dx);
          if (a != b)
            adjacent.emplace(std::min(a, b), std::max(a, b));
        }
  for (auto [a, b] : adjacent) {
    auto x = bounds[a], y = bounds[b];
    add({std::min(x.x0, y.x0), std::min(x.y0, y.y0), std::max(x.x1, y.x1),
         std::max(x.y1, y.y1)});
  }
  std::vector<Box> out;
  out.reserve(unique.size());
  for (auto [x0, y0, x1, y1] : unique)
    out.push_back({float(x0) * target_width / w, float(y0) * target_height / h,
                   float(x1 - x0) * target_width / w,
                   float(y1 - y0) * target_height / h});
  return out;
}
inline CandidateSet propose(const ColorImage &full, int width, int height,
                            bool high_resolution = true) {
  float scale = std::min(1.f, 320.f / std::max(full.width, full.height));
  auto coarse = resize_color(full, std::lround(full.width * scale),
                             std::lround(full.height * scale));
  RegionProposer proposer;
  proposer.max_aspect = 3;
  auto all = proposer(coarse, width, height);
  CandidateSet result;
  for (auto b : all) {
    if (b.w / b.h <= 1.8f)
      result.heads.push_back(b);
    if (b.w >= 32 && b.h >= 32 && extent(b) >= 64)
      result.bikes.push_back(b);
  }
  std::set<std::array<float, 4>> coarse_keys;
  for (auto b : result.heads)
    coarse_keys.insert({b.x, b.y, b.w, b.h});
  result.coarse_count = result.heads.size();
  if (high_resolution) {
    auto extra = small_regions(full, width, height);
    result.heads.insert(result.heads.end(), extra.begin(), extra.end());
  }
  auto less = [](Box a, Box b) {
    return std::tie(a.x, a.y, a.w, a.h) < std::tie(b.x, b.y, b.w, b.h);
  };
  std::sort(result.heads.begin(), result.heads.end(), less);
  result.heads.erase(std::unique(result.heads.begin(), result.heads.end(),
                                 [](Box a, Box b) {
                                   return a.x == b.x && a.y == b.y &&
                                          a.w == b.w && a.h == b.h;
                                 }),
                     result.heads.end());
  for (auto b : result.heads)
    result.fine.push_back(!coarse_keys.contains({b.x, b.y, b.w, b.h}));
  return result;
}
inline bool rider_support(Box head, Box bike) {
  float cx = head.x + head.w / 2, cy = head.y + head.h / 2;
  return cx >= bike.x - .3f * bike.w && cx <= bike.x + 1.3f * bike.w &&
         cy >= bike.y - .9f * bike.h && cy <= bike.y + .4f * bike.h;
}
} // namespace helmet::enhanced
