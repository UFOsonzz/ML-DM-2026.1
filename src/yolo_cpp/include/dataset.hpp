#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "model.hpp"
#include "stb_image.h"
#include "tensor.hpp"
#include "thread_pool.hpp"

namespace yolo {

/**
 * Single dataset item pairing an image file path with its ground-truth boxes.
 */
struct Sample {
    std::string image_path;
    std::vector<GroundTruthBox> boxes;
};

/**
 * Load an RGB image via stb_image, bilinearly resize to dst_size x dst_size,
 * apply optional horizontal flip and brightness scaling, normalize to [0, 1],
 * and write directly in CHW layout into out_chw.
 */
inline bool load_image_nchw(const std::string& path, int dst_size, float* out_chw,
                            bool flip_h = false, float brightness = 1.0f,
                            int* orig_w = nullptr, int* orig_h = nullptr) {
    int src_w = 0, src_h = 0, src_c = 0;
    unsigned char* raw = stbi_load(path.c_str(), &src_w, &src_h, &src_c, 3);
    if (!raw || src_w <= 0 || src_h <= 0) {
        if (raw) {
            stbi_image_free(raw);
        }
        return false;
    }
    if (orig_w) *orig_w = src_w;
    if (orig_h) *orig_h = src_h;

    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_size);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_size);
    const float norm_scale = brightness / 255.0f;
    const std::size_t plane_stride = static_cast<std::size_t>(dst_size) * dst_size;

    for (int dy = 0; dy < dst_size; ++dy) {
        const float sy = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f;
        const int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, src_h - 1);
        const int y1 = std::min(y0 + 1, src_h - 1);
        const float fy = std::clamp(sy - static_cast<float>(y0), 0.0f, 1.0f);
        const float wy0 = 1.0f - fy;

        for (int dx = 0; dx < dst_size; ++dx) {
            const int src_dx = flip_h ? (dst_size - 1 - dx) : dx;
            const float sx = (static_cast<float>(src_dx) + 0.5f) * scale_x - 0.5f;
            const int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, src_w - 1);
            const int x1 = std::min(x0 + 1, src_w - 1);
            const float fx = std::clamp(sx - static_cast<float>(x0), 0.0f, 1.0f);
            const float wx0 = 1.0f - fx;

            const unsigned char* p00 = raw + (static_cast<std::size_t>(y0) * src_w + x0) * 3;
            const unsigned char* p01 = raw + (static_cast<std::size_t>(y0) * src_w + x1) * 3;
            const unsigned char* p10 = raw + (static_cast<std::size_t>(y1) * src_w + x0) * 3;
            const unsigned char* p11 = raw + (static_cast<std::size_t>(y1) * src_w + x1) * 3;

            const std::size_t hw_idx = static_cast<std::size_t>(dy) * dst_size + dx;
            for (int c = 0; c < 3; ++c) {
                const float top = wx0 * static_cast<float>(p00[c]) + fx * static_cast<float>(p01[c]);
                const float bot = wx0 * static_cast<float>(p10[c]) + fx * static_cast<float>(p11[c]);
                const float val = (wy0 * top + fy * bot) * norm_scale;
                out_chw[static_cast<std::size_t>(c) * plane_stride + hw_idx] = std::clamp(val, 0.0f, 1.0f);
            }
        }
    }

    stbi_image_free(raw);
    return true;
}

/**
 * Bilinearly resample a loaded image into normalized canvas rect [map_x1, map_y1, map_x2, map_y2]
 * within pixel window [win_x0, win_x1) x [win_y0, win_y1) with flip and RGB photometric jitter.
 */
inline bool blit_image_affine(const std::string& path, int dst_size, float* dst_chw,
                              int win_x0, int win_y0, int win_x1, int win_y1,
                              float map_x1, float map_y1, float map_x2, float map_y2,
                              bool flip_h, const std::array<float, 3>& rgb_gain, float contrast) {
    int src_w = 0, src_h = 0, src_c = 0;
    unsigned char* raw = stbi_load(path.c_str(), &src_w, &src_h, &src_c, 3);
    if (!raw || src_w <= 0 || src_h <= 0) {
        if (raw) stbi_image_free(raw);
        return false;
    }

    const float map_w = std::max(map_x2 - map_x1, 1e-6f);
    const float map_h = std::max(map_y2 - map_y1, 1e-6f);
    const float inv_dst = 1.0f / static_cast<float>(dst_size);
    const std::size_t plane_stride = static_cast<std::size_t>(dst_size) * dst_size;

    for (int dy = win_y0; dy < win_y1; ++dy) {
        const float v_norm = ((static_cast<float>(dy) + 0.5f) * inv_dst - map_y1) / map_h;
        if (v_norm < 0.0f || v_norm >= 1.0f) continue;

        const float sy = v_norm * static_cast<float>(src_h) - 0.5f;
        const int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, src_h - 1);
        const int y1 = std::min(y0 + 1, src_h - 1);
        const float fy = std::clamp(sy - static_cast<float>(y0), 0.0f, 1.0f);
        const float wy0 = 1.0f - fy;

        for (int dx = win_x0; dx < win_x1; ++dx) {
            float u_norm = ((static_cast<float>(dx) + 0.5f) * inv_dst - map_x1) / map_w;
            if (u_norm < 0.0f || u_norm >= 1.0f) continue;
            if (flip_h) u_norm = 1.0f - u_norm;

            const float sx = u_norm * static_cast<float>(src_w) - 0.5f;
            const int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, src_w - 1);
            const int x1 = std::min(x0 + 1, src_w - 1);
            const float fx = std::clamp(sx - static_cast<float>(x0), 0.0f, 1.0f);
            const float wx0 = 1.0f - fx;

            const unsigned char* p00 = raw + (static_cast<std::size_t>(y0) * src_w + x0) * 3;
            const unsigned char* p01 = raw + (static_cast<std::size_t>(y0) * src_w + x1) * 3;
            const unsigned char* p10 = raw + (static_cast<std::size_t>(y1) * src_w + x0) * 3;
            const unsigned char* p11 = raw + (static_cast<std::size_t>(y1) * src_w + x1) * 3;

            const std::size_t hw_idx = static_cast<std::size_t>(dy) * dst_size + dx;
            for (int c = 0; c < 3; ++c) {
                const float top = wx0 * static_cast<float>(p00[c]) + fx * static_cast<float>(p01[c]);
                const float bot = wx0 * static_cast<float>(p10[c]) + fx * static_cast<float>(p11[c]);
                const float raw_val = ((wy0 * top + fy * bot) / 255.0f) * rgb_gain[c];
                const float val = (raw_val - 0.5f) * contrast + 0.5f;
                dst_chw[static_cast<std::size_t>(c) * plane_stride + hw_idx] = std::clamp(val, 0.0f, 1.0f);
            }
        }
    }

    stbi_image_free(raw);
    return true;
}

/**
 * Map a sample's GT boxes into a target normalized rect and clip to [clip_x1, clip_y1, clip_x2, clip_y2].
 */
inline void transform_boxes_to_canvas(const std::vector<GroundTruthBox>& src_boxes, bool flip_h,
                                      float map_x1, float map_y1, float map_x2, float map_y2,
                                      float clip_x1, float clip_y1, float clip_x2, float clip_y2,
                                      std::vector<GroundTruthBox>& out_boxes) {
    const float map_w = map_x2 - map_x1;
    const float map_h = map_y2 - map_y1;
    for (const GroundTruthBox& b : src_boxes) {
        const float cx = flip_h ? (1.0f - b.cx) : b.cx;
        const float cy = b.cy;
        const float bx1 = map_x1 + (cx - 0.5f * b.w) * map_w;
        const float bx2 = map_x1 + (cx + 0.5f * b.w) * map_w;
        const float by1 = map_y1 + (cy - 0.5f * b.h) * map_h;
        const float by2 = map_y1 + (cy + 0.5f * b.h) * map_h;

        const float cx1 = std::clamp(bx1, clip_x1, clip_x2);
        const float cx2 = std::clamp(bx2, clip_x1, clip_x2);
        const float cy1 = std::clamp(by1, clip_y1, clip_y2);
        const float cy2 = std::clamp(by2, clip_y1, clip_y2);

        const float nw = cx2 - cx1;
        const float nh = cy2 - cy1;
        const float orig_scaled_area = std::max(1e-7f, (b.w * map_w) * (b.h * map_h));
        if (nw >= 0.005f && nh >= 0.005f && (nw * nh) >= 0.15f * orig_scaled_area) {
            out_boxes.push_back(GroundTruthBox{b.cls, 0.5f * (cx1 + cx2), 0.5f * (cy1 + cy2), nw, nh});
        }
    }
}

/**
 * Loads YOLO image/label splits from data/processed/ and prepares augmented batches.
 */
class HelmetDataset {
public:
    explicit HelmetDataset(YoloConfig cfg = {}) : cfg_(cfg) {}

    bool load_split(const std::string& processed_root, const std::string& split) {
        namespace fs = std::filesystem;
        samples_.clear();

        const fs::path root(processed_root);
        const fs::path img_dir = root / "images" / split;
        const fs::path lbl_dir = root / "labels" / split;
        if (!fs::exists(img_dir) || !fs::is_directory(img_dir)) {
            return false;
        }

        std::vector<fs::path> image_paths;
        for (const auto& entry : fs::directory_iterator(img_dir)) {
            if (!entry.is_regular_file()) continue;
            std::string ext = entry.path().extension().string();
            for (char& ch : ext) {
                ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            }
            if (ext == ".jpg" || ext == ".jpeg" || ext == ".png") {
                image_paths.push_back(entry.path());
            }
        }
        std::sort(image_paths.begin(), image_paths.end());

        samples_.reserve(image_paths.size());
        for (const fs::path& img_path : image_paths) {
            Sample sample;
            sample.image_path = img_path.string();

            const fs::path lbl_path = lbl_dir / (img_path.stem().string() + ".txt");
            if (fs::exists(lbl_path)) {
                std::ifstream ifs(lbl_path);
                std::string line;
                while (std::getline(ifs, line)) {
                    std::istringstream iss(line);
                    GroundTruthBox box;
                    if (iss >> box.cls >> box.cx >> box.cy >> box.w >> box.h) {
                        if (box.cls >= 0 && box.cls < cfg_.num_classes && box.w > 0.0f && box.h > 0.0f) {
                            box.cx = std::clamp(box.cx, 0.0f, 1.0f);
                            box.cy = std::clamp(box.cy, 0.0f, 1.0f);
                            box.w = std::clamp(box.w, 0.0f, 1.0f);
                            box.h = std::clamp(box.h, 0.0f, 1.0f);
                            sample.boxes.push_back(box);
                        }
                    }
                }
            }
            samples_.push_back(std::move(sample));
        }
        return !samples_.empty();
    }

    [[nodiscard]] std::size_t size() const { return samples_.size(); }
    [[nodiscard]] const std::vector<Sample>& samples() const { return samples_; }
    [[nodiscard]] const YoloConfig& config() const { return cfg_; }

    void get_batch(const std::vector<int>& indices, Tensor& x_batch,
                   std::vector<std::vector<GroundTruthBox>>& batch_gts,
                   bool augment = false, bool use_mosaic = false,
                   std::mt19937* rng = nullptr) const {
        const int batch_n = static_cast<int>(indices.size());
        const int img_size = cfg_.img_size;

        x_batch = Tensor(batch_n, 3, img_size, img_size);
        batch_gts.assign(static_cast<std::size_t>(batch_n), {});

        struct ItemAug {
            bool is_mosaic = false;
            std::array<int, 4> sample_idx{0, 0, 0, 0};
            std::array<bool, 4> flip_h{false, false, false, false};
            float xc = 0.5f, yc = 0.5f;
            float scale = 1.0f, tx = 0.0f, ty = 0.0f;
            std::array<float, 3> rgb_gain{1.0f, 1.0f, 1.0f};
            float contrast = 1.0f;
        };

        thread_local std::mt19937 fallback_rng(42);
        std::mt19937& gen = rng ? *rng : fallback_rng;
        std::uniform_real_distribution<float> uni01(0.0f, 1.0f);
        std::uniform_real_distribution<float> mosaic_c_dist(0.30f, 0.70f);
        std::uniform_real_distribution<float> scale_dist(0.70f, 1.30f);
        std::uniform_real_distribution<float> trans_dist(-0.15f, 0.15f);
        std::uniform_real_distribution<float> jitter_dist(0.85f, 1.15f);
        std::uniform_int_distribution<int> sample_dist(0, static_cast<int>(samples_.size()) - 1);

        // Pre-sample all random params sequentially for determinism across thread counts.
        std::vector<ItemAug> plans(static_cast<std::size_t>(batch_n));
        for (int ni = 0; ni < batch_n; ++ni) {
            ItemAug& plan = plans[ni];
            plan.sample_idx[0] = indices[ni];
            if (!augment) continue;

            plan.is_mosaic = use_mosaic && (samples_.size() >= 4) && (uni01(gen) < 0.5f);
            for (int q = 0; q < 4; ++q) {
                plan.flip_h[q] = (uni01(gen) < 0.5f);
                if (q > 0 && plan.is_mosaic) {
                    plan.sample_idx[q] = sample_dist(gen);
                }
            }
            if (plan.is_mosaic) {
                plan.xc = mosaic_c_dist(gen);
                plan.yc = mosaic_c_dist(gen);
            } else {
                plan.scale = scale_dist(gen);
                plan.tx = trans_dist(gen);
                plan.ty = trans_dist(gen);
            }
            for (int c = 0; c < 3; ++c) {
                plan.rgb_gain[c] = jitter_dist(gen);
            }
            plan.contrast = jitter_dist(gen);
        }

        const std::size_t img_stride = static_cast<std::size_t>(3) * img_size * img_size;
        constexpr float kPadVal = 114.0f / 255.0f;

        parallel_for(batch_n, [&](int ni) {
            const ItemAug& plan = plans[ni];
            float* dst_ptr = x_batch.data.data() + static_cast<std::size_t>(ni) * img_stride;

            if (!augment) {
                const Sample& s = samples_[plan.sample_idx[0]];
                if (!load_image_nchw(s.image_path, img_size, dst_ptr, false, 1.0f)) {
                    assert(false && "Failed to load image");
                    return;
                }
                batch_gts[ni] = s.boxes;
                return;
            }

            if (plan.is_mosaic) {
                const int xc_px = std::clamp(static_cast<int>(std::round(plan.xc * img_size)), 1, img_size - 1);
                const int yc_px = std::clamp(static_cast<int>(std::round(plan.yc * img_size)), 1, img_size - 1);
                const float xc_n = static_cast<float>(xc_px) / static_cast<float>(img_size);
                const float yc_n = static_cast<float>(yc_px) / static_cast<float>(img_size);

                const std::array<std::array<int, 4>, 4> wins{{
                    {0, 0, xc_px, yc_px},
                    {xc_px, 0, img_size, yc_px},
                    {0, yc_px, xc_px, img_size},
                    {xc_px, yc_px, img_size, img_size},
                }};
                const std::array<std::array<float, 4>, 4> rects{{
                    {0.0f, 0.0f, xc_n, yc_n},
                    {xc_n, 0.0f, 1.0f, yc_n},
                    {0.0f, yc_n, xc_n, 1.0f},
                    {xc_n, yc_n, 1.0f, 1.0f},
                }};

                for (int q = 0; q < 4; ++q) {
                    const Sample& sq = samples_[plan.sample_idx[q]];
                    blit_image_affine(sq.image_path, img_size, dst_ptr,
                                      wins[q][0], wins[q][1], wins[q][2], wins[q][3],
                                      rects[q][0], rects[q][1], rects[q][2], rects[q][3],
                                      plan.flip_h[q], plan.rgb_gain, plan.contrast);
                    transform_boxes_to_canvas(sq.boxes, plan.flip_h[q],
                                              rects[q][0], rects[q][1], rects[q][2], rects[q][3],
                                              rects[q][0], rects[q][1], rects[q][2], rects[q][3],
                                              batch_gts[ni]);
                }
            } else {
                std::fill_n(dst_ptr, img_stride, kPadVal);
                const float mx1 = 0.5f - 0.5f * plan.scale + plan.tx;
                const float my1 = 0.5f - 0.5f * plan.scale + plan.ty;
                const float mx2 = 0.5f + 0.5f * plan.scale + plan.tx;
                const float my2 = 0.5f + 0.5f * plan.scale + plan.ty;

                const Sample& s = samples_[plan.sample_idx[0]];
                blit_image_affine(s.image_path, img_size, dst_ptr,
                                  0, 0, img_size, img_size, mx1, my1, mx2, my2,
                                  plan.flip_h[0], plan.rgb_gain, plan.contrast);
                transform_boxes_to_canvas(s.boxes, plan.flip_h[0], mx1, my1, mx2, my2,
                                          0.0f, 0.0f, 1.0f, 1.0f, batch_gts[ni]);
            }
        });
    }

private:
    YoloConfig cfg_;
    std::vector<Sample> samples_;
};

}  // namespace yolo
