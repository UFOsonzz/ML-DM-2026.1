#pragma once

#include <algorithm>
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
 * Ground-truth bounding box parsed from a YOLO .txt label file (normalized [0, 1]).
 */
struct GroundTruthBox {
    int cls = 0;
    float cx = 0.0f;
    float cy = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
};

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
    if (orig_w) {
        *orig_w = src_w;
    }
    if (orig_h) {
        *orig_h = src_h;
    }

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
 * Loads YOLO image/label splits from data/processed/ and builds grid-encoded training batches.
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
            if (!entry.is_regular_file()) {
                continue;
            }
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

    void get_batch(const std::vector<int>& indices, Tensor& x_batch, Tensor& y_batch,
                   bool augment = false, std::mt19937* rng = nullptr) const {
        const int batch_n = static_cast<int>(indices.size());
        const int img_size = cfg_.img_size;
        const int S = cfg_.grid_size;
        const int C = cfg_.num_classes;

        x_batch = Tensor(batch_n, 3, img_size, img_size);
        y_batch = Tensor(batch_n, 5 + C, S, S);

        thread_local std::mt19937 fallback_rng(42);
        std::mt19937& gen = rng ? *rng : fallback_rng;
        std::uniform_real_distribution<float> uni01(0.0f, 1.0f);
        std::uniform_real_distribution<float> bright_dist(0.85f, 1.15f);

        // Pre-sample augmentation params sequentially for exact determinism across thread counts.
        std::vector<bool> flip_flags(static_cast<std::size_t>(batch_n), false);
        std::vector<float> brightness_vals(static_cast<std::size_t>(batch_n), 1.0f);
        if (augment) {
            for (int ni = 0; ni < batch_n; ++ni) {
                flip_flags[ni] = (uni01(gen) < 0.5f);
                brightness_vals[ni] = bright_dist(gen);
            }
        }

        const std::size_t img_stride = static_cast<std::size_t>(3) * img_size * img_size;
        parallel_for(batch_n, [&](int ni) {
            const int sample_idx = indices[ni];
            assert(sample_idx >= 0 && static_cast<std::size_t>(sample_idx) < samples_.size());
            const Sample& sample = samples_[sample_idx];

            const bool flip_h = flip_flags[ni];
            const float brightness = brightness_vals[ni];

            float* dst_ptr = x_batch.data.data() + static_cast<std::size_t>(ni) * img_stride;
            if (!load_image_nchw(sample.image_path, img_size, dst_ptr, flip_h, brightness)) {
                assert(false && "Failed to load image");
                return;
            }

            std::vector<float> best_area(static_cast<std::size_t>(S) * S, 0.0f);
            for (const GroundTruthBox& raw_box : sample.boxes) {
                const float cx = flip_h ? (1.0f - raw_box.cx) : raw_box.cx;
                const float cy = raw_box.cy;
                const float area = raw_box.w * raw_box.h;

                const int col = std::clamp(static_cast<int>(cx * S), 0, S - 1);
                const int row = std::clamp(static_cast<int>(cy * S), 0, S - 1);
                const std::size_t cell_idx = static_cast<std::size_t>(row) * S + col;

                // On cell collision, keep the larger box so prominent helmets aren't overwritten.
                if (y_batch.at(ni, 4, row, col) > 0.5f && area <= best_area[cell_idx]) {
                    continue;
                }
                best_area[cell_idx] = area;

                const float tx = std::clamp(cx * S - static_cast<float>(col), 0.0f, 0.9999f);
                const float ty = std::clamp(cy * S - static_cast<float>(row), 0.0f, 0.9999f);

                y_batch.at(ni, 0, row, col) = tx;
                y_batch.at(ni, 1, row, col) = ty;
                y_batch.at(ni, 2, row, col) = raw_box.w;
                y_batch.at(ni, 3, row, col) = raw_box.h;
                y_batch.at(ni, 4, row, col) = 1.0f;
                for (int k = 0; k < C; ++k) {
                    y_batch.at(ni, 5 + k, row, col) = (k == raw_box.cls) ? 1.0f : 0.0f;
                }
            }
        });
    }

private:
    YoloConfig cfg_;
    std::vector<Sample> samples_;
};

}  // namespace yolo
