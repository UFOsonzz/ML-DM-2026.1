#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>

#include "model.hpp"
#include "tensor.hpp"

namespace yolo {

/**
 * Numerically stable sigmoid: sigma(z) = 1 / (1 + exp(-z)).
 */
inline float sigmoid(float z) {
    if (z >= 0.0f) {
        const float ez = std::exp(-z);
        return 1.0f / (1.0f + ez);
    }
    const float ez = std::exp(z);
    return ez / (1.0f + ez);
}

/**
 * Numerically stable binary cross-entropy with logits:
 * BCE(z, t) = max(z, 0) - z * t + log(1 + exp(-|z|)).
 */
inline float bce_with_logits(float z, float target) {
    return std::max(z, 0.0f) - z * target + std::log1p(std::exp(-std::abs(z)));
}

/**
 * Compute IoU between two boxes parameterized as (cx, cy, w, h).
 */
inline float box_iou_cxcywh(float cx1, float cy1, float w1, float h1,
                            float cx2, float cy2, float w2, float h2) {
    const float x1_min = cx1 - 0.5f * w1, y1_min = cy1 - 0.5f * h1;
    const float x1_max = cx1 + 0.5f * w1, y1_max = cy1 + 0.5f * h1;
    const float x2_min = cx2 - 0.5f * w2, y2_min = cy2 - 0.5f * h2;
    const float x2_max = cx2 + 0.5f * w2, y2_max = cy2 + 0.5f * h2;

    const float inter_w = std::max(0.0f, std::min(x1_max, x2_max) - std::max(x1_min, x2_min));
    const float inter_h = std::max(0.0f, std::min(y1_max, y2_max) - std::max(y1_min, y2_min));
    const float inter_area = inter_w * inter_h;
    const float union_area = w1 * h1 + w2 * h2 - inter_area;
    return union_area > 1e-7f ? (inter_area / union_area) : 0.0f;
}

/**
 * Breakdown of the four YOLO loss components for convergence tracking.
 */
struct LossBreakdown {
    float total = 0.0f;
    float coord = 0.0f;
    float obj = 0.0f;
    float noobj = 0.0f;
    float cls = 0.0f;
};

/**
 * Grid-based YOLO loss with analytical gradients written directly into pred.grad.
 */
class YoloLoss {
public:
    explicit YoloLoss(YoloConfig cfg = {}, float lambda_coord = 5.0f, float lambda_noobj = 0.5f)
        : cfg_(cfg), lambda_coord_(lambda_coord), lambda_noobj_(lambda_noobj) {}

    LossBreakdown forward_and_backward(Tensor& pred, const Tensor& target) const {
        const int S = cfg_.grid_size;
        const int B = cfg_.num_boxes;
        const int C = cfg_.num_classes;
        assert(pred.c == cfg_.out_channels() && pred.h == S && pred.w == S);
        assert(target.n == pred.n && target.c == 5 + C && target.h == S && target.w == S);
        assert(pred.n > 0);

        pred.zero_grad();
        LossBreakdown loss;
        const float inv_n = 1.0f / static_cast<float>(pred.n);
        const float inv_s = 1.0f / static_cast<float>(S);
        constexpr float kSqrtEps = 1e-6f;

        for (int ni = 0; ni < pred.n; ++ni) {
            for (int row = 0; row < S; ++row) {
                for (int col = 0; col < S; ++col) {
                    const float has_obj = target.at(ni, 4, row, col);

                    if (has_obj > 0.5f) {
                        const float tx = target.at(ni, 0, row, col);
                        const float ty = target.at(ni, 1, row, col);
                        const float tw = target.at(ni, 2, row, col);
                        const float th = target.at(ni, 3, row, col);

                        const float gt_cx = (static_cast<float>(col) + tx) * inv_s;
                        const float gt_cy = (static_cast<float>(row) + ty) * inv_s;

                        // Pick the responsible box with highest IoU against ground truth.
                        int best_b = 0;
                        float best_iou = -1.0f;
                        for (int b = 0; b < B; ++b) {
                            const int base = b * 5;
                            const float px = sigmoid(pred.at(ni, base + 0, row, col));
                            const float py = sigmoid(pred.at(ni, base + 1, row, col));
                            const float pw = sigmoid(pred.at(ni, base + 2, row, col));
                            const float ph = sigmoid(pred.at(ni, base + 3, row, col));

                            const float p_cx = (static_cast<float>(col) + px) * inv_s;
                            const float p_cy = (static_cast<float>(row) + py) * inv_s;
                            const float iou = box_iou_cxcywh(p_cx, p_cy, pw, ph, gt_cx, gt_cy, tw, th);
                            if (iou > best_iou) {
                                best_iou = iou;
                                best_b = b;
                            }
                        }

                        // Localization loss + gradient on responsible box.
                        const int best_base = best_b * 5;
                        const float px = sigmoid(pred.at(ni, best_base + 0, row, col));
                        const float py = sigmoid(pred.at(ni, best_base + 1, row, col));
                        const float pw = sigmoid(pred.at(ni, best_base + 2, row, col));
                        const float ph = sigmoid(pred.at(ni, best_base + 3, row, col));

                        const float sw = std::sqrt(pw + kSqrtEps);
                        const float sh = std::sqrt(ph + kSqrtEps);
                        const float stw = std::sqrt(tw + kSqrtEps);
                        const float sth = std::sqrt(th + kSqrtEps);

                        const float dx = px - tx;
                        const float dy = py - ty;
                        const float dsw = sw - stw;
                        const float dsh = sh - sth;

                        loss.coord += lambda_coord_ * (dx * dx + dy * dy + dsw * dsw + dsh * dsh);

                        const float coord_scale = lambda_coord_ * inv_n;
                        pred.grad_at(ni, best_base + 0, row, col) = 2.0f * coord_scale * dx * px * (1.0f - px);
                        pred.grad_at(ni, best_base + 1, row, col) = 2.0f * coord_scale * dy * py * (1.0f - py);
                        pred.grad_at(ni, best_base + 2, row, col) = coord_scale * (dsw / sw) * pw * (1.0f - pw);
                        pred.grad_at(ni, best_base + 3, row, col) = coord_scale * (dsh / sh) * ph * (1.0f - ph);

                        // Objectness loss for responsible box, no-obj penalty for the rest.
                        for (int b = 0; b < B; ++b) {
                            const int c_ch = b * 5 + 4;
                            const float zc = pred.at(ni, c_ch, row, col);
                            const float sc = sigmoid(zc);
                            if (b == best_b) {
                                loss.obj += bce_with_logits(zc, 1.0f);
                                pred.grad_at(ni, c_ch, row, col) = inv_n * (sc - 1.0f);
                            } else {
                                loss.noobj += lambda_noobj_ * bce_with_logits(zc, 0.0f);
                                pred.grad_at(ni, c_ch, row, col) = lambda_noobj_ * inv_n * sc;
                            }
                        }

                        // Classification loss for all classes.
                        const int cls_base = B * 5;
                        for (int k = 0; k < C; ++k) {
                            const float zp = pred.at(ni, cls_base + k, row, col);
                            const float tk = target.at(ni, 5 + k, row, col);
                            loss.cls += bce_with_logits(zp, tk);
                            pred.grad_at(ni, cls_base + k, row, col) = inv_n * (sigmoid(zp) - tk);
                        }
                    } else {
                        // Background cell: only penalize confidence across all predicted boxes.
                        for (int b = 0; b < B; ++b) {
                            const int c_ch = b * 5 + 4;
                            const float zc = pred.at(ni, c_ch, row, col);
                            loss.noobj += lambda_noobj_ * bce_with_logits(zc, 0.0f);
                            pred.grad_at(ni, c_ch, row, col) = lambda_noobj_ * inv_n * sigmoid(zc);
                        }
                    }
                }
            }
        }

        loss.coord *= inv_n;
        loss.obj *= inv_n;
        loss.noobj *= inv_n;
        loss.cls *= inv_n;
        loss.total = loss.coord + loss.obj + loss.noobj + loss.cls;
        return loss;
    }

    [[nodiscard]] const YoloConfig& config() const { return cfg_; }
    [[nodiscard]] float lambda_coord() const { return lambda_coord_; }
    [[nodiscard]] float lambda_noobj() const { return lambda_noobj_; }

private:
    YoloConfig cfg_;
    float lambda_coord_ = 5.0f;
    float lambda_noobj_ = 0.5f;
};

}  // namespace yolo
