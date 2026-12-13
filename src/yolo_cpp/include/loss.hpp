#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <vector>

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
 * Width-height aspect IoU for origin-aligned boxes (used for anchor matching).
 */
inline float shape_iou(float w1, float h1, float w2, float h2) {
    const float inter = std::min(w1, w2) * std::min(h1, h2);
    const float uni = w1 * h1 + w2 * h2 - inter;
    return uni > 1e-7f ? (inter / uni) : 0.0f;
}

/**
 * Compute Complete IoU (CIoU) loss = 1 - IoU + rho^2 / c^2 + alpha * v
 * along with exact analytical gradients wrt predicted (cx1, cy1, w1, h1).
 */
inline float ciou_loss_and_grad(float cx1, float cy1, float w1, float h1,
                                float cx2, float cy2, float w2, float h2,
                                float& dcx1, float& dcy1, float& dw1, float& dh1,
                                float* out_iou = nullptr) {
    constexpr float kEps = 1e-7f;
    constexpr float kFourOverPi2 = 4.0f / (3.14159265358979323846f * 3.14159265358979323846f);

    w1 = std::max(w1, 1e-6f);
    h1 = std::max(h1, 1e-6f);
    w2 = std::max(w2, 1e-6f);
    h2 = std::max(h2, 1e-6f);

    const float x1_min = cx1 - 0.5f * w1;
    const float x1_max = cx1 + 0.5f * w1;
    const float y1_min = cy1 - 0.5f * h1;
    const float y1_max = cy1 + 0.5f * h1;

    const float x2_min = cx2 - 0.5f * w2;
    const float x2_max = cx2 + 0.5f * w2;
    const float y2_min = cy2 - 0.5f * h2;
    const float y2_max = cy2 + 0.5f * h2;

    const float ix_min = std::max(x1_min, x2_min);
    const float ix_max = std::min(x1_max, x2_max);
    const float iy_min = std::max(y1_min, y2_min);
    const float iy_max = std::min(y1_max, y2_max);

    const float iw = std::max(0.0f, ix_max - ix_min);
    const float ih = std::max(0.0f, iy_max - iy_min);
    const float inter = iw * ih;
    const float union_area = w1 * h1 + w2 * h2 - inter + kEps;
    const float iou = inter / union_area;
    if (out_iou) {
        *out_iou = iou;
    }

    float d_inter_dcx1 = 0.0f, d_inter_dcy1 = 0.0f, d_inter_dw1 = 0.0f, d_inter_dh1 = 0.0f;
    if (iw > 0.0f && ih > 0.0f) {
        const float dx_min = (x1_min > x2_min) ? -ih : 0.0f;
        const float dx_max = (x1_max < x2_max) ? ih : 0.0f;
        const float dy_min = (y1_min > y2_min) ? -iw : 0.0f;
        const float dy_max = (y1_max < y2_max) ? iw : 0.0f;

        d_inter_dcx1 = dx_min + dx_max;
        d_inter_dw1 = 0.5f * (dx_max - dx_min);
        d_inter_dcy1 = dy_min + dy_max;
        d_inter_dh1 = 0.5f * (dy_max - dy_min);
    }

    const float inv_u2 = 1.0f / (union_area * union_area);
    const float d_iou_dcx1 = (d_inter_dcx1 * union_area + inter * d_inter_dcx1) * inv_u2;
    const float d_iou_dcy1 = (d_inter_dcy1 * union_area + inter * d_inter_dcy1) * inv_u2;
    const float d_iou_dw1 = (d_inter_dw1 * union_area - inter * (h1 - d_inter_dw1)) * inv_u2;
    const float d_iou_dh1 = (d_inter_dh1 * union_area - inter * (w1 - d_inter_dh1)) * inv_u2;

    // Enclosing box diagonal c^2 and center distance rho^2.
    const float cw = std::max(x1_max, x2_max) - std::min(x1_min, x2_min);
    const float ch = std::max(y1_max, y2_max) - std::min(y1_min, y2_min);
    const float c2 = cw * cw + ch * ch + kEps;
    const float dx = cx1 - cx2;
    const float dy = cy1 - cy2;
    const float rho2 = dx * dx + dy * dy;
    const float d_term = rho2 / c2;

    const float dcw_xmin = (x1_min < x2_min) ? -1.0f : 0.0f;
    const float dcw_xmax = (x1_max > x2_max) ? 1.0f : 0.0f;
    const float dch_ymin = (y1_min < y2_min) ? -1.0f : 0.0f;
    const float dch_ymax = (y1_max > y2_max) ? 1.0f : 0.0f;

    const float dc2_dcx1 = 2.0f * cw * (dcw_xmin + dcw_xmax);
    const float dc2_dw1 = cw * (dcw_xmax - dcw_xmin);
    const float dc2_dcy1 = 2.0f * ch * (dch_ymin + dch_ymax);
    const float dc2_dh1 = ch * (dch_ymax - dch_ymin);

    const float inv_c2_2 = 1.0f / (c2 * c2);
    const float d_dist_dcx1 = (2.0f * dx * c2 - rho2 * dc2_dcx1) * inv_c2_2;
    const float d_dist_dcy1 = (2.0f * dy * c2 - rho2 * dc2_dcy1) * inv_c2_2;
    const float d_dist_dw1 = (-rho2 * dc2_dw1) * inv_c2_2;
    const float d_dist_dh1 = (-rho2 * dc2_dh1) * inv_c2_2;

    // Aspect ratio penalty alpha * v.
    const float diff_v = std::atan(w2 / (h2 + kEps)) - std::atan(w1 / (h1 + kEps));
    const float v = kFourOverPi2 * diff_v * diff_v;
    const float denom_alpha = (1.0f - iou) + v + kEps;
    const float alpha = v / denom_alpha;

    const float inv_wh2 = 1.0f / (w1 * w1 + h1 * h1 + kEps);
    const float dv_dw1 = -2.0f * kFourOverPi2 * diff_v * (h1 * inv_wh2);
    const float dv_dh1 = 2.0f * kFourOverPi2 * diff_v * (w1 * inv_wh2);

    const float d_loss_diou = -1.0f + alpha * alpha;
    const float d_loss_dv = alpha * (2.0f - alpha);

    dcx1 = d_loss_diou * d_iou_dcx1 + d_dist_dcx1;
    dcy1 = d_loss_diou * d_iou_dcy1 + d_dist_dcy1;
    dw1 = d_loss_diou * d_iou_dw1 + d_dist_dw1 + d_loss_dv * dv_dw1;
    dh1 = d_loss_diou * d_iou_dh1 + d_dist_dh1 + d_loss_dv * dv_dh1;

    return 1.0f - iou + d_term + alpha * v;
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
    double total_exact = 0.0;
};

/**
 * Multi-scale anchor-based YOLO loss with CIoU box regression, IoU-aware objectness,
 * and class label smoothing. Writes analytical gradients directly into preds[s].grad.
 */
class YoloLoss {
public:
    explicit YoloLoss(YoloConfig cfg = {}, float lambda_box = 3.0f, float lambda_obj = 20.0f,
                      float lambda_cls = 1.0f, float anchor_t = 4.0f,
                      float label_smooth = 0.05f, bool iou_aware_obj = true)
        : cfg_(cfg), lambda_box_(lambda_box), lambda_obj_(lambda_obj),
          lambda_cls_(lambda_cls), anchor_t_(anchor_t),
          label_smooth_(label_smooth), iou_aware_obj_(iou_aware_obj) {}

    LossBreakdown forward_and_backward(std::array<Tensor, 3>& preds,
                                       const std::vector<std::vector<GroundTruthBox>>& batch_gts) const {
        const int N = preds[0].n;
        const int A = cfg_.num_anchors;
        const int C = cfg_.num_classes;
        const int slot_stride = 5 + C;
        assert(N > 0 && static_cast<int>(batch_gts.size()) == N);

        struct SlotTarget {
            bool active = false;
            float match_iou = -1.0f;
            GroundTruthBox gt{};
        };

        std::array<std::vector<SlotTarget>, 3> targets;
        std::array<int, 3> grid_sizes{};
        for (int s = 0; s < YoloConfig::kNumScales; ++s) {
            const int S = cfg_.grid_size(s);
            grid_sizes[s] = S;
            assert(preds[s].n == N && preds[s].c == cfg_.out_channels() && preds[s].h == S && preds[s].w == S);
            preds[s].zero_grad();
            targets[s].resize(static_cast<std::size_t>(N) * A * S * S);
        }

        // Assign each GT box to all anchors within aspect ratio threshold anchor_t_.
        for (int ni = 0; ni < N; ++ni) {
            for (const GroundTruthBox& gt : batch_gts[ni]) {
                if (gt.w <= 0.0f || gt.h <= 0.0f || gt.cls < 0 || gt.cls >= C) {
                    continue;
                }
                std::vector<std::pair<int, int>> matched;
                int best_s = 0, best_a = 0;
                float best_shape = -1.0f;

                for (int s = 0; s < YoloConfig::kNumScales; ++s) {
                    for (int a = 0; a < A; ++a) {
                        const float aw = cfg_.anchors[s][a].first;
                        const float ah = cfg_.anchors[s][a].second;
                        const float siou = shape_iou(gt.w, gt.h, aw, ah);
                        if (siou > best_shape) {
                            best_shape = siou;
                            best_s = s;
                            best_a = a;
                        }
                        const float rw = std::max(gt.w / std::max(aw, 1e-6f), aw / std::max(gt.w, 1e-6f));
                        const float rh = std::max(gt.h / std::max(ah, 1e-6f), ah / std::max(gt.h, 1e-6f));
                        if (rw < anchor_t_ && rh < anchor_t_) {
                            matched.emplace_back(s, a);
                        }
                    }
                }
                if (matched.empty()) {
                    matched.emplace_back(best_s, best_a);
                }

                for (const auto& [s, a] : matched) {
                    const int S = grid_sizes[s];
                    const int col = std::clamp(static_cast<int>(gt.cx * S), 0, S - 1);
                    const int row = std::clamp(static_cast<int>(gt.cy * S), 0, S - 1);
                    const float siou = shape_iou(gt.w, gt.h, cfg_.anchors[s][a].first, cfg_.anchors[s][a].second);
                    const std::size_t idx =
                        ((static_cast<std::size_t>(ni) * A + a) * S + row) * S + col;
                    if (!targets[s][idx].active || siou > targets[s][idx].match_iou) {
                        targets[s][idx] = SlotTarget{true, siou, gt};
                    }
                }
            }
        }

        int total_pos = 0;
        for (int s = 0; s < YoloConfig::kNumScales; ++s) {
            for (const SlotTarget& st : targets[s]) {
                if (st.active) ++total_pos;
            }
        }
        const float inv_pos = 1.0f / static_cast<float>(std::max(1, total_pos));
        const float box_scale = lambda_box_ * inv_pos;
        const float cls_scale = lambda_cls_ * inv_pos;
        const float pos_cls_t = 1.0f - 0.5f * label_smooth_;
        const float neg_cls_t = 0.5f * label_smooth_;

        static constexpr std::array<float, 3> kScaleBalance = {4.0f, 1.0f, 0.4f};
        constexpr float kPosObjWeight = 10.0f;

        LossBreakdown loss;
        double sum_coord = 0.0, sum_obj = 0.0, sum_noobj = 0.0, sum_cls = 0.0;
        for (int s = 0; s < YoloConfig::kNumScales; ++s) {
            const int S = grid_sizes[s];
            const float inv_s = 1.0f / static_cast<float>(S);
            const float obj_slot_scale =
                kScaleBalance[s] * lambda_obj_ / static_cast<float>(N * A * S * S);
            const float pos_obj_scale = kPosObjWeight * obj_slot_scale;
            Tensor& pred = preds[s];

            for (int ni = 0; ni < N; ++ni) {
                for (int a = 0; a < A; ++a) {
                    const int ch_base = a * slot_stride;
                    const float aw = cfg_.anchors[s][a].first;
                    const float ah = cfg_.anchors[s][a].second;

                    for (int row = 0; row < S; ++row) {
                        for (int col = 0; col < S; ++col) {
                            const std::size_t tidx =
                                ((static_cast<std::size_t>(ni) * A + a) * S + row) * S + col;
                            const SlotTarget& st = targets[s][tidx];
                            const float z_obj = pred.at(ni, ch_base + 4, row, col);
                            const float s_obj = sigmoid(z_obj);

                            if (st.active) {
                                const float zx = pred.at(ni, ch_base + 0, row, col);
                                const float zy = pred.at(ni, ch_base + 1, row, col);
                                const float zw = pred.at(ni, ch_base + 2, row, col);
                                const float zh = pred.at(ni, ch_base + 3, row, col);

                                const float sx = sigmoid(zx);
                                const float sy = sigmoid(zy);
                                const float sw = sigmoid(zw);
                                const float sh = sigmoid(zh);

                                const float px = 2.0f * sx - 0.5f;
                                const float py = 2.0f * sy - 0.5f;
                                const float cx = (static_cast<float>(col) + px) * inv_s;
                                const float cy = (static_cast<float>(row) + py) * inv_s;
                                const float bw = 2.0f * sw;
                                const float bh = 2.0f * sh;
                                const float pw = aw * bw * bw;
                                const float ph = ah * bh * bh;

                                float iou = 0.0f, dcx = 0.0f, dcy = 0.0f, dpw = 0.0f, dph = 0.0f;
                                const float l_box = ciou_loss_and_grad(
                                    cx, cy, pw, ph, st.gt.cx, st.gt.cy, st.gt.w, st.gt.h,
                                    dcx, dcy, dpw, dph, &iou);

                                sum_coord += static_cast<double>(box_scale * l_box);
                                pred.grad_at(ni, ch_base + 0, row, col) =
                                    box_scale * dcx * (2.0f * sx * (1.0f - sx) * inv_s);
                                pred.grad_at(ni, ch_base + 1, row, col) =
                                    box_scale * dcy * (2.0f * sy * (1.0f - sy) * inv_s);
                                pred.grad_at(ni, ch_base + 2, row, col) =
                                    box_scale * dpw * (2.0f * pw * (1.0f - sw));
                                pred.grad_at(ni, ch_base + 3, row, col) =
                                    box_scale * dph * (2.0f * ph * (1.0f - sh));

                                // Detached IoU target matching YOLOv5 IoU-aware objectness.
                                const float t_obj = iou_aware_obj_ ? std::clamp(iou, 0.0f, 1.0f) : 1.0f;
                                sum_obj += static_cast<double>(pos_obj_scale * bce_with_logits(z_obj, t_obj));
                                pred.grad_at(ni, ch_base + 4, row, col) = pos_obj_scale * (s_obj - t_obj);

                                for (int k = 0; k < C; ++k) {
                                    const float zk = pred.at(ni, ch_base + 5 + k, row, col);
                                    const float tk = (k == st.gt.cls) ? pos_cls_t : neg_cls_t;
                                    sum_cls += static_cast<double>(cls_scale * bce_with_logits(zk, tk));
                                    pred.grad_at(ni, ch_base + 5 + k, row, col) =
                                        cls_scale * (sigmoid(zk) - tk);
                                }
                            } else {
                                sum_noobj += static_cast<double>(obj_slot_scale * bce_with_logits(z_obj, 0.0f));
                                pred.grad_at(ni, ch_base + 4, row, col) = obj_slot_scale * s_obj;
                            }
                        }
                    }
                }
            }
        }

        loss.coord = static_cast<float>(sum_coord);
        loss.obj = static_cast<float>(sum_obj);
        loss.noobj = static_cast<float>(sum_noobj);
        loss.cls = static_cast<float>(sum_cls);
        loss.total_exact = sum_coord + sum_obj + sum_noobj + sum_cls;
        loss.total = static_cast<float>(loss.total_exact);
        return loss;
    }

    [[nodiscard]] const YoloConfig& config() const { return cfg_; }
    [[nodiscard]] float lambda_box() const { return lambda_box_; }
    [[nodiscard]] float lambda_obj() const { return lambda_obj_; }
    [[nodiscard]] float lambda_cls() const { return lambda_cls_; }

private:
    YoloConfig cfg_;
    float lambda_box_ = 3.0f;
    float lambda_obj_ = 20.0f;
    float lambda_cls_ = 1.0f;
    float anchor_t_ = 4.0f;
    float label_smooth_ = 0.05f;
    bool iou_aware_obj_ = true;
};

}  // namespace yolo
