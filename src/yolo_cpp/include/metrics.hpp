#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <vector>

#include "dataset.hpp"
#include "loss.hpp"
#include "model.hpp"
#include "tensor.hpp"

namespace yolo {

/**
 * Decoded prediction bounding box in normalized [0, 1] corner coordinates (x1, y1, x2, y2).
 */
struct Detection {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    int cls = 0;
};

/**
 * Summary of object detection evaluation metrics across classes.
 */
struct EvalResult {
    float map50 = 0.0f;
    std::vector<float> ap50_per_class;
    std::vector<float> precision_per_class;
    std::vector<float> recall_per_class;
    float precision = 0.0f;
    float recall = 0.0f;
};

/**
 * Compute Intersection over Union between two corner-format boxes.
 */
inline float compute_iou(const Detection& a, const Detection& b) {
    const float ix1 = std::max(a.x1, b.x1);
    const float iy1 = std::max(a.y1, b.y1);
    const float ix2 = std::min(a.x2, b.x2);
    const float iy2 = std::min(a.y2, b.y2);

    const float inter_w = std::max(0.0f, ix2 - ix1);
    const float inter_h = std::max(0.0f, iy2 - iy1);
    const float inter = inter_w * inter_h;

    const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    const float uni = area_a + area_b - inter;
    return uni > 1e-7f ? (inter / uni) : 0.0f;
}

/**
 * Decode multi-scale TinyYOLO v2 logits [3 x (N, A*(5+C), S, S)] into normalized detections.
 */
inline std::vector<std::vector<Detection>> decode_predictions(
    const std::array<Tensor, 3>& preds, const YoloConfig& cfg, float conf_thresh = 0.25f) {
    const int N = preds[0].n;
    const int A = cfg.num_anchors;
    const int C = cfg.num_classes;
    const int slot_stride = 5 + C;

    std::vector<std::vector<Detection>> out(static_cast<std::size_t>(N));

    for (int s = 0; s < YoloConfig::kNumScales; ++s) {
        const Tensor& pred = preds[s];
        const int S = cfg.grid_size(s);
        assert(pred.n == N && pred.c == cfg.out_channels() && pred.h == S && pred.w == S);
        const float inv_s = 1.0f / static_cast<float>(S);

        for (int ni = 0; ni < N; ++ni) {
            auto& dets = out[ni];
            for (int a = 0; a < A; ++a) {
                const int ch_base = a * slot_stride;
                const float aw = cfg.anchors[s][a].first;
                const float ah = cfg.anchors[s][a].second;

                for (int row = 0; row < S; ++row) {
                    for (int col = 0; col < S; ++col) {
                        const float obj_conf = sigmoid(pred.at(ni, ch_base + 4, row, col));
                        if (obj_conf < conf_thresh) {
                            continue;
                        }

                        int best_cls = 0;
                        float best_cls_prob = -1.0f;
                        for (int k = 0; k < C; ++k) {
                            const float p = sigmoid(pred.at(ni, ch_base + 5 + k, row, col));
                            if (p > best_cls_prob) {
                                best_cls_prob = p;
                                best_cls = k;
                            }
                        }

                        const float score = obj_conf * best_cls_prob;
                        if (score < conf_thresh) {
                            continue;
                        }

                        const float sx = sigmoid(pred.at(ni, ch_base + 0, row, col));
                        const float sy = sigmoid(pred.at(ni, ch_base + 1, row, col));
                        const float sw = sigmoid(pred.at(ni, ch_base + 2, row, col));
                        const float sh = sigmoid(pred.at(ni, ch_base + 3, row, col));

                        const float px = 2.0f * sx - 0.5f;
                        const float py = 2.0f * sy - 0.5f;
                        const float bw = 2.0f * sw;
                        const float bh = 2.0f * sh;

                        const float cx = (static_cast<float>(col) + px) * inv_s;
                        const float cy = (static_cast<float>(row) + py) * inv_s;
                        const float w = aw * bw * bw;
                        const float h = ah * bh * bh;

                        Detection d;
                        d.x1 = std::clamp(cx - 0.5f * w, 0.0f, 1.0f);
                        d.y1 = std::clamp(cy - 0.5f * h, 0.0f, 1.0f);
                        d.x2 = std::clamp(cx + 0.5f * w, 0.0f, 1.0f);
                        d.y2 = std::clamp(cy + 0.5f * h, 0.0f, 1.0f);
                        d.score = score;
                        d.cls = best_cls;

                        if (d.x2 > d.x1 && d.y2 > d.y1) {
                            dets.push_back(d);
                        }
                    }
                }
            }
        }
    }
    return out;
}

/**
 * Class-aware Non-Maximum Suppression sorted by descending confidence score.
 */
inline std::vector<Detection> nms(std::vector<Detection> detections, float iou_thresh = 0.45f) {
    std::sort(detections.begin(), detections.end(), [](const Detection& a, const Detection& b) {
        return a.score > b.score;
    });

    std::vector<bool> suppressed(detections.size(), false);
    std::vector<Detection> kept;
    kept.reserve(detections.size());

    for (std::size_t i = 0; i < detections.size(); ++i) {
        if (suppressed[i]) {
            continue;
        }
        kept.push_back(detections[i]);
        for (std::size_t j = i + 1; j < detections.size(); ++j) {
            if (!suppressed[j] && detections[j].cls == detections[i].cls &&
                compute_iou(detections[i], detections[j]) > iou_thresh) {
                suppressed[j] = true;
            }
        }
    }
    return kept;
}

/**
 * Compute per-class Precision, Recall, AP@0.5 (all-point VOC interpolation), and mAP@0.5.
 */
inline EvalResult compute_map50(const std::vector<std::vector<Detection>>& preds_per_image,
                                const std::vector<std::vector<GroundTruthBox>>& gts_per_image,
                                int num_classes = 2, float iou_thresh = 0.5f) {
    assert(preds_per_image.size() == gts_per_image.size());
    const std::size_t num_images = preds_per_image.size();

    EvalResult res;
    res.ap50_per_class.assign(static_cast<std::size_t>(num_classes), 0.0f);
    res.precision_per_class.assign(static_cast<std::size_t>(num_classes), 0.0f);
    res.recall_per_class.assign(static_cast<std::size_t>(num_classes), 0.0f);

    struct ClassPred {
        std::size_t img_idx;
        Detection box;
    };
    struct ClassGt {
        Detection box;
        bool matched = false;
    };

    int classes_with_gt = 0;
    float sum_ap = 0.0f;
    float sum_p = 0.0f;
    float sum_r = 0.0f;

    for (int c = 0; c < num_classes; ++c) {
        std::vector<ClassPred> preds;
        std::vector<std::vector<ClassGt>> gts(num_images);
        int total_gt = 0;

        for (std::size_t img_i = 0; img_i < num_images; ++img_i) {
            for (const Detection& d : preds_per_image[img_i]) {
                if (d.cls == c) {
                    preds.push_back(ClassPred{img_i, d});
                }
            }
            for (const GroundTruthBox& gt : gts_per_image[img_i]) {
                if (gt.cls == c) {
                    Detection box;
                    box.x1 = gt.cx - 0.5f * gt.w;
                    box.y1 = gt.cy - 0.5f * gt.h;
                    box.x2 = gt.cx + 0.5f * gt.w;
                    box.y2 = gt.cy + 0.5f * gt.h;
                    box.cls = c;
                    gts[img_i].push_back(ClassGt{box, false});
                    ++total_gt;
                }
            }
        }

        if (total_gt == 0) {
            continue;
        }
        ++classes_with_gt;

        if (preds.empty()) {
            continue;
        }

        std::sort(preds.begin(), preds.end(), [](const ClassPred& a, const ClassPred& b) {
            return a.box.score > b.box.score;
        });

        std::vector<float> mrec;
        std::vector<float> mpre;
        mrec.reserve(preds.size() + 2);
        mpre.reserve(preds.size() + 2);
        mrec.push_back(0.0f);
        mpre.push_back(0.0f);

        int cum_tp = 0;
        int cum_fp = 0;
        for (const ClassPred& p : preds) {
            auto& img_gts = gts[p.img_idx];
            float best_iou = -1.0f;
            int best_gt_idx = -1;
            for (int gi = 0; gi < static_cast<int>(img_gts.size()); ++gi) {
                const float iou = compute_iou(p.box, img_gts[gi].box);
                if (iou > best_iou) {
                    best_iou = iou;
                    best_gt_idx = gi;
                }
            }

            if (best_iou >= iou_thresh && best_gt_idx >= 0 && !img_gts[best_gt_idx].matched) {
                img_gts[best_gt_idx].matched = true;
                ++cum_tp;
            } else {
                ++cum_fp;
            }

            const float prec = static_cast<float>(cum_tp) / static_cast<float>(cum_tp + cum_fp);
            const float rec = static_cast<float>(cum_tp) / static_cast<float>(total_gt);
            mpre.push_back(prec);
            mrec.push_back(rec);
        }

        mrec.push_back(1.0f);
        mpre.push_back(0.0f);

        for (int i = static_cast<int>(mpre.size()) - 2; i >= 0; --i) {
            mpre[i] = std::max(mpre[i], mpre[i + 1]);
        }

        float ap = 0.0f;
        for (std::size_t i = 1; i < mrec.size(); ++i) {
            if (mrec[i] != mrec[i - 1]) {
                ap += (mrec[i] - mrec[i - 1]) * mpre[i];
            }
        }

        const float cls_p = static_cast<float>(cum_tp) / static_cast<float>(cum_tp + cum_fp);
        const float cls_r = static_cast<float>(cum_tp) / static_cast<float>(total_gt);

        res.ap50_per_class[c] = ap;
        res.precision_per_class[c] = cls_p;
        res.recall_per_class[c] = cls_r;

        sum_ap += ap;
        sum_p += cls_p;
        sum_r += cls_r;
    }

    if (classes_with_gt > 0) {
        const float inv = 1.0f / static_cast<float>(classes_with_gt);
        res.map50 = sum_ap * inv;
        res.precision = sum_p * inv;
        res.recall = sum_r * inv;
    }
    return res;
}

}  // namespace yolo
