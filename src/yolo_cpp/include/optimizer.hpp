#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

#include "layers.hpp"

namespace yolo {

/**
 * Cosine annealing learning rate schedule from lr_max down to lr_min.
 */
inline float cosine_lr(int step, int total_steps, float lr_max, float lr_min = 1e-5f) {
    if (total_steps <= 0) {
        return lr_max;
    }
    constexpr float kPi = 3.14159265358979323846f;
    const float progress = std::clamp(static_cast<float>(step) / static_cast<float>(total_steps), 0.0f, 1.0f);
    return lr_min + 0.5f * (lr_max - lr_min) * (1.0f + std::cos(kPi * progress));
}

/**
 * Linear LR warmup over warmup_steps followed by cosine annealing decay.
 */
inline float warmup_cosine_lr(int step, int warmup_steps, int total_steps,
                              float lr_max, float lr_min = 1e-5f) {
    if (warmup_steps > 0 && step < warmup_steps) {
        const float start_lr = 0.1f * lr_max;
        const float frac = static_cast<float>(step + 1) / static_cast<float>(warmup_steps);
        return start_lr + (lr_max - start_lr) * frac;
    }
    const int rem_steps = std::max(1, total_steps - std::max(0, warmup_steps));
    return cosine_lr(step - std::max(0, warmup_steps), rem_steps, lr_max, lr_min);
}

/**
 * AdamW optimizer with global L2 gradient norm clipping.
 */
class AdamW {
public:
    AdamW(std::vector<Param> params, float lr = 1e-3f, float beta1 = 0.9f, float beta2 = 0.999f,
          float eps = 1e-8f, float weight_decay = 1e-4f, float max_grad_norm = 5.0f)
        : params_(std::move(params)), lr_(lr), beta1_(beta1), beta2_(beta2),
          eps_(eps), weight_decay_(weight_decay), max_grad_norm_(max_grad_norm) {
        m_.reserve(params_.size());
        v_.reserve(params_.size());
        for (const Param& p : params_) {
            const std::size_t n = p.tensor->size();
            m_.emplace_back(n, 0.0f);
            v_.emplace_back(n, 0.0f);
        }
    }

    void step() {
        // Compute global L2 gradient norm and clip if above max_grad_norm_.
        float grad_scale = 1.0f;
        if (max_grad_norm_ > 0.0f) {
            double norm_sq = 0.0;
            for (const Param& p : params_) {
                for (float g : p.tensor->grad) {
                    norm_sq += static_cast<double>(g) * static_cast<double>(g);
                }
            }
            const float norm = static_cast<float>(std::sqrt(norm_sq));
            if (norm > max_grad_norm_) {
                grad_scale = max_grad_norm_ / (norm + 1e-6f);
            }
        }

        ++step_t_;
        const float bc1 = 1.0f - std::pow(beta1_, static_cast<float>(step_t_));
        const float bc2 = 1.0f - std::pow(beta2_, static_cast<float>(step_t_));
        const float one_minus_b1 = 1.0f - beta1_;
        const float one_minus_b2 = 1.0f - beta2_;

        for (std::size_t pi = 0; pi < params_.size(); ++pi) {
            Tensor* t = params_[pi].tensor;
            std::vector<float>& m = m_[pi];
            std::vector<float>& v = v_[pi];

            // Apply decoupled weight decay only to multi-dimensional weights (skip 1D bias/BN affine).
            const bool apply_decay = !(t->n == 1 && t->h == 1 && t->w == 1);
            const std::size_t n = t->size();
            for (std::size_t i = 0; i < n; ++i) {
                const float g = t->grad[i] * grad_scale;
                m[i] = beta1_ * m[i] + one_minus_b1 * g;
                v[i] = beta2_ * v[i] + one_minus_b2 * g * g;

                const float m_hat = m[i] / bc1;
                const float v_hat = v[i] / bc2;
                const float decay = apply_decay ? (weight_decay_ * t->data[i]) : 0.0f;
                t->data[i] -= lr_ * (m_hat / (std::sqrt(v_hat) + eps_) + decay);
            }
        }
    }

    void zero_grad() {
        for (Param& p : params_) {
            p.tensor->zero_grad();
        }
    }

    void set_lr(float new_lr) { lr_ = new_lr; }
    [[nodiscard]] float lr() const { return lr_; }
    [[nodiscard]] int step_count() const { return step_t_; }
    [[nodiscard]] float beta1() const { return beta1_; }
    [[nodiscard]] float beta2() const { return beta2_; }
    [[nodiscard]] float eps() const { return eps_; }
    [[nodiscard]] float weight_decay() const { return weight_decay_; }
    [[nodiscard]] float max_grad_norm() const { return max_grad_norm_; }

private:
    std::vector<Param> params_;
    std::vector<std::vector<float>> m_;
    std::vector<std::vector<float>> v_;
    float lr_ = 1e-3f;
    float beta1_ = 0.9f;
    float beta2_ = 0.999f;
    float eps_ = 1e-8f;
    float weight_decay_ = 1e-4f;
    float max_grad_norm_ = 5.0f;
    int step_t_ = 0;
};

}  // namespace yolo
