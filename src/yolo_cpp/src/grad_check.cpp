#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "layers.hpp"
#include "loss.hpp"
#include "tensor.hpp"

namespace {

using yolo::BatchNorm2d;
using yolo::Conv2d;
using yolo::Layer;
using yolo::LeakyReLU;
using yolo::MaxPool2d;
using yolo::Param;
using yolo::Tensor;

double weighted_sum(const Tensor& out, const Tensor& weights) {
    double total = 0.0;
    for (std::size_t i = 0; i < out.size(); ++i) {
        total += static_cast<double>(out.data[i]) * static_cast<double>(weights.data[i]);
    }
    return total;
}

float max_rel_error(const std::vector<float>& ana, const std::vector<float>& num) {
    float max_err = 0.0f;
    for (std::size_t i = 0; i < ana.size(); ++i) {
        // Float32 central finite differences have ~1e-4 absolute noise floor;
        // floor denominator at 1e-2 so near-zero gradients don't inflate relative error.
        const float denom = std::max(1e-2f, std::abs(ana[i]) + std::abs(num[i]));
        const float err = std::abs(ana[i] - num[i]) / denom;
        max_err = std::max(max_err, err);
    }
    return max_err;
}

template <typename ForwardFn>
std::vector<float> numerical_grad(Tensor& target_tensor, ForwardFn&& forward_loss, float eps) {
    std::vector<float> num_grad(target_tensor.size(), 0.0f);
    for (std::size_t i = 0; i < target_tensor.size(); ++i) {
        const float orig = target_tensor.data[i];
        target_tensor.data[i] = orig + eps;
        const double l_plus = forward_loss();
        target_tensor.data[i] = orig - eps;
        const double l_minus = forward_loss();
        target_tensor.data[i] = orig;
        num_grad[i] = static_cast<float>((l_plus - l_minus) / (2.0 * static_cast<double>(eps)));
    }
    return num_grad;
}

bool check_layer(const std::string& name, const std::vector<Layer*>& layers, Tensor input,
                 unsigned int seed, float eps = 5e-3f, float tol = 1e-2f) {
    for (Layer* layer : layers) {
        layer->train_mode(true);
        for (Param& p : layer->parameters()) {
            p.tensor->zero_grad();
        }
    }

    auto run_forward_chain = [&](const Tensor& x) {
        Tensor cur = x;
        for (Layer* layer : layers) {
            cur = layer->forward(cur);
        }
        return cur;
    };

    Tensor out = run_forward_chain(input);
    Tensor grad_out(out.n, out.c, out.h, out.w);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (float& v : grad_out.data) {
        v = dist(rng);
    }

    Tensor grad_cur = grad_out;
    for (auto it = layers.rbegin(); it != layers.rend(); ++it) {
        grad_cur = (*it)->backward(grad_cur);
    }

    auto eval_loss = [&]() {
        Tensor y = run_forward_chain(input);
        return weighted_sum(y, grad_out);
    };

    const std::vector<float> num_in = numerical_grad(input, eval_loss, eps);
    const float in_err = max_rel_error(grad_cur.data, num_in);
    bool passed = in_err < tol;

    std::cout << std::left << std::setw(42) << name
              << " | input_err=" << std::scientific << std::setprecision(2) << in_err;

    int pidx = 0;
    for (Layer* layer : layers) {
        for (Param& p : layer->parameters()) {
            const std::vector<float> num_p = numerical_grad(*p.tensor, eval_loss, eps);
            const float p_err = max_rel_error(p.tensor->grad, num_p);
            passed = passed && (p_err < tol);
            std::cout << " p" << pidx++ << "_err=" << p_err;
        }
    }

    std::cout << " -> " << (passed ? "PASS" : "FAIL") << "\n";
    return passed;
}

Tensor make_random_tensor(int n, int c, int h, int w, unsigned int seed, float min_abs = 0.0f) {
    Tensor t(n, c, h, w);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.8f);
    for (std::size_t i = 0; i < t.size(); ++i) {
        float v = dist(rng);
        if (min_abs > 0.0f && std::abs(v) < min_abs) {
            v = (v >= 0.0f ? min_abs : -min_abs);
        }
        t.data[i] = v;
    }
    return t;
}

}  // namespace

int main() {
#ifdef USE_ACCELERATE
    std::cout << "[grad_check] Backend: Apple Accelerate (cblas_sgemm)\n";
#else
    std::cout << "[grad_check] Backend: Pure C++ fallback (sgemm)\n";
#endif

    bool all_ok = true;

    // 1. LeakyReLU (keep inputs away from non-differentiable kink at 0)
    {
        LeakyReLU act(0.1f);
        Tensor x = make_random_tensor(2, 3, 4, 4, 101, 0.05f);
        all_ok &= check_layer("LeakyReLU(0.1)", {&act}, x, 201);
    }

    // 2. MaxPool2d (keep values distinct so +/- eps does not flip argmax)
    {
        MaxPool2d pool(2, 2);
        Tensor x(2, 2, 4, 4);
        for (std::size_t i = 0; i < x.size(); ++i) {
            x.data[i] = std::sin(static_cast<float>(i) * 1.37f) + 0.05f * static_cast<float>(i % 7);
        }
        all_ok &= check_layer("MaxPool2d(k=2, s=2)", {&pool}, x, 202);
    }

    // 3. BatchNorm2d
    {
        BatchNorm2d bn(3);
        bn.gamma.kaiming_init(3, 77);
        Tensor x = make_random_tensor(3, 3, 4, 4, 103);
        all_ok &= check_layer("BatchNorm2d(C=3)", {&bn}, x, 203);
    }

    // 4a. Conv2d (k=3, s=1, p=1, bias=true)
    {
        Conv2d conv(2, 3, 3, 1, 1, true, 301);
        Tensor x = make_random_tensor(2, 2, 5, 5, 104);
        all_ok &= check_layer("Conv2d(2->3, k=3, s=1, p=1, bias)", {&conv}, x, 204);
    }

    // 4b. Conv2d (k=3, s=2, p=1, bias=false)
    {
        Conv2d conv(3, 2, 3, 2, 1, false, 302);
        Tensor x = make_random_tensor(2, 3, 6, 6, 105);
        all_ok &= check_layer("Conv2d(3->2, k=3, s=2, p=1, nobias)", {&conv}, x, 205);
    }

    // 5. Stacked CNN block: Conv2d -> BatchNorm2d -> LeakyReLU -> MaxPool2d
    {
        Conv2d conv(3, 4, 3, 1, 1, false, 303);
        BatchNorm2d bn(4);
        LeakyReLU act(0.1f);
        MaxPool2d pool(2, 2);

        Tensor x(2, 3, 4, 4);
        for (std::size_t i = 0; i < x.size(); ++i) {
            x.data[i] = 0.4f * std::cos(static_cast<float>(i) * 0.91f) + 0.07f * static_cast<float>(i % 5);
        }
        all_ok &= check_layer("Block(Conv->BN->LeakyReLU->MaxPool)", {&conv, &bn, &act, &pool}, x, 206);
    }

    // 6. YoloLoss (object cells for both classes + background cells, well-separated box IoUs)
    {
        const yolo::YoloConfig cfg{64, 2, 2, 2};
        const yolo::YoloLoss criterion(cfg);
        Tensor pred = make_random_tensor(2, cfg.out_channels(), cfg.grid_size, cfg.grid_size, 401);
        Tensor target(2, 5 + cfg.num_classes, cfg.grid_size, cfg.grid_size);

        // Cell (0, 0, 1) -> class 0 (helmet), bias box 0 near GT so best_b stays stable
        target.at(0, 0, 0, 1) = 0.45f; target.at(0, 1, 0, 1) = 0.55f;
        target.at(0, 2, 0, 1) = 0.30f; target.at(0, 3, 0, 1) = 0.40f;
        target.at(0, 4, 0, 1) = 1.0f;  target.at(0, 5, 0, 1) = 1.0f;
        pred.at(0, 0, 0, 1) = -0.2f; pred.at(0, 1, 0, 1) = 0.2f;
        pred.at(0, 2, 0, 1) = -0.8f; pred.at(0, 3, 0, 1) = -0.4f;
        pred.at(0, 5, 0, 1) = 2.5f;  pred.at(0, 6, 0, 1) = -2.5f;
        pred.at(0, 7, 0, 1) = -3.0f; pred.at(0, 8, 0, 1) = -3.0f;

        // Cell (1, 1, 0) -> class 1 (no-helmet), bias box 1 near GT
        target.at(1, 0, 1, 0) = 0.60f; target.at(1, 1, 1, 0) = 0.35f;
        target.at(1, 2, 1, 0) = 0.25f; target.at(1, 3, 1, 0) = 0.35f;
        target.at(1, 4, 1, 0) = 1.0f;  target.at(1, 6, 1, 0) = 1.0f;
        pred.at(1, 0, 1, 0) = -2.5f; pred.at(1, 1, 1, 0) = 2.5f;
        pred.at(1, 2, 1, 0) = -3.0f; pred.at(1, 3, 1, 0) = -3.0f;
        pred.at(1, 5, 1, 0) = 0.4f;  pred.at(1, 6, 1, 0) = -0.6f;
        pred.at(1, 7, 1, 0) = -1.1f; pred.at(1, 8, 1, 0) = -0.6f;

        criterion.forward_and_backward(pred, target);
        const std::vector<float> ana_grad = pred.grad;

        auto eval_loss = [&]() {
            Tensor tmp = pred;
            return static_cast<double>(criterion.forward_and_backward(tmp, target).total);
        };
        const std::vector<float> num_grad = numerical_grad(pred, eval_loss, 5e-3f);
        const float err = max_rel_error(ana_grad, num_grad);
        const bool passed = err < 1e-2f;
        all_ok &= passed;
        std::cout << std::left << std::setw(42) << "YoloLoss(S=2, B=2, C=2)"
                  << " | pred_err=" << std::scientific << std::setprecision(2) << err
                  << " -> " << (passed ? "PASS" : "FAIL") << "\n";
    }

    std::cout << "\nSummary: " << (all_ok ? "ALL GRADIENT CHECKS PASSED!" : "SOME CHECKS FAILED!") << "\n";
    return all_ok ? 0 : 1;
}
