#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "layers.hpp"
#include "loss.hpp"
#include "model.hpp"
#include "tensor.hpp"

namespace {

using yolo::BatchNorm2d;
using yolo::Conv2d;
using yolo::GroundTruthBox;
using yolo::Layer;
using yolo::LeakyReLU;
using yolo::MaxPool2d;
using yolo::Param;
using yolo::ResBlock;
using yolo::Tensor;
using yolo::TinyYOLO;
using yolo::Upsample2x;
using yolo::YoloConfig;
using yolo::YoloLoss;
using yolo::ciou_loss_and_grad;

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

template <typename ForwardFn>
float max_rel_error_sampled(Tensor& t, const std::vector<float>& ana_grad,
                            ForwardFn&& forward_loss, float eps, std::size_t max_samples = 24) {
    const std::size_t n = t.size();
    const std::size_t step = std::max<std::size_t>(1, n / max_samples);
    float max_err = 0.0f;
    for (std::size_t i = 0; i < n; i += step) {
        const float orig = t.data[i];
        t.data[i] = orig + eps;
        const double lp = forward_loss();
        t.data[i] = orig - eps;
        const double lm = forward_loss();
        t.data[i] = orig;
        const float num = static_cast<float>((lp - lm) / (2.0 * static_cast<double>(eps)));
        const float denom = std::max(1e-2f, std::abs(ana_grad[i]) + std::abs(num));
        max_err = std::max(max_err, std::abs(ana_grad[i] - num) / denom);
    }
    return max_err;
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

    // 1. LeakyReLU
    {
        LeakyReLU act(0.1f);
        Tensor x = make_random_tensor(2, 3, 4, 4, 101, 0.05f);
        all_ok &= check_layer("LeakyReLU(0.1)", {&act}, x, 201);
    }

    // 2. MaxPool2d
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

    // 5. Stacked CNN block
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

    // 6. Upsample2x
    {
        Upsample2x up;
        Tensor x = make_random_tensor(2, 3, 3, 4, 106);
        all_ok &= check_layer("Upsample2x(3x4->6x8)", {&up}, x, 207);
    }

    // 7. ResBlock (leak=1.0 smooth so LeakyReLU kinks don't trigger false positives)
    {
        ResBlock rb(4, 308, 1.0f);
        rb.train_mode(true);
        Tensor x(2, 4, 4, 4);
        for (std::size_t i = 0; i < x.size(); ++i) {
            x.data[i] = 0.45f * std::sin(static_cast<float>(i) * 0.73f) + 0.35f;
        }
        Tensor out = rb.forward(x);
        Tensor grad_out = make_random_tensor(out.n, out.c, out.h, out.w, 208);
        Tensor grad_in = rb.backward(grad_out);

        auto eval_rb = [&]() { return weighted_sum(rb.forward(x), grad_out); };
        const float tol = 1.5e-2f;
        const float in_err = max_rel_error(grad_in.data, numerical_grad(x, eval_rb, 2e-3f));
        bool passed = in_err < tol;
        std::cout << std::left << std::setw(42) << "ResBlock(C=4, smooth)"
                  << " | input_err=" << std::scientific << std::setprecision(2) << in_err;

        std::vector<Param> rparams;
        rb.collect_params(rparams);
        for (std::size_t pi = 0; pi < rparams.size(); ++pi) {
            const float p_err = max_rel_error(rparams[pi].tensor->grad,
                                              numerical_grad(*rparams[pi].tensor, eval_rb, 2e-3f));
            passed = passed && (p_err < tol);
            std::cout << " p" << pi << "_err=" << p_err;
        }
        std::cout << " -> " << (passed ? "PASS" : "FAIL") << "\n";
        all_ok &= passed;
    }

    // 8. CIoU loss & analytical gradients
    {
        float cx1 = 0.42f, cy1 = 0.51f, w1 = 0.24f, h1 = 0.30f;
        const float cx2 = 0.48f, cy2 = 0.46f, w2 = 0.18f, h2 = 0.25f;
        float dcx = 0.0f, dcy = 0.0f, dw = 0.0f, dh = 0.0f;
        ciou_loss_and_grad(cx1, cy1, w1, h1, cx2, cy2, w2, h2, dcx, dcy, dw, dh);

        auto num_ciou = [&](float& var) {
            constexpr float kEps = 1e-4f;
            float t1 = 0, t2 = 0, t3 = 0, t4 = 0;
            const float orig = var;
            var = orig + kEps;
            const double lp = ciou_loss_and_grad(cx1, cy1, w1, h1, cx2, cy2, w2, h2, t1, t2, t3, t4);
            var = orig - kEps;
            const double lm = ciou_loss_and_grad(cx1, cy1, w1, h1, cx2, cy2, w2, h2, t1, t2, t3, t4);
            var = orig;
            return static_cast<float>((lp - lm) / (2.0 * kEps));
        };

        const std::vector<float> ana{dcx, dcy, dw, dh};
        const std::vector<float> num{num_ciou(cx1), num_ciou(cy1), num_ciou(w1), num_ciou(h1)};
        const float err = max_rel_error(ana, num);
        const bool passed = err < 1e-2f;
        all_ok &= passed;
        std::cout << std::left << std::setw(42) << "CIoU(box_loss_and_grad)"
                  << " | pred_err=" << std::scientific << std::setprecision(2) << err
                  << " -> " << (passed ? "PASS" : "FAIL") << "\n";
    }

    // 9. Multi-scale YoloLoss (iou_aware=false for exact differentiable obj target)
    {
        YoloConfig cfg;
        cfg.img_size = 64;  // grids 8, 4, 2
        const YoloLoss criterion(cfg, 3.0f, 20.0f, 1.0f, 4.0f, 0.05f, false);

        std::array<Tensor, 3> preds{
            make_random_tensor(2, cfg.out_channels(), cfg.grid_size(0), cfg.grid_size(0), 501),
            make_random_tensor(2, cfg.out_channels(), cfg.grid_size(1), cfg.grid_size(1), 502),
            make_random_tensor(2, cfg.out_channels(), cfg.grid_size(2), cfg.grid_size(2), 503),
        };
        std::vector<std::vector<GroundTruthBox>> batch_gts{
            {GroundTruthBox{0, 0.35f, 0.45f, 0.02f, 0.04f}, GroundTruthBox{1, 0.65f, 0.70f, 0.14f, 0.18f}},
            {GroundTruthBox{1, 0.50f, 0.50f, 0.05f, 0.09f}},
        };

        criterion.forward_and_backward(preds, batch_gts);
        float max_err = 0.0f;
        for (int s = 0; s < 3; ++s) {
            const std::vector<float> ana = preds[s].grad;
            auto eval_s = [&]() {
                std::array<Tensor, 3> tmp = preds;
                return criterion.forward_and_backward(tmp, batch_gts).total_exact;
            };
            max_err = std::max(max_err, max_rel_error(ana, numerical_grad(preds[s], eval_s, 2e-3f)));
        }
        const bool passed = max_err < 1e-2f;
        all_ok &= passed;
        std::cout << std::left << std::setw(42) << "YoloLoss(3-scale, CIoU, 9 anchors)"
                  << " | pred_err=" << std::scientific << std::setprecision(2) << max_err
                  << " -> " << (passed ? "PASS" : "FAIL") << "\n";
    }

    // 10. End-to-end 3-scale TinyYOLO FPN forward + backward gradient check (imgsz=64)
    {
        YoloConfig cfg;
        cfg.img_size = 64;  // grids 8, 4, 2
        TinyYOLO net(cfg);
        net.set_training(true);
        net.zero_grad();

        Tensor x(2, 3, 64, 64);
        for (std::size_t i = 0; i < x.size(); ++i) {
            x.data[i] = 0.35f * std::sin(static_cast<float>(i) * 1.13f) + 0.5f;
        }
        std::array<Tensor, 3> outs = net.forward(x);
        std::array<Tensor, 3> dout{
            make_random_tensor(outs[0].n, outs[0].c, outs[0].h, outs[0].w, 601),
            make_random_tensor(outs[1].n, outs[1].c, outs[1].h, outs[1].w, 602),
            make_random_tensor(outs[2].n, outs[2].c, outs[2].h, outs[2].w, 603),
        };
        const Tensor dx = net.backward(dout);

        auto eval_net = [&]() {
            const std::array<Tensor, 3> y = net.forward(x);
            return weighted_sum(y[0], dout[0]) + weighted_sum(y[1], dout[1]) + weighted_sum(y[2], dout[2]);
        };

        std::vector<float> rel_errs;
        double dot_ab = 0.0, norm_a = 0.0, norm_b = 0.0;
        auto sample_tensor = [&](Tensor& t, const std::vector<float>& ana_grad, std::size_t count) {
            const std::size_t n = t.size();
            const std::size_t step = std::max<std::size_t>(1, n / count);
            for (std::size_t i = 0; i < n; i += step) {
                const float orig = t.data[i];
                t.data[i] = orig + 5e-4f;
                const double lp = eval_net();
                t.data[i] = orig - 5e-4f;
                const double lm = eval_net();
                t.data[i] = orig;
                const float num = static_cast<float>((lp - lm) / 1e-3);
                const float ana = ana_grad[i];
                dot_ab += static_cast<double>(ana) * static_cast<double>(num);
                norm_a += static_cast<double>(ana) * static_cast<double>(ana);
                norm_b += static_cast<double>(num) * static_cast<double>(num);
                const float denom = std::max(1e-2f, std::abs(ana) + std::abs(num));
                rel_errs.push_back(std::abs(ana - num) / denom);
            }
        };

        sample_tensor(x, dx.data, 16);
        const std::vector<Param> params = net.parameters();
        const std::vector<std::size_t> check_pidx{0, 12, 36, 38, 46, 52, 53};
        for (std::size_t idx : check_pidx) {
            if (idx < params.size()) {
                sample_tensor(*params[idx].tensor, params[idx].tensor->grad, 8);
            }
        }

        std::sort(rel_errs.begin(), rel_errs.end());
        const float median_err = rel_errs.empty() ? 1.0f : rel_errs[rel_errs.size() / 2];
        const double cos_sim = (norm_a > 0.0 && norm_b > 0.0)
            ? dot_ab / (std::sqrt(norm_a) * std::sqrt(norm_b))
            : 0.0;
        const bool passed = (cos_sim > 0.999) && (median_err < 1e-2f);
        all_ok &= passed;
        std::cout << std::left << std::setw(42) << "TinyYOLO(3-scale ResNet-FPN e2e)"
                  << " | cos_sim=" << std::fixed << std::setprecision(5) << cos_sim
                  << " med_err=" << std::scientific << std::setprecision(2) << median_err
                  << " -> " << (passed ? "PASS" : "FAIL") << "\n";
    }

    std::cout << "\nSummary: " << (all_ok ? "ALL GRADIENT CHECKS PASSED!" : "SOME CHECKS FAILED!") << "\n";
    return all_ok ? 0 : 1;
}
