#pragma once

#include <cassert>
#include <cstddef>
#include <vector>
#include <random>
#include <algorithm>
#include <cmath> 

namespace yolo {
/**
 * (Batch, Channel, Height, Width).
 * 
 */
struct Tensor {
    int n = 0;
    int c = 0;
    int h = 0;
    int w = 0;
    std::vector<float> data;
    std::vector<float> grad;

    Tensor() = default;

    Tensor(int n_, int c_, int h_, int w_)
        : n(n_), c(c_), h(h_), w(w_),
          data(static_cast<std::size_t>(n_) * c_ * h_ * w_, 0.0f),
          grad(static_cast<std::size_t>(n_) * c_ * h_ * w_, 0.0f) {}

    [[nodiscard]] std::size_t size() const {
        assert(static_cast<size_t>(n) * c * h * w == data.size());
        return data.size();
    }

    [[nodiscard]] std::size_t index(int ni, int ci, int hi, int wi) const {
        return ((static_cast<std::size_t>(ni) * c + ci) * h + hi) * w + wi;
    }

    float& at(int ni, int ci, int hi, int wi) {
        return data[index(ni, ci, hi, wi)];
    }

    [[nodiscard]] float at(int ni, int ci, int hi, int wi) const {
        return data[index(ni, ci, hi, wi)];
    }

    float& grad_at(int ni, int ci, int hi, int wi) {
        return grad[index(ni, ci, hi, wi)];
    }

    [[nodiscard]] float grad_at(int ni, int ci, int hi, int wi) const {
        return grad[index(ni, ci, hi, wi)];
    }

    void zero_grad() {
        std :: fill(grad.begin(),grad.end(),0.0f);
    }

    void fill([[maybe_unused]] float value) {
        std :: fill(data.begin(),data.end(),value);
    }

    void kaiming_init([[maybe_unused]] int fan_in, [[maybe_unused]] unsigned int seed = 42) {
        
        assert(fan_in > 0);
        
        const float u = 0.0f;
        const float o = sqrt(2.0f / fan_in);
        // N(u,o)
        
        std :: normal_distribution<float> norm(u,o);
        std :: mt19937 rng(seed);

        for(int i = 0;i < (int)data.size();i++){
            data[i] = norm(rng);
        }
        
        // N(0, sqrt(2 / fan_in)) for LeakyReLU/ReLU
    }

    void xavier_init([[maybe_unused]] int fan_in, [[maybe_unused]] int fan_out, [[maybe_unused]] unsigned int seed = 42) {
        // Xavier/Glorot 
        kaiming_init(fan_in + fan_out,seed);
    }
};

}  // namespace yolo
