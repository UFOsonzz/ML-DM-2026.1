#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>
namespace helmet {
inline float dot(std::span<const float> a, std::span<const float> b) {
    if (a.size() != b.size())
        throw std::runtime_error("Dot shape mismatch");
    float value = 0;
#pragma omp simd reduction(+ : value)
    for (std::size_t j = 0; j < a.size(); ++j)
        value += a[j] * b[j];
    return value;
}
struct TrainingResult {
    int epochs{};
    double objective{}, gap{}, projected_gradient{};
    bool converged{};
};
class LinearSVM {
  public:
    std::vector<float> weights;
    float bias{};
    explicit LinearSVM(std::size_t dimensions = 0) : weights(dimensions) {}
    float score(std::span<const float> x) const {
        return dot(x, weights) + bias;
    }
    TrainingResult fit(std::span<const float> x, std::span<const int> y, float c = 1,
                       int epochs = 1000, float tolerance = 1e-3f, std::uint32_t seed = 42);
    void save(const std::string &path) const {
        std::ofstream f(path);
        if (!f)
            throw std::runtime_error("Cannot write model: " + path);
        f << "HELMET_SVM_V1 " << weights.size() << '\n' << std::setprecision(9) << bias << '\n';
        for (float w : weights)
            f << w << ' ';
        f << '\n';
        if (!f)
            throw std::runtime_error("Model write failed");
    }
    static LinearSVM load(const std::string &path, std::size_t expected) {
        std::ifstream f(path);
        std::string magic;
        std::size_t n{};
        if (!(f >> magic >> n) || magic != "HELMET_SVM_V1" || n != expected)
            throw std::runtime_error("Invalid model: " + path);
        LinearSVM m(n);
        if (!(f >> m.bias) || !std::isfinite(m.bias))
            throw std::runtime_error("Invalid model bias");
        for (auto &w : m.weights)
            if (!(f >> w) || !std::isfinite(w))
                throw std::runtime_error("Invalid model weights");
        return m;
    }
};
}
#include "detail/SVM.tpp"
