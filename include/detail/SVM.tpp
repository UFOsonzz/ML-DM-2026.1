#pragma once
namespace helmet {
inline TrainingResult LinearSVM::fit(std::span<const float> x, std::span<const int> y, float c,
                                     int epochs, float tolerance, std::uint32_t seed) {
    const std::size_t n = y.size(), d = weights.size();
    if (n == 0 || d == 0 || x.size() != n * d || !(c > 0) || !std::isfinite(c) || epochs < 1 ||
        !(tolerance > 0))
        throw std::runtime_error("Invalid training arguments");
    std::size_t positives = 0;
    for (int label : y) {
        if (label != 1 && label != -1)
            throw std::runtime_error("SVM labels must be +/-1");
        positives += label == 1;
    }
    if (positives == 0 || positives == n)
        throw std::runtime_error("SVM requires both classes");
    for (float v : x)
        if (!std::isfinite(v))
            throw std::runtime_error("Nonfinite training features");
    std::fill(weights.begin(), weights.end(), 0.f);
    bias = 0;
    std::vector<double> alpha(n), diagonal(n), cost(n);
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    for (std::size_t i = 0; i < n; ++i) {
        cost[i] = double(c) * n / (2 * (y[i] == 1 ? positives : n - positives));
        auto row = x.subspan(i * d, d);
        diagonal[i] = dot(row, row) + 1 + 1 / (2 * cost[i]);
    }
    std::mt19937 random(seed);
    TrainingResult result;
    // Dual coordinates share weights; update sequentially.
    for (int epoch = 0; epoch < epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), random);
        for (std::size_t i : order) {
            auto row = x.subspan(i * d, d);
            double gradient = y[i] * score(row) - 1 + alpha[i] / (2 * cost[i]);
            double next = std::max(0., alpha[i] - gradient / diagonal[i]);
            float delta = float((next - alpha[i]) * y[i]);
            alpha[i] = next;
#pragma omp simd
            for (std::size_t j = 0; j < d; ++j)
                weights[j] += delta * row[j];
            bias += delta;
        }
        double pg = 0, loss = 0, dual_linear = 0;
        for (std::size_t i = 0; i < n; ++i) {
            double margin = y[i] * score(x.subspan(i * d, d));
            double g = margin - 1 + alpha[i] / (2 * cost[i]);
            pg = std::max(pg, std::abs(alpha[i] == 0 ? std::min(g, 0.) : g));
            double hinge = std::max(0., 1 - margin);
            loss += cost[i] * hinge * hinge;
            dual_linear += alpha[i] - alpha[i] * alpha[i] / (4 * cost[i]);
        }
        double reg = .5 * (dot(weights, weights) + double(bias) * bias);
        result = {epoch + 1, reg + loss, 2 * reg + loss - dual_linear, pg, pg < tolerance};
        if (result.converged)
            break;
    }
    return result;
}
}
