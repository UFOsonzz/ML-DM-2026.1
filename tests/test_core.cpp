#include "detector.hpp"
#include "features.hpp"
#include "math.hpp"
#include <filesystem>
#include <iostream>
#include <random>
using namespace helmet;
void check(bool b, const char *s) {
    if (!b)
        throw std::runtime_error(s);
}
int main() try {
    static_assert(HeadLayout::dimensions == 1764);
    static_assert(HogLayout<128, 128>::dimensions == 8100);
    image::RGBImage<2, 3> rgb{};
    rgb[1][2] = {255, 128, 0};
    auto enlarged = image::resize<4, 6>(rgb);
    check(enlarged[3][5] == rgb[1][2], "resize mapping");
    check(std::abs(image::convert_rgb_to_grey({255, 255, 255}) - 255) < 1e-3,
          "grayscale precision");
    image::Gray flat(64, 64);
    auto zero = describe(flat);
    for (float v : zero)
        check(v == 0, "flat HOG");
    image::Gray gradient(64, 64), inverse(64, 64);
    for (int y = 0; y < 64; ++y)
        for (int x = 0; x < 64; ++x) {
            gradient(y, x) = float(x);
            inverse(y, x) = 63.f - x;
        }
    auto a = describe(gradient), b = describe(inverse);
    for (std::size_t i = 0; i < a.size(); ++i) {
        check(std::isfinite(a[i]), "finite HOG");
        check(std::abs(a[i] - b[i]) < 1e-5, "unsigned orientation");
        check(i % 9 == 0 ? a[i] > 0 : a[i] == 0, "horizontal bins");
    }
    // Check angular wraparound.
    for (int angle = 0; angle < 360; angle += 5) {
        float t = angle * std::numbers::pi_v<float> / 180;
        for (int y = 0; y < 64; ++y)
            for (int x = 0; x < 64; ++x)
                gradient(y, x) = x * std::cos(t) + y * std::sin(t);
        for (float v : describe(gradient))
            check(v >= 0 && std::isfinite(v), "angle wrap");
    }
    image::Gray random_image(96, 88);
    std::mt19937 rng(42);
    for (auto &v : random_image.pixels)
        v = float(rng() % 256);
    HogGrid grid(random_image);
    LinearSVM head(1764);
    for (auto &w : head.weights)
        w = float(int(rng() % 100) - 50) / 100;
    head.bias = .12f;
    HogGrid<HeadLayout, false> reference_grid(random_image);
    HogGrid<HeadLayout, true> lookup_grid(random_image);
    auto reference_feature = reference_grid.window(0, 0), lookup_feature = lookup_grid.window(0, 0);
    for (std::size_t i = 0; i < reference_feature.size(); ++i)
        check(std::abs(reference_feature[i] - lookup_feature[i]) < 2e-6,
              "atan lookup descriptor error bound");
    for (int gy = -255; gy <= 255; ++gy)
        for (int gx = -255; gx <= 255; ++gx) {
            float exact = std::atan2(float(gy), float(gx));
            if (exact < 0)
                exact += std::numbers::pi_v<float>;
            float delta = std::abs(exact - unsigned_angle_lookup(float(gx), float(gy)));
            delta = std::min(delta, std::abs(delta - std::numbers::pi_v<float>));
            check(delta < 5e-7, "atan lookup angle error bound");
        }
    auto f = grid.window(2, 1);
    check(std::abs(grid.score(2, 1, head.weights, head.bias) - head.score(f)) < 1e-4,
          "grid score agrees");
    std::vector<float> x = {2, 1, 3, 2, -2, -1, -3, -2};
    std::vector<int> y = {1, 1, -1, -1};
    LinearSVM svm(2);
    auto result = svm.fit(x, y, 1, 2000, 1e-4f);
    check(result.converged && result.gap < .001, "SVM converges with small duality gap");
    for (int i = 0; i < 4; ++i)
        check(svm.score(std::span(x).subspan(i * 2, 2)) * y[i] > 0, "SVM separates");
    auto path = (std::filesystem::temp_directory_path() / "helmet_test_model.svm").string();
    svm.save(path);
    auto restored = LinearSVM::load(path, 2);
    std::filesystem::remove(path);
    check(restored.weights == svm.weights, "model roundtrip");
    auto boxes =
        nms({{{0, 0, 64, 64}, 2, 1, 1}, {{1, 1, 64, 64}, 1, -1, -1}, {{80, 0, 64, 64}, 1, 1, 1}});
    check(boxes.size() == 2, "class agnostic NMS preserves adjacent people");
    std::vector<Detection> random_boxes;
    for (int i = 0; i < 2500; ++i)
        random_boxes.push_back({{float(int(rng() % 800) - 80), float(int(rng() % 600) - 60),
                                 float(8 + rng() % 256), float(8 + rng() % 256)},
                                float(rng() % 100) / 100,
                                0,
                                0});
    auto ordered = random_boxes;
    std::stable_sort(ordered.begin(), ordered.end(),
                     [](auto &a, auto &b) { return a.head_score > b.head_score; });
    std::vector<Detection> reference_nms;
    for (auto d : ordered) {
        bool keep = true;
        for (auto previous : reference_nms)
            if (iou(d.box, previous.box) > .3f) {
                keep = false;
                break;
            }
        if (keep)
            reference_nms.push_back(d);
    }
    auto indexed = nms(random_boxes);
    check(indexed.size() == reference_nms.size(), "spatial NMS count");
    for (std::size_t i = 0; i < indexed.size(); ++i)
        check(indexed[i].box.x == reference_nms[i].box.x &&
                  indexed[i].box.y == reference_nms[i].box.y &&
                  indexed[i].head_score == reference_nms[i].head_score,
              "spatial NMS preserves exact greedy order");
    image::Gray blank(96, 96);
    LinearSVM positive(1764);
    positive.bias = 1;
    Detector capped{positive, positive, Mode::plain};
    capped.min_head = 32;
    capped.max_head = 64;
    capped.aspect_ratios = {.5f, 1.f};
    capped.max_detections = 3;
    auto limited = capped.run(blank);
    check(limited.size() == 3, "at most three strongest post-NMS boxes");
    check(limited[0].box.w < limited[0].box.h, "rectangular window geometry");
    capped.threshold = 2;
    check(capped.run(blank).empty(), "cap never forces a detection");
    auto levels = pyramid_levels(random_image, 32, 64, 1.2f, std::array<float, 2>{.5f, 1.f});
    check(!levels.empty(), "shared rectangular pyramid");
    for (auto level : levels) {
        auto resized = pyramid_image(random_image, level);
        HogGrid same_grid(resized);
        auto sampled = same_grid.window(1, 0);
        auto direct = same_grid.score(1, 0, head.weights, head.bias);
        check(std::abs(head.score(sampled) - direct) < 1e-4,
              "training grid sample equals scanning score");
        auto box = level.box(1, 0);
        check(std::abs(box.w * level.width / random_image.width - 64) < 1e-4,
              "sample box maps back to grid");
    }
    auto bounded_nms = nms(random_boxes, .3f, 100);
    check(bounded_nms.size() == std::min<std::size_t>(100, indexed.size()), "early-stop NMS count");
    for (std::size_t i = 0; i < bounded_nms.size(); ++i)
        check(bounded_nms[i].box.x == indexed[i].box.x &&
                  bounded_nms[i].box.y == indexed[i].box.y &&
                  bounded_nms[i].head_score == indexed[i].head_score,
              "early-stop NMS preserves exact prefix");
    Matrix<float, 35, 37> mx;
    Matrix<float, 37, 39> my;
    for (auto &v : mx.data)
        v = float(rng() % 10);
    for (auto &v : my.data)
        v = float(rng() % 10);
    auto prod = MatrixOperator<float>::mat_mul(mx, my);
    auto tr = MatrixOperator<float>::transpose(mx);
    for (int i = 0; i < 35; ++i)
        for (int j = 0; j < 39; ++j) {
            float s = 0;
            for (int k = 0; k < 37; ++k)
                s += mx[i][k] * my[k][j];
            check(prod[i][j] == s, "tiled matmul");
        }
    for (int i = 0; i < 35; ++i)
        for (int j = 0; j < 37; ++j)
            check(tr[j][i] == mx[i][j], "rectangular transpose");
    Matrix<float, 70, 71> large;
    Matrix<float, 71, 72> other;
    large.data.fill(1);
    other.data.fill(2);
    auto parallel = MatrixOperator<float>::mat_mul(large, other);
    for (auto v : parallel.data)
        check(v == 142, "parallel output ownership");
    FeatureData data;
    data.y = {1, -1};
    data.x.resize(2 * 1764, .25f);
    auto cache = (std::filesystem::temp_directory_path() / "helmet_features_test.bin").string();
    data.save(cache);
    auto loaded = FeatureData::load(cache);
    std::filesystem::remove(cache);
    check(loaded.x == data.x && loaded.y == data.y, "feature cache roundtrip");
    std::cout << "All numerical, geometry, SVM and matrix tests passed\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
