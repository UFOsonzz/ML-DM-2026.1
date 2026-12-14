#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "dataset.hpp"
#include "metrics.hpp"
#include "model.hpp"

namespace {

using namespace yolo;

struct EvalArgs {
    std::string weights = "runs/yolo_cpp/tiny_yolo_v2_helmet/best.bin";
    std::string data = "data/processed";
    std::string split = "test";
    int batch = 16;
    float conf = 0.05f;
    float iou = 0.45f;
    int limit = 0;
    int threads = 0;
};

EvalArgs parse_args(int argc, char** argv) {
    EvalArgs args;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        auto next_val = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (flag == "--weights") args.weights = next_val(flag);
        else if (flag == "--data") args.data = next_val(flag);
        else if (flag == "--split") args.split = next_val(flag);
        else if (flag == "--batch") args.batch = std::stoi(next_val(flag));
        else if (flag == "--conf") args.conf = std::stof(next_val(flag));
        else if (flag == "--iou") args.iou = std::stof(next_val(flag));
        else if (flag == "--limit") args.limit = std::stoi(next_val(flag));
        else if (flag == "--threads") args.threads = std::stoi(next_val(flag));
        else if (flag == "--help" || flag == "-h") {
            std::cout << "Usage: eval [--weights FILE] [--data DIR] [--split SPLIT] "
                      << "[--batch N] [--conf F] [--iou F] [--limit N] [--threads N]\n";
            std::exit(0);
        } else {
            std::cerr << "Unknown argument: " << flag << "\n";
            std::exit(1);
        }
    }
    return args;
}

}  // namespace

int main(int argc, char** argv) {
    const EvalArgs args = parse_args(argc, argv);
    if (args.threads > 0) {
        set_num_threads(args.threads);
    }
    YoloConfig cfg;
    if (!TinyYOLO::peek_config(args.weights, cfg)) {
        std::cerr << "Failed to read checkpoint header from: " << args.weights << "\n";
        return 1;
    }
    TinyYOLO model(cfg);
    if (!model.load(args.weights)) {
        std::cerr << "Failed to load weights from: " << args.weights << "\n";
        return 1;
    }
    model.set_training(false);

    HelmetDataset ds(cfg);
    if (!ds.load_split(args.data, args.split)) {
        std::cerr << "Failed to load split '" << args.split << "' from: " << args.data << "\n";
        return 1;
    }

    const int total_samples = (args.limit > 0)
        ? std::min(args.limit, static_cast<int>(ds.size()))
        : static_cast<int>(ds.size());
    std::vector<int> indices(static_cast<std::size_t>(total_samples));
    std::iota(indices.begin(), indices.end(), 0);

    std::vector<std::vector<Detection>> preds_per_image;
    std::vector<std::vector<GroundTruthBox>> gts_per_image;
    preds_per_image.reserve(indices.size());
    gts_per_image.reserve(indices.size());

    double infer_ms = 0.0;
    Tensor x_batch;
    std::vector<std::vector<GroundTruthBox>> batch_gts;

    for (std::size_t start = 0; start < indices.size(); start += static_cast<std::size_t>(args.batch)) {
        const std::size_t end = std::min(start + static_cast<std::size_t>(args.batch), indices.size());
        std::vector<int> batch_idx(indices.begin() + static_cast<std::ptrdiff_t>(start),
                                   indices.begin() + static_cast<std::ptrdiff_t>(end));

        ds.get_batch(batch_idx, x_batch, batch_gts, false, false);

        const auto t0 = std::chrono::steady_clock::now();
        const std::array<Tensor, 3> preds = model.forward(x_batch);
        auto batch_dets = decode_predictions(preds, cfg, args.conf);
        for (std::size_t bi = 0; bi < batch_idx.size(); ++bi) {
            preds_per_image.push_back(nms(std::move(batch_dets[bi]), args.iou));
        }
        const auto t1 = std::chrono::steady_clock::now();
        infer_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        for (auto& gts : batch_gts) {
            gts_per_image.push_back(std::move(gts));
        }
    }

    const EvalResult res = compute_map50(preds_per_image, gts_per_image, cfg.num_classes);
    const double ms_per_img = infer_ms / static_cast<double>(total_samples);
    const double fps = ms_per_img > 0.0 ? (1000.0 / ms_per_img) : 0.0;

    static constexpr std::array<const char*, 2> kClassNames = {"helmet", "no-helmet"};
    std::cout << "\n=== EVAL RESULTS (" << args.split << ", n=" << total_samples
              << ", params=" << model.num_parameters() << ") ===\n";
    std::cout << std::fixed << std::setprecision(4)
              << "Precision : " << res.precision << "\n"
              << "Recall    : " << res.recall << "\n"
              << "mAP@0.5   : " << res.map50 << "\n";
    for (int c = 0; c < cfg.num_classes; ++c) {
        const char* cname = (c < 2) ? kClassNames[c] : "class";
        std::cout << std::setprecision(3)
                  << "  [" << c << "] " << std::left << std::setw(10) << cname
                  << " | P=" << res.precision_per_class[c]
                  << " R=" << res.recall_per_class[c]
                  << " AP50=" << res.ap50_per_class[c] << "\n";
    }
    std::cout << std::setprecision(2)
              << "Speed     : " << ms_per_img << " ms/img (" << fps << " FPS)\n";
    return 0;
}
