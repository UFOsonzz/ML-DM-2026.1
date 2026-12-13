#include <algorithm>
#include <array>
#include <cctype>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "dataset.hpp"
#include "metrics.hpp"
#include "model.hpp"
#include "stb_image.h"
#include "stb_image_write.h"

namespace {

using namespace yolo;
namespace fs = std::filesystem;

struct PredictArgs {
    std::string weights = "runs/yolo_cpp/tiny_yolo_v2_helmet/best.bin";
    std::string source = "data/processed/images/test";
    std::string out = "runs/yolo_cpp/tiny_yolo_v2_helmet/predictions";
    float conf = 0.25f;
    float iou = 0.45f;
    int limit = 20;
    int threads = 0;
};

PredictArgs parse_args(int argc, char** argv) {
    PredictArgs args;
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
        else if (flag == "--source") args.source = next_val(flag);
        else if (flag == "--out") args.out = next_val(flag);
        else if (flag == "--conf") args.conf = std::stof(next_val(flag));
        else if (flag == "--iou") args.iou = std::stof(next_val(flag));
        else if (flag == "--limit") args.limit = std::stoi(next_val(flag));
        else if (flag == "--threads") args.threads = std::stoi(next_val(flag));
        else if (flag == "--help" || flag == "-h") {
            std::cout << "Usage: predict [--weights FILE] [--source PATH] [--out DIR] "
                      << "[--conf F] [--iou F] [--limit N] [--threads N]\n";
            std::exit(0);
        } else {
            std::cerr << "Unknown argument: " << flag << "\n";
            std::exit(1);
        }
    }
    return args;
}

void draw_rect(unsigned char* rgb, int w, int h, int x1, int y1, int x2, int y2,
               unsigned char r, unsigned char g, unsigned char b, int thickness = 3) {
    x1 = std::clamp(x1, 0, w - 1);
    y1 = std::clamp(y1, 0, h - 1);
    x2 = std::clamp(x2, 0, w - 1);
    y2 = std::clamp(y2, 0, h - 1);

    auto set_px = [&](int px, int py) {
        if (px >= 0 && px < w && py >= 0 && py < h) {
            const std::size_t idx = (static_cast<std::size_t>(py) * w + px) * 3;
            rgb[idx + 0] = r;
            rgb[idx + 1] = g;
            rgb[idx + 2] = b;
        }
    };

    for (int t = 0; t < thickness; ++t) {
        for (int x = x1; x <= x2; ++x) {
            set_px(x, y1 + t);
            set_px(x, y2 - t);
        }
        for (int y = y1; y <= y2; ++y) {
            set_px(x1 + t, y);
            set_px(x2 - t, y);
        }
    }
}

bool is_image_file(const fs::path& p) {
    std::string ext = p.extension().string();
    for (char& ch : ext) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png";
}

}  // namespace

int main(int argc, char** argv) {
    const PredictArgs args = parse_args(argc, argv);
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

    std::vector<fs::path> image_paths;
    const fs::path src(args.source);
    if (fs::is_regular_file(src)) {
        image_paths.push_back(src);
    } else if (fs::is_directory(src)) {
        for (const auto& entry : fs::directory_iterator(src)) {
            if (entry.is_regular_file() && is_image_file(entry.path())) {
                image_paths.push_back(entry.path());
            }
        }
        std::sort(image_paths.begin(), image_paths.end());
        if (args.limit > 0 && static_cast<int>(image_paths.size()) > args.limit) {
            image_paths.resize(static_cast<std::size_t>(args.limit));
        }
    } else {
        std::cerr << "Source not found: " << args.source << "\n";
        return 1;
    }

    fs::create_directories(args.out);
    static constexpr std::array<const char*, 2> kClassNames = {"helmet", "no-helmet"};
    Tensor x(1, 3, cfg.img_size, cfg.img_size);

    for (const fs::path& img_path : image_paths) {
        int orig_w = 0, orig_h = 0;
        if (!load_image_nchw(img_path.string(), cfg.img_size, x.data.data(), false, 1.0f, &orig_w, &orig_h)) {
            continue;
        }

        const std::array<Tensor, 3> preds = model.forward(x);
        auto batch_dets = decode_predictions(preds, cfg, args.conf);
        const std::vector<Detection> dets = nms(std::move(batch_dets[0]), args.iou);

        int w = 0, h = 0, c = 0;
        unsigned char* rgb = stbi_load(img_path.string().c_str(), &w, &h, &c, 3);
        if (!rgb) {
            continue;
        }

        int counts[2] = {0, 0};
        for (const Detection& d : dets) {
            const int x1 = static_cast<int>(d.x1 * static_cast<float>(w));
            const int y1 = static_cast<int>(d.y1 * static_cast<float>(h));
            const int x2 = static_cast<int>(d.x2 * static_cast<float>(w));
            const int y2 = static_cast<int>(d.y2 * static_cast<float>(h));
            const bool is_no_helmet = (d.cls == 1);
            draw_rect(rgb, w, h, x1, y1, x2, y2,
                      is_no_helmet ? 255 : 30,
                      is_no_helmet ? 40 : 210,
                      is_no_helmet ? 40 : 60,
                      3);
            if (d.cls >= 0 && d.cls < 2) {
                ++counts[d.cls];
            }
        }

        const fs::path out_file = fs::path(args.out) / (img_path.stem().string() + ".png");
        stbi_write_png(out_file.string().c_str(), w, h, 3, rgb, w * 3);
        stbi_image_free(rgb);

        std::cout << out_file.filename().string()
                  << " | " << kClassNames[0] << "=" << counts[0]
                  << " " << kClassNames[1] << "=" << counts[1] << "\n";
    }

    std::cout << "Saved " << image_paths.size() << " predictions to " << args.out << "\n";
    return 0;
}
