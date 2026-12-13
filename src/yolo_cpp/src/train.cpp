#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "dataset.hpp"
#include "loss.hpp"
#include "metrics.hpp"
#include "model.hpp"
#include "optimizer.hpp"

namespace {

using namespace yolo;
namespace fs = std::filesystem;

struct TrainArgs {
    std::string data = "data/processed";
    int epochs = 80;
    int batch = 16;
    int imgsz = 320;
    int patience = 20;
    int warmup_epochs = 3;
    int close_mosaic = 10;
    float lr = 1e-3f;
    float min_lr = 1e-5f;
    float weight_decay = 1e-3f;
    std::string out = "runs/yolo_cpp/tiny_yolo_v2_helmet";
    std::string weights_backup = "weights/tiny_yolo_v2_best.bin";
    std::string resume;
    int overfit = 0;
    unsigned int seed = 0;
    int threads = 0;
    bool no_aug = false;
    bool no_mosaic = false;
};

TrainArgs parse_args(int argc, char** argv) {
    TrainArgs args;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        auto next_val = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (flag == "--data") args.data = next_val(flag);
        else if (flag == "--epochs") args.epochs = std::stoi(next_val(flag));
        else if (flag == "--batch") args.batch = std::stoi(next_val(flag));
        else if (flag == "--imgsz") args.imgsz = std::stoi(next_val(flag));
        else if (flag == "--patience") args.patience = std::stoi(next_val(flag));
        else if (flag == "--warmup-epochs") args.warmup_epochs = std::stoi(next_val(flag));
        else if (flag == "--close-mosaic") args.close_mosaic = std::stoi(next_val(flag));
        else if (flag == "--lr") args.lr = std::stof(next_val(flag));
        else if (flag == "--min-lr") args.min_lr = std::stof(next_val(flag));
        else if (flag == "--weight-decay") args.weight_decay = std::stof(next_val(flag));
        else if (flag == "--out") args.out = next_val(flag);
        else if (flag == "--weights-backup") args.weights_backup = next_val(flag);
        else if (flag == "--resume") args.resume = next_val(flag);
        else if (flag == "--overfit") args.overfit = std::stoi(next_val(flag));
        else if (flag == "--seed") args.seed = static_cast<unsigned int>(std::stoul(next_val(flag)));
        else if (flag == "--threads") args.threads = std::stoi(next_val(flag));
        else if (flag == "--no-aug") args.no_aug = true;
        else if (flag == "--no-mosaic") args.no_mosaic = true;
        else if (flag == "--help" || flag == "-h") {
            std::cout << "Usage: train [--data DIR] [--epochs N] [--batch N] [--imgsz N] [--patience N] "
                      << "[--warmup-epochs N] [--close-mosaic N] [--lr F] [--min-lr F] "
                      << "[--weight-decay F] [--out DIR] [--weights-backup FILE] [--resume FILE] "
                      << "[--overfit N] [--seed N] [--threads N] [--no-aug] [--no-mosaic]\n";
            std::exit(0);
        } else {
            std::cerr << "Unknown argument: " << flag << "\n";
            std::exit(1);
        }
    }
    return args;
}

EvalResult evaluate_split(TinyYOLO& model, const YoloLoss& criterion, const HelmetDataset& ds,
                          const std::vector<int>& indices, int batch_size, float& avg_loss) {
    model.set_training(false);
    const YoloConfig& cfg = model.config();

    std::vector<std::vector<Detection>> preds_per_image;
    std::vector<std::vector<GroundTruthBox>> gts_per_image;
    preds_per_image.reserve(indices.size());
    gts_per_image.reserve(indices.size());

    double loss_sum = 0.0;
    Tensor x;
    std::vector<std::vector<GroundTruthBox>> batch_gts;
    for (std::size_t start = 0; start < indices.size(); start += static_cast<std::size_t>(batch_size)) {
        const std::size_t end = std::min(start + static_cast<std::size_t>(batch_size), indices.size());
        std::vector<int> batch_idx(indices.begin() + static_cast<std::ptrdiff_t>(start),
                                   indices.begin() + static_cast<std::ptrdiff_t>(end));

        ds.get_batch(batch_idx, x, batch_gts, false, false);
        std::array<Tensor, 3> preds = model.forward(x);
        const LossBreakdown bd = criterion.forward_and_backward(preds, batch_gts);
        loss_sum += static_cast<double>(bd.total) * static_cast<double>(batch_idx.size());

        auto batch_dets = decode_predictions(preds, cfg, 0.05f);
        for (std::size_t bi = 0; bi < batch_idx.size(); ++bi) {
            preds_per_image.push_back(nms(std::move(batch_dets[bi]), 0.45f));
            gts_per_image.push_back(std::move(batch_gts[bi]));
        }
    }

    avg_loss = indices.empty() ? 0.0f : static_cast<float>(loss_sum / static_cast<double>(indices.size()));
    return compute_map50(preds_per_image, gts_per_image, cfg.num_classes);
}

}  // namespace

int main(int argc, char** argv) {
    const TrainArgs args = parse_args(argc, argv);
    if (args.threads > 0) {
        set_num_threads(args.threads);
    }
    if (args.imgsz < 32 || args.imgsz % 32 != 0) {
        std::cerr << "Invalid --imgsz " << args.imgsz << ": must be a multiple of 32 (>= 32).\n";
        return 1;
    }

    YoloConfig cfg;
    cfg.img_size = args.imgsz;
    TinyYOLO model(cfg);

    if (!args.resume.empty()) {
        if (!model.load(args.resume)) {
            std::cerr << "Failed to load checkpoint: " << args.resume << "\n";
            return 1;
        }
        std::cout << "Resumed weights from: " << args.resume << "\n";
    }

    HelmetDataset train_ds(cfg), val_ds(cfg);
    if (!train_ds.load_split(args.data, "train")) {
        std::cerr << "Failed to load train split from: " << args.data << "\n";
        return 1;
    }

    const bool is_overfit = args.overfit > 0;
    if (!is_overfit && !val_ds.load_split(args.data, "val")) {
        std::cerr << "Failed to load val split from: " << args.data << "\n";
        return 1;
    }

    const std::size_t n_train = is_overfit
        ? static_cast<std::size_t>(std::min(args.overfit, static_cast<int>(train_ds.size())))
        : train_ds.size();
    std::vector<int> train_indices(n_train);
    std::iota(train_indices.begin(), train_indices.end(), 0);

    std::vector<int> val_indices;
    if (!is_overfit) {
        val_indices.resize(val_ds.size());
        std::iota(val_indices.begin(), val_indices.end(), 0);
    }

    fs::create_directories(args.out);
    std::ofstream csv(fs::path(args.out) / "results.csv");
    csv << "epoch,lr,train_loss,box,obj,noobj,cls,val_loss,val_map50,val_precision,val_recall,epoch_sec\n";

    const int steps_per_epoch = std::max(1, static_cast<int>((train_indices.size() + args.batch - 1) / args.batch));
    const int total_steps = args.epochs * steps_per_epoch;
    const int warmup_steps = std::max(0, args.warmup_epochs) * steps_per_epoch;
    const bool use_aug = !is_overfit && !args.no_aug;

    std::cout << "TinyYOLO v2 (3-scale ResNet-FPN) params: " << model.num_parameters()
              << " | imgsz=" << cfg.img_size
              << " (grids=" << cfg.grid_size(0) << "," << cfg.grid_size(1) << "," << cfg.grid_size(2) << ")"
              << " | train_samples=" << train_indices.size()
              << " | val_samples=" << (is_overfit ? train_indices.size() : val_indices.size())
              << " | epochs=" << args.epochs
              << " | batch=" << args.batch
              << " | patience=" << args.patience
              << " | warmup=" << args.warmup_epochs
              << " | close_mosaic=" << args.close_mosaic
              << " | lr=" << args.lr << "->" << args.min_lr
              << " | weight_decay=" << args.weight_decay
              << " | threads=" << get_num_threads()
              << " | aug=" << (use_aug ? (args.no_mosaic ? "affine" : "mosaic+affine") : "off")
              << "\n" << std::flush;

    YoloLoss criterion(cfg);
    AdamW optimizer(model.parameters(), args.lr, 0.9f, 0.999f, 1e-8f, args.weight_decay);
    std::mt19937 rng(args.seed);

    int global_step = 0;
    float best_map50 = -1.0f;
    int epochs_no_improve = 0;
    Tensor x_batch;
    std::vector<std::vector<GroundTruthBox>> batch_gts;

    for (int epoch = 1; epoch <= args.epochs; ++epoch) {
        const auto t0 = std::chrono::steady_clock::now();
        model.set_training(true);

        const bool mosaic_now =
            use_aug && !args.no_mosaic && (epoch <= std::max(0, args.epochs - args.close_mosaic));
        if (use_aug && !args.no_mosaic && args.close_mosaic > 0 &&
            epoch == args.epochs - args.close_mosaic + 1) {
            std::cout << "Closing mosaic augmentation at epoch " << epoch << "\n" << std::flush;
        }

        std::vector<int> shuffled = train_indices;
        if (!is_overfit) {
            std::shuffle(shuffled.begin(), shuffled.end(), rng);
        }

        double sum_total = 0.0, sum_coord = 0.0, sum_obj = 0.0, sum_noobj = 0.0, sum_cls = 0.0;
        std::size_t seen = 0;

        for (std::size_t start = 0; start < shuffled.size(); start += static_cast<std::size_t>(args.batch)) {
            const std::size_t end = std::min(start + static_cast<std::size_t>(args.batch), shuffled.size());
            std::vector<int> batch_idx(shuffled.begin() + static_cast<std::ptrdiff_t>(start),
                                       shuffled.begin() + static_cast<std::ptrdiff_t>(end));

            optimizer.set_lr(warmup_cosine_lr(global_step++, warmup_steps, total_steps, args.lr, args.min_lr));
            optimizer.zero_grad();

            train_ds.get_batch(batch_idx, x_batch, batch_gts, use_aug, mosaic_now, &rng);
            std::array<Tensor, 3> preds = model.forward(x_batch);
            const LossBreakdown bd = criterion.forward_and_backward(preds, batch_gts);

            std::array<Tensor, 3> grad_outs;
            for (int s = 0; s < YoloConfig::kNumScales; ++s) {
                grad_outs[s] = Tensor(preds[s].n, preds[s].c, preds[s].h, preds[s].w);
                grad_outs[s].data = std::move(preds[s].grad);
            }
            model.backward(grad_outs);
            optimizer.step();

            const double w = static_cast<double>(batch_idx.size());
            sum_total += static_cast<double>(bd.total) * w;
            sum_coord += static_cast<double>(bd.coord) * w;
            sum_obj += static_cast<double>(bd.obj) * w;
            sum_noobj += static_cast<double>(bd.noobj) * w;
            sum_cls += static_cast<double>(bd.cls) * w;
            seen += batch_idx.size();
        }

        const double inv_seen = 1.0 / static_cast<double>(seen);
        const float tr_loss = static_cast<float>(sum_total * inv_seen);
        const float tr_coord = static_cast<float>(sum_coord * inv_seen);
        const float tr_obj = static_cast<float>(sum_obj * inv_seen);
        const float tr_noobj = static_cast<float>(sum_noobj * inv_seen);
        const float tr_cls = static_cast<float>(sum_cls * inv_seen);

        const bool run_eval = !is_overfit || (epoch % 10 == 0) || (epoch == args.epochs);
        float val_loss = 0.0f;
        EvalResult eval_res;
        if (run_eval) {
            eval_res = is_overfit
                ? evaluate_split(model, criterion, train_ds, train_indices, args.batch, val_loss)
                : evaluate_split(model, criterion, val_ds, val_indices, args.batch, val_loss);
        }

        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();

        if (!is_overfit || run_eval) {
            model.save((fs::path(args.out) / "last.bin").string());
        }
        if (run_eval) {
            if (eval_res.map50 > best_map50) {
                best_map50 = eval_res.map50;
                epochs_no_improve = 0;
                model.save((fs::path(args.out) / "best.bin").string());
                if (!is_overfit && !args.weights_backup.empty()) {
                    const fs::path backup_path(args.weights_backup);
                    if (backup_path.has_parent_path()) {
                        fs::create_directories(backup_path.parent_path());
                    }
                    model.save(backup_path.string());
                }
            } else {
                ++epochs_no_improve;
            }
        }

        csv << epoch << "," << optimizer.lr() << "," << tr_loss << "," << tr_coord << ","
            << tr_obj << "," << tr_noobj << "," << tr_cls << "," << val_loss << ","
            << eval_res.map50 << "," << eval_res.precision << "," << eval_res.recall << ","
            << sec << "\n" << std::flush;

        if (!is_overfit || epoch == 1 || epoch % 5 == 0 || run_eval) {
            std::cout << "Epoch " << std::setw(2) << epoch << "/" << args.epochs
                      << " | lr=" << std::scientific << std::setprecision(2) << optimizer.lr()
                      << std::fixed << std::setprecision(4)
                      << " | loss=" << tr_loss
                      << " (box=" << tr_coord << " obj=" << tr_obj << " no=" << tr_noobj << " cls=" << tr_cls << ")";
            if (run_eval) {
                std::cout << " | " << (is_overfit ? "overfit" : "val")
                          << "_loss=" << val_loss
                          << " mAP@0.5=" << eval_res.map50
                          << " P=" << eval_res.precision << " R=" << eval_res.recall;
            }
            std::cout << " | " << std::setprecision(1) << sec << "s\n" << std::flush;
        }

        if (!is_overfit && args.patience > 0 && epochs_no_improve >= args.patience) {
            std::cout << "Early stopping triggered at epoch " << epoch
                      << " (no val mAP@0.5 improvement for " << args.patience << " epochs).\n";
            break;
        }
    }

    std::cout << "\nTraining finished. Best mAP@0.5=" << std::fixed << std::setprecision(4)
              << best_map50 << " -> " << (fs::path(args.out) / "best.bin").string() << "\n";
    return 0;
}
