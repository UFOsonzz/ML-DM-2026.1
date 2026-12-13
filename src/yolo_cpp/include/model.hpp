#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "layers.hpp"

namespace yolo {

/**
 * Output grid configuration for TinyYOLO.
 */
struct YoloConfig {
    int img_size = 320;
    int grid_size = 10;
    int num_boxes = 2;
    int num_classes = 2;

    [[nodiscard]] int out_channels() const {
        return num_boxes * 5 + num_classes;
    }
};

/**
 * Pure-convolutional TinyYOLO network (6 ConvBlocks + 1x1 Detection Head).
 */
class TinyYOLO {
public:
    explicit TinyYOLO(YoloConfig cfg = {}) : cfg_(cfg) {
        assert(cfg_.img_size == cfg_.grid_size * 32);

        add_conv_block(3, 16, true, 101);
        add_conv_block(16, 32, true, 102);
        add_conv_block(32, 64, true, 103);
        add_conv_block(64, 128, true, 104);
        add_conv_block(128, 256, true, 105);
        add_conv_block(256, 256, false, 106);

        auto head = std::make_unique<Conv2d>(256, cfg_.out_channels(), 1, 1, 0, true, 107);
        head->weight.xavier_init(256, cfg_.out_channels(), 107);
        layers_.push_back(std::move(head));
    }

    Tensor forward(const Tensor& input) {
        Tensor x = input;
        for (auto& layer : layers_) {
            x = layer->forward(x);
        }
        return x;
    }

    void backward(const Tensor& grad_output) {
        Tensor grad = grad_output;
        for (auto it = layers_.rbegin(); it != layers_.rend(); ++it) {
            grad = (*it)->backward(grad);
        }
    }

    std::vector<Param> parameters() {
        std::vector<Param> params;
        for (auto& layer : layers_) {
            for (Param& p : layer->parameters()) {
                params.push_back(p);
            }
        }
        return params;
    }

    void zero_grad() {
        for (auto& layer : layers_) {
            for (Param& p : layer->parameters()) {
                p.tensor->zero_grad();
            }
        }
    }

    void set_training(bool is_train) {
        for (auto& layer : layers_) {
            layer->train_mode(is_train);
        }
    }

    [[nodiscard]] std::size_t num_parameters() const {
        std::size_t total = 0;
        for (const auto& layer : layers_) {
            for (const Param& p : layer->parameters()) {
                total += p.tensor->size();
            }
        }
        return total;
    }

    bool save(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs.is_open()) {
            return false;
        }

        const std::uint32_t magic = kCheckpointMagic;
        ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        ofs.write(reinterpret_cast<const char*>(&cfg_.img_size), sizeof(cfg_.img_size));
        ofs.write(reinterpret_cast<const char*>(&cfg_.grid_size), sizeof(cfg_.grid_size));
        ofs.write(reinterpret_cast<const char*>(&cfg_.num_boxes), sizeof(cfg_.num_boxes));
        ofs.write(reinterpret_cast<const char*>(&cfg_.num_classes), sizeof(cfg_.num_classes));

        for (const auto& layer : layers_) {
            for (const Param& p : layer->parameters()) {
                write_floats(ofs, p.tensor->data);
            }
            if (const auto* bn = dynamic_cast<const BatchNorm2d*>(layer.get())) {
                write_floats(ofs, bn->running_mean.data);
                write_floats(ofs, bn->running_var.data);
            }
        }
        return ofs.good();
    }

    static bool peek_config(const std::string& path, YoloConfig& out_cfg) {
        std::ifstream ifs(path, std::ios::binary);
        return ifs.is_open() && read_header(ifs, out_cfg);
    }

    bool load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs.is_open()) {
            return false;
        }

        YoloConfig file_cfg;
        if (!read_header(ifs, file_cfg) ||
            file_cfg.img_size != cfg_.img_size || file_cfg.grid_size != cfg_.grid_size ||
            file_cfg.num_boxes != cfg_.num_boxes || file_cfg.num_classes != cfg_.num_classes) {
            return false;
        }

        for (auto& layer : layers_) {
            for (Param& p : layer->parameters()) {
                if (!read_floats(ifs, p.tensor->data)) {
                    return false;
                }
            }
            if (auto* bn = dynamic_cast<BatchNorm2d*>(layer.get())) {
                if (!read_floats(ifs, bn->running_mean.data) || !read_floats(ifs, bn->running_var.data)) {
                    return false;
                }
            }
        }
        return ifs.good();
    }

    [[nodiscard]] const YoloConfig& config() const { return cfg_; }

private:
    static constexpr std::uint32_t kCheckpointMagic = 0x594F4C4Fu;  // "YOLO"

    static bool read_header(std::ifstream& ifs, YoloConfig& out_cfg) {
        std::uint32_t magic = 0;
        YoloConfig file_cfg;
        ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        ifs.read(reinterpret_cast<char*>(&file_cfg.img_size), sizeof(file_cfg.img_size));
        ifs.read(reinterpret_cast<char*>(&file_cfg.grid_size), sizeof(file_cfg.grid_size));
        ifs.read(reinterpret_cast<char*>(&file_cfg.num_boxes), sizeof(file_cfg.num_boxes));
        ifs.read(reinterpret_cast<char*>(&file_cfg.num_classes), sizeof(file_cfg.num_classes));
        if (!ifs.good() || magic != kCheckpointMagic) {
            return false;
        }
        out_cfg = file_cfg;
        return true;
    }

    void add_conv_block(int in_c, int out_c, bool with_pool, unsigned int seed) {
        layers_.push_back(std::make_unique<Conv2d>(in_c, out_c, 3, 1, 1, false, seed));
        layers_.push_back(std::make_unique<BatchNorm2d>(out_c));
        layers_.push_back(std::make_unique<LeakyReLU>(0.1f));
        if (with_pool) {
            layers_.push_back(std::make_unique<MaxPool2d>(2, 2));
        }
    }

    static void write_floats(std::ofstream& ofs, const std::vector<float>& buf) {
        ofs.write(reinterpret_cast<const char*>(buf.data()),
                  static_cast<std::streamsize>(buf.size() * sizeof(float)));
    }

    static bool read_floats(std::ifstream& ifs, std::vector<float>& buf) {
        ifs.read(reinterpret_cast<char*>(buf.data()),
                 static_cast<std::streamsize>(buf.size() * sizeof(float)));
        return ifs.good();
    }

    YoloConfig cfg_;
    std::vector<std::unique_ptr<Layer>> layers_;
};

}  // namespace yolo
