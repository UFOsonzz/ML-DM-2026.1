#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "layers.hpp"

namespace yolo {

/**
 * Ground-truth bounding box in normalized [0, 1] (cx, cy, w, h) coordinates.
 */
struct GroundTruthBox {
    int cls = 0;
    float cx = 0.0f;
    float cy = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
};

/**
 * Multi-scale anchor-based configuration for TinyYOLO v2 (P3/P4/P5 strides 8, 16, 32).
 */
struct YoloConfig {
    static constexpr int kNumScales = 3;
    static constexpr std::array<int, 3> kStrides = {8, 16, 32};

    int img_size = 320;
    int num_anchors = 3;
    int num_classes = 2;
    std::array<std::array<std::pair<float, float>, 3>, 3> anchors{{
        {{{0.0094f, 0.0187f}, {0.0156f, 0.0312f}, {0.0234f, 0.0453f}}},
        {{{0.0344f, 0.0695f}, {0.0430f, 0.0984f}, {0.0750f, 0.1016f}}},
        {{{0.0578f, 0.1344f}, {0.1484f, 0.1770f}, {0.5813f, 0.6469f}}},
    }};

    [[nodiscard]] int stride(int scale) const { return kStrides[scale]; }
    [[nodiscard]] int grid_size(int scale) const { return img_size / kStrides[scale]; }
    [[nodiscard]] int out_channels() const { return num_anchors * (5 + num_classes); }
};

/**
 * Convolution + BatchNorm2d + LeakyReLU composite block.
 */
struct ConvBNAct {
    Conv2d conv;
    BatchNorm2d bn;
    LeakyReLU act;

    ConvBNAct(int in_c, int out_c, int k, int s, int p, unsigned int seed, float leak = 0.1f)
        : conv(in_c, out_c, k, s, p, false, seed), bn(out_c), act(leak) {}

    Tensor forward(const Tensor& x) {
        return act.forward(bn.forward(conv.forward(x)));
    }

    Tensor backward(const Tensor& dout) {
        return conv.backward(bn.backward(act.backward(dout)));
    }

    void collect_params(std::vector<Param>& out) {
        for (Param& p : conv.parameters()) out.push_back(p);
        for (Param& p : bn.parameters()) out.push_back(p);
    }

    void train_mode(bool is_train) {
        bn.train_mode(is_train);
    }

    void save_state(std::ofstream& ofs) const {
        for (const auto* t : {&conv.weight, &bn.gamma, &bn.beta, &bn.running_mean, &bn.running_var}) {
            ofs.write(reinterpret_cast<const char*>(t->data.data()),
                      static_cast<std::streamsize>(t->data.size() * sizeof(float)));
        }
    }

    bool load_state(std::ifstream& ifs) {
        for (auto* t : {&conv.weight, &bn.gamma, &bn.beta, &bn.running_mean, &bn.running_var}) {
            ifs.read(reinterpret_cast<char*>(t->data.data()),
                     static_cast<std::streamsize>(t->data.size() * sizeof(float)));
            if (!ifs.good()) return false;
        }
        return true;
    }
};

/**
 * Residual block: act(bn(conv2(ConvBNAct(x))) + x).
 */
struct ResBlock {
    ConvBNAct cba1;
    Conv2d conv2;
    BatchNorm2d bn2;
    LeakyReLU act2;

    ResBlock(int channels, unsigned int seed, float leak = 0.1f)
        : cba1(channels, channels, 3, 1, 1, seed, leak),
          conv2(channels, channels, 3, 1, 1, false, seed + 1),
          bn2(channels),
          act2(leak) {}

    Tensor forward(const Tensor& x) {
        Tensor h = bn2.forward(conv2.forward(cba1.forward(x)));
        return act2.forward(add_tensors(h, x));
    }

    Tensor backward(const Tensor& dout) {
        Tensor ds = act2.backward(dout);
        Tensor dx = cba1.backward(conv2.backward(bn2.backward(ds)));
        return add_tensors(dx, ds);
    }

    void collect_params(std::vector<Param>& out) {
        cba1.collect_params(out);
        for (Param& p : conv2.parameters()) out.push_back(p);
        for (Param& p : bn2.parameters()) out.push_back(p);
    }

    void train_mode(bool is_train) {
        cba1.train_mode(is_train);
        bn2.train_mode(is_train);
    }

    void save_state(std::ofstream& ofs) const {
        cba1.save_state(ofs);
        for (const auto* t : {&conv2.weight, &bn2.gamma, &bn2.beta, &bn2.running_mean, &bn2.running_var}) {
            ofs.write(reinterpret_cast<const char*>(t->data.data()),
                      static_cast<std::streamsize>(t->data.size() * sizeof(float)));
        }
    }

    bool load_state(std::ifstream& ifs) {
        if (!cba1.load_state(ifs)) return false;
        for (auto* t : {&conv2.weight, &bn2.gamma, &bn2.beta, &bn2.running_mean, &bn2.running_var}) {
            ifs.read(reinterpret_cast<char*>(t->data.data()),
                     static_cast<std::streamsize>(t->data.size() * sizeof(float)));
            if (!ifs.good()) return false;
        }
        return true;
    }
};

/**
 * 3-scale ResNet + FPN TinyYOLO v2 detector outputting P3 (stride 8), P4 (16), P5 (32).
 */
class TinyYOLO {
public:
    explicit TinyYOLO(YoloConfig cfg = {})
        : cfg_(cfg),
          stem1_(3, 16, 3, 1, 1, 101),
          pool1_(2, 2),
          stem2_(16, 32, 3, 1, 1, 102),
          pool2_(2, 2),
          stage3_conv_(32, 64, 3, 1, 1, 103),
          pool3_(2, 2),
          stage3_res_(64, 104),
          pool4_(2, 2),
          stage4_conv_(64, 128, 3, 1, 1, 106),
          stage4_res_(128, 107),
          pool5_(2, 2),
          stage5_conv_(128, 256, 3, 1, 1, 109),
          stage5_res_(256, 110),
          p5_out_conv_(256, 256, 3, 1, 1, 112),
          head_p5_(256, cfg.out_channels(), 1, 1, 0, true, 113),
          p5_lat_(256, 128, 1, 1, 0, 114),
          p4_fuse_(256, 128, 3, 1, 1, 115),
          head_p4_(128, cfg.out_channels(), 1, 1, 0, true, 116),
          p4_lat_(128, 64, 1, 1, 0, 117),
          p3_fuse_(128, 64, 3, 1, 1, 118),
          head_p3_(64, cfg.out_channels(), 1, 1, 0, true, 119) {
        assert(cfg_.img_size >= 32 && cfg_.img_size % 32 == 0);
        init_head(head_p3_, 64, 119);
        init_head(head_p4_, 128, 116);
        init_head(head_p5_, 256, 113);
    }

    std::array<Tensor, 3> forward(const Tensor& input) {
        const Tensor x1 = pool1_.forward(stem1_.forward(input));
        const Tensor x2 = pool2_.forward(stem2_.forward(x1));
        const Tensor p3 = stage3_res_.forward(pool3_.forward(stage3_conv_.forward(x2)));
        const Tensor p4 = stage4_res_.forward(stage4_conv_.forward(pool4_.forward(p3)));
        const Tensor p5 = stage5_res_.forward(stage5_conv_.forward(pool5_.forward(p4)));

        const Tensor out_p5 = head_p5_.forward(p5_out_conv_.forward(p5));
        const Tensor up5 = up_p5_.forward(p5_lat_.forward(p5));

        const Tensor p4_cat = concat_channels(p4, up5);
        const Tensor p4_fuse_out = p4_fuse_.forward(p4_cat);
        const Tensor out_p4 = head_p4_.forward(p4_fuse_out);
        const Tensor up4 = up_p4_.forward(p4_lat_.forward(p4_fuse_out));

        const Tensor p3_cat = concat_channels(p3, up4);
        const Tensor out_p3 = head_p3_.forward(p3_fuse_.forward(p3_cat));
        return {out_p3, out_p4, out_p5};
    }

    Tensor backward(const std::array<Tensor, 3>& grads) {
        const Tensor g_p3_cat = p3_fuse_.backward(head_p3_.backward(grads[0]));
        Tensor g_p3_from_cat, g_up4;
        split_channels_grad(g_p3_cat, 64, 64, g_p3_from_cat, g_up4);
        const Tensor g_p4_fuse_from_up = p4_lat_.backward(up_p4_.backward(g_up4));

        Tensor g_p4_fuse = head_p4_.backward(grads[1]);
        add_inplace(g_p4_fuse, g_p4_fuse_from_up);
        const Tensor g_p4_cat = p4_fuse_.backward(g_p4_fuse);
        Tensor g_p4_from_cat, g_up5;
        split_channels_grad(g_p4_cat, 128, 128, g_p4_from_cat, g_up5);
        const Tensor g_p5_from_up = p5_lat_.backward(up_p5_.backward(g_up5));

        Tensor g_p5 = p5_out_conv_.backward(head_p5_.backward(grads[2]));
        add_inplace(g_p5, g_p5_from_up);

        Tensor g_p4 = pool5_.backward(stage5_conv_.backward(stage5_res_.backward(g_p5)));
        add_inplace(g_p4, g_p4_from_cat);

        Tensor g_p3 = pool4_.backward(stage4_conv_.backward(stage4_res_.backward(g_p4)));
        add_inplace(g_p3, g_p3_from_cat);

        const Tensor g_x2 = stage3_conv_.backward(pool3_.backward(stage3_res_.backward(g_p3)));
        const Tensor g_x1 = stem2_.backward(pool2_.backward(g_x2));
        return stem1_.backward(pool1_.backward(g_x1));
    }

    std::vector<Param> parameters() {
        std::vector<Param> params;
        stem1_.collect_params(params);
        stem2_.collect_params(params);
        stage3_conv_.collect_params(params);
        stage3_res_.collect_params(params);
        stage4_conv_.collect_params(params);
        stage4_res_.collect_params(params);
        stage5_conv_.collect_params(params);
        stage5_res_.collect_params(params);
        p5_out_conv_.collect_params(params);
        for (Param& p : head_p5_.parameters()) params.push_back(p);
        p5_lat_.collect_params(params);
        p4_fuse_.collect_params(params);
        for (Param& p : head_p4_.parameters()) params.push_back(p);
        p4_lat_.collect_params(params);
        p3_fuse_.collect_params(params);
        for (Param& p : head_p3_.parameters()) params.push_back(p);
        return params;
    }

    void zero_grad() {
        for (Param& p : parameters()) {
            p.tensor->zero_grad();
        }
    }

    void set_training(bool is_train) {
        stem1_.train_mode(is_train);
        stem2_.train_mode(is_train);
        stage3_conv_.train_mode(is_train);
        stage3_res_.train_mode(is_train);
        stage4_conv_.train_mode(is_train);
        stage4_res_.train_mode(is_train);
        stage5_conv_.train_mode(is_train);
        stage5_res_.train_mode(is_train);
        p5_out_conv_.train_mode(is_train);
        p5_lat_.train_mode(is_train);
        p4_fuse_.train_mode(is_train);
        p4_lat_.train_mode(is_train);
        p3_fuse_.train_mode(is_train);
    }

    [[nodiscard]] std::size_t num_parameters() const {
        std::size_t total = 0;
        auto* self = const_cast<TinyYOLO*>(this);
        for (const Param& p : self->parameters()) {
            total += p.tensor->size();
        }
        return total;
    }

    bool save(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs.is_open()) return false;

        const std::uint32_t magic = kCheckpointMagic;
        ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        ofs.write(reinterpret_cast<const char*>(&cfg_.img_size), sizeof(cfg_.img_size));
        ofs.write(reinterpret_cast<const char*>(&cfg_.num_anchors), sizeof(cfg_.num_anchors));
        ofs.write(reinterpret_cast<const char*>(&cfg_.num_classes), sizeof(cfg_.num_classes));
        for (int s = 0; s < YoloConfig::kNumScales; ++s) {
            for (int a = 0; a < cfg_.num_anchors; ++a) {
                ofs.write(reinterpret_cast<const char*>(&cfg_.anchors[s][a].first), sizeof(float));
                ofs.write(reinterpret_cast<const char*>(&cfg_.anchors[s][a].second), sizeof(float));
            }
        }

        stem1_.save_state(ofs);
        stem2_.save_state(ofs);
        stage3_conv_.save_state(ofs);
        stage3_res_.save_state(ofs);
        stage4_conv_.save_state(ofs);
        stage4_res_.save_state(ofs);
        stage5_conv_.save_state(ofs);
        stage5_res_.save_state(ofs);
        p5_out_conv_.save_state(ofs);
        save_head(ofs, head_p5_);
        p5_lat_.save_state(ofs);
        p4_fuse_.save_state(ofs);
        save_head(ofs, head_p4_);
        p4_lat_.save_state(ofs);
        p3_fuse_.save_state(ofs);
        save_head(ofs, head_p3_);
        return ofs.good();
    }

    static bool peek_config(const std::string& path, YoloConfig& out_cfg) {
        std::ifstream ifs(path, std::ios::binary);
        return ifs.is_open() && read_header(ifs, out_cfg);
    }

    bool load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs.is_open()) return false;

        YoloConfig file_cfg;
        if (!read_header(ifs, file_cfg) || file_cfg.img_size != cfg_.img_size ||
            file_cfg.num_anchors != cfg_.num_anchors || file_cfg.num_classes != cfg_.num_classes) {
            return false;
        }
        cfg_.anchors = file_cfg.anchors;

        return stem1_.load_state(ifs) && stem2_.load_state(ifs) &&
               stage3_conv_.load_state(ifs) && stage3_res_.load_state(ifs) &&
               stage4_conv_.load_state(ifs) && stage4_res_.load_state(ifs) &&
               stage5_conv_.load_state(ifs) && stage5_res_.load_state(ifs) &&
               p5_out_conv_.load_state(ifs) && load_head(ifs, head_p5_) &&
               p5_lat_.load_state(ifs) && p4_fuse_.load_state(ifs) &&
               load_head(ifs, head_p4_) && p4_lat_.load_state(ifs) &&
               p3_fuse_.load_state(ifs) && load_head(ifs, head_p3_) && ifs.good();
    }

    [[nodiscard]] const YoloConfig& config() const { return cfg_; }

private:
    static constexpr std::uint32_t kCheckpointMagic = 0x594F4C32u;  // "YOL2"

    void init_head(Conv2d& head, int in_c, unsigned int seed) const {
        head.weight.xavier_init(in_c, cfg_.out_channels(), seed);
        head.bias.fill(0.0f);
        const int stride = 5 + cfg_.num_classes;
        for (int a = 0; a < cfg_.num_anchors; ++a) {
            head.bias.data[a * stride + 4] = -4.5f;
        }
    }

    static void save_head(std::ofstream& ofs, const Conv2d& head) {
        for (const auto* t : {&head.weight, &head.bias}) {
            ofs.write(reinterpret_cast<const char*>(t->data.data()),
                      static_cast<std::streamsize>(t->data.size() * sizeof(float)));
        }
    }

    static bool load_head(std::ifstream& ifs, Conv2d& head) {
        for (auto* t : {&head.weight, &head.bias}) {
            ifs.read(reinterpret_cast<char*>(t->data.data()),
                     static_cast<std::streamsize>(t->data.size() * sizeof(float)));
            if (!ifs.good()) return false;
        }
        return true;
    }

    static bool read_header(std::ifstream& ifs, YoloConfig& out_cfg) {
        std::uint32_t magic = 0;
        YoloConfig file_cfg;
        ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        ifs.read(reinterpret_cast<char*>(&file_cfg.img_size), sizeof(file_cfg.img_size));
        ifs.read(reinterpret_cast<char*>(&file_cfg.num_anchors), sizeof(file_cfg.num_anchors));
        ifs.read(reinterpret_cast<char*>(&file_cfg.num_classes), sizeof(file_cfg.num_classes));
        if (!ifs.good() || magic != kCheckpointMagic || file_cfg.num_anchors != 3) {
            return false;
        }
        for (int s = 0; s < YoloConfig::kNumScales; ++s) {
            for (int a = 0; a < file_cfg.num_anchors; ++a) {
                ifs.read(reinterpret_cast<char*>(&file_cfg.anchors[s][a].first), sizeof(float));
                ifs.read(reinterpret_cast<char*>(&file_cfg.anchors[s][a].second), sizeof(float));
            }
        }
        if (!ifs.good()) return false;
        out_cfg = file_cfg;
        return true;
    }

    YoloConfig cfg_;
    ConvBNAct stem1_;
    MaxPool2d pool1_;
    ConvBNAct stem2_;
    MaxPool2d pool2_;
    ConvBNAct stage3_conv_;
    MaxPool2d pool3_;
    ResBlock stage3_res_;
    MaxPool2d pool4_;
    ConvBNAct stage4_conv_;
    ResBlock stage4_res_;
    MaxPool2d pool5_;
    ConvBNAct stage5_conv_;
    ResBlock stage5_res_;

    ConvBNAct p5_out_conv_;
    Conv2d head_p5_;
    ConvBNAct p5_lat_;
    Upsample2x up_p5_;

    ConvBNAct p4_fuse_;
    Conv2d head_p4_;
    ConvBNAct p4_lat_;
    Upsample2x up_p4_;

    ConvBNAct p3_fuse_;
    Conv2d head_p3_;
};

}  // namespace yolo
