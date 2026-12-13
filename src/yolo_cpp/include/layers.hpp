#pragma once

#include <cassert>
#include <cmath>
#include <limits>
#include <vector>

#ifdef USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

#include "tensor.hpp"

namespace yolo {

/**
 * Row-major matrix multiply: C = alpha * op(A) * op(B) + beta * C.
 * Uses Apple Accelerate (cblas_sgemm) on macOS, with a portable Pure C++ fallback.
 */
inline void sgemm(bool trans_a, bool trans_b, int M, int N, int K,
                  float alpha, const float* A, int lda, const float* B, int ldb,
                  float beta, float* C, int ldc) {
#ifdef USE_ACCELERATE
    cblas_sgemm(CblasRowMajor,
                trans_a ? CblasTrans : CblasNoTrans,
                trans_b ? CblasTrans : CblasNoTrans,
                M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
#else
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            C[i * ldc + j] = (beta == 0.0f) ? 0.0f : beta * C[i * ldc + j];
        }
    }
    if (!trans_a && !trans_b) {
        for (int i = 0; i < M; ++i) {
            for (int k = 0; k < K; ++k) {
                const float a_ik = alpha * A[i * lda + k];
                for (int j = 0; j < N; ++j) {
                    C[i * ldc + j] += a_ik * B[k * ldb + j];
                }
            }
        }
    } else if (!trans_a && trans_b) {
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    sum += A[i * lda + k] * B[j * ldb + k];
                }
                C[i * ldc + j] += alpha * sum;
            }
        }
    } else if (trans_a && !trans_b) {
        for (int k = 0; k < K; ++k) {
            for (int i = 0; i < M; ++i) {
                const float a_ki = alpha * A[k * lda + i];
                for (int j = 0; j < N; ++j) {
                    C[i * ldc + j] += a_ki * B[k * ldb + j];
                }
            }
        }
    } else {
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    sum += A[k * lda + i] * B[j * ldb + k];
                }
                C[i * ldc + j] += alpha * sum;
            }
        }
    }
#endif
}

struct Param {
    Tensor* tensor = nullptr;
};

class Layer {
public:
    virtual ~Layer() = default;

    virtual Tensor forward(const Tensor& input) = 0;
    virtual Tensor backward(const Tensor& grad_output) = 0;

    virtual std::vector<Param> parameters() { return {}; }
    virtual void train_mode([[maybe_unused]] bool is_train) {}
};

/**
 * 2D convolution layer implemented via im2col/col2im + sgemm.
 */
class Conv2d : public Layer {
public:
    Tensor weight;
    Tensor bias;

    Conv2d(int in_c, int out_c, int kernel_size, int stride = 1, int padding = 0,
           bool use_bias = true, unsigned int seed = 42)
        : weight(out_c, in_c, kernel_size, kernel_size),
          bias(use_bias ? Tensor(1, out_c, 1, 1) : Tensor()),
          in_c_(in_c), out_c_(out_c), kernel_size_(kernel_size),
          stride_(stride), padding_(padding), use_bias_(use_bias) {
        weight.kaiming_init(in_c * kernel_size * kernel_size, seed);
    }

    Tensor forward(const Tensor& input) override {
        assert(input.c == in_c_);
        const int out_h = (input.h + 2 * padding_ - kernel_size_) / stride_ + 1;
        const int out_w = (input.w + 2 * padding_ - kernel_size_) / stride_ + 1;
        assert(out_h > 0 && out_w > 0);

        cached_input_ = input;
        Tensor out(input.n, out_c_, out_h, out_w);

        const int k_col = in_c_ * kernel_size_ * kernel_size_;
        const int n_col = out_h * out_w;
        const std::size_t in_img_stride = static_cast<std::size_t>(in_c_) * input.h * input.w;
        const std::size_t col_img_stride = static_cast<std::size_t>(k_col) * n_col;
        const std::size_t out_img_stride = static_cast<std::size_t>(out_c_) * n_col;
        cached_col_.resize(static_cast<std::size_t>(input.n) * col_img_stride);

        for (int ni = 0; ni < input.n; ++ni) {
            const float* in_ptr = input.data.data() + static_cast<std::size_t>(ni) * in_img_stride;
            float* col_ptr = cached_col_.data() + static_cast<std::size_t>(ni) * col_img_stride;
            float* out_ptr = out.data.data() + static_cast<std::size_t>(ni) * out_img_stride;

            im2col(in_ptr, in_c_, input.h, input.w, kernel_size_, stride_, padding_, col_ptr);
            sgemm(false, false, out_c_, n_col, k_col,
                  1.0f, weight.data.data(), k_col, col_ptr, n_col,
                  0.0f, out_ptr, n_col);

            if (use_bias_) {
                for (int oc = 0; oc < out_c_; ++oc) {
                    const float b = bias.data[oc];
                    float* row_ptr = out_ptr + static_cast<std::size_t>(oc) * n_col;
                    for (int s = 0; s < n_col; ++s) {
                        row_ptr[s] += b;
                    }
                }
            }
        }

        return out;
    }

    Tensor backward(const Tensor& grad_output) override {
        assert(grad_output.n == cached_input_.n);
        assert(grad_output.c == out_c_);
        const int out_h = grad_output.h;
        const int out_w = grad_output.w;
        const int k_col = in_c_ * kernel_size_ * kernel_size_;
        const int n_col = out_h * out_w;
        const std::size_t in_img_stride = static_cast<std::size_t>(in_c_) * cached_input_.h * cached_input_.w;
        const std::size_t col_img_stride = static_cast<std::size_t>(k_col) * n_col;
        const std::size_t out_img_stride = static_cast<std::size_t>(out_c_) * n_col;

        Tensor grad_input(cached_input_.n, in_c_, cached_input_.h, cached_input_.w);
        std::vector<float> grad_col(col_img_stride, 0.0f);

        for (int ni = 0; ni < cached_input_.n; ++ni) {
            const float* dy_ptr = grad_output.data.data() + static_cast<std::size_t>(ni) * out_img_stride;
            const float* col_ptr = cached_col_.data() + static_cast<std::size_t>(ni) * col_img_stride;
            float* dx_ptr = grad_input.data.data() + static_cast<std::size_t>(ni) * in_img_stride;

            if (use_bias_) {
                for (int oc = 0; oc < out_c_; ++oc) {
                    const float* row_ptr = dy_ptr + static_cast<std::size_t>(oc) * n_col;
                    float sum = 0.0f;
                    for (int s = 0; s < n_col; ++s) {
                        sum += row_ptr[s];
                    }
                    bias.grad[oc] += sum;
                }
            }

            sgemm(false, true, out_c_, k_col, n_col,
                  1.0f, dy_ptr, n_col, col_ptr, n_col,
                  1.0f, weight.grad.data(), k_col);

            sgemm(true, false, k_col, n_col, out_c_,
                  1.0f, weight.data.data(), k_col, dy_ptr, n_col,
                  0.0f, grad_col.data(), n_col);

            col2im(grad_col.data(), in_c_, cached_input_.h, cached_input_.w,
                   kernel_size_, stride_, padding_, dx_ptr);
        }

        return grad_input;
    }

    std::vector<Param> parameters() override {
        if (use_bias_) {
            return {Param{&weight}, Param{&bias}};
        }
        return {Param{&weight}};
    }

    static void im2col(const float* data_im, int channels, int height, int width,
                       int kernel_size, int stride, int padding, float* data_col) {
        const int out_h = (height + 2 * padding - kernel_size) / stride + 1;
        const int out_w = (width + 2 * padding - kernel_size) / stride + 1;
        const int channels_col = channels * kernel_size * kernel_size;

        for (int c_col = 0; c_col < channels_col; ++c_col) {
            const int kw = c_col % kernel_size;
            const int kh = (c_col / kernel_size) % kernel_size;
            const int ci = c_col / (kernel_size * kernel_size);
            for (int oh = 0; oh < out_h; ++oh) {
                const int ih = oh * stride - padding + kh;
                for (int ow = 0; ow < out_w; ++ow) {
                    const int iw = ow * stride - padding + kw;
                    const std::size_t col_idx =
                        (static_cast<std::size_t>(c_col) * out_h + oh) * out_w + ow;
                    if (ih >= 0 && ih < height && iw >= 0 && iw < width) {
                        const std::size_t im_idx =
                            (static_cast<std::size_t>(ci) * height + ih) * width + iw;
                        data_col[col_idx] = data_im[im_idx];
                    } else {
                        data_col[col_idx] = 0.0f;
                    }
                }
            }
        }
    }

    static void col2im(const float* data_col, int channels, int height, int width,
                       int kernel_size, int stride, int padding, float* data_im) {
        const int out_h = (height + 2 * padding - kernel_size) / stride + 1;
        const int out_w = (width + 2 * padding - kernel_size) / stride + 1;
        const int channels_col = channels * kernel_size * kernel_size;

        for (int c_col = 0; c_col < channels_col; ++c_col) {
            const int kw = c_col % kernel_size;
            const int kh = (c_col / kernel_size) % kernel_size;
            const int ci = c_col / (kernel_size * kernel_size);
            for (int oh = 0; oh < out_h; ++oh) {
                const int ih = oh * stride - padding + kh;
                for (int ow = 0; ow < out_w; ++ow) {
                    const int iw = ow * stride - padding + kw;
                    if (ih >= 0 && ih < height && iw >= 0 && iw < width) {
                        const std::size_t col_idx =
                            (static_cast<std::size_t>(c_col) * out_h + oh) * out_w + ow;
                        const std::size_t im_idx =
                            (static_cast<std::size_t>(ci) * height + ih) * width + iw;
                        data_im[im_idx] += data_col[col_idx];
                    }
                }
            }
        }
    }

    [[nodiscard]] int in_channels() const { return in_c_; }
    [[nodiscard]] int out_channels() const { return out_c_; }
    [[nodiscard]] int kernel_size() const { return kernel_size_; }
    [[nodiscard]] int stride() const { return stride_; }
    [[nodiscard]] int padding() const { return padding_; }

private:
    int in_c_ = 0;
    int out_c_ = 0;
    int kernel_size_ = 0;
    int stride_ = 1;
    int padding_ = 0;
    bool use_bias_ = true;
    Tensor cached_input_;
    std::vector<float> cached_col_;
};

class BatchNorm2d : public Layer {
public:
    Tensor gamma;
    Tensor beta;
    Tensor running_mean;
    Tensor running_var;

    explicit BatchNorm2d(int num_features, float eps = 1e-5f, float momentum = 0.1f)
        : gamma(1, num_features, 1, 1), beta(1, num_features, 1, 1),
          running_mean(1, num_features, 1, 1), running_var(1, num_features, 1, 1),
          num_features_(num_features), eps_(eps), momentum_(momentum) {
        gamma.fill(1.0f);
        running_var.fill(1.0f);
    }

    Tensor forward(const Tensor& input) override {
        assert(input.c == num_features_);
        Tensor out(input.n, input.c, input.h, input.w);
        const int spatial = input.h * input.w;
        const float m = static_cast<float>(input.n * spatial);
        assert(m > 0.0f);

        if (is_train_) {
            cached_x_hat_ = Tensor(input.n, input.c, input.h, input.w);
            cached_inv_std_.assign(static_cast<std::size_t>(num_features_), 0.0f);

            for (int ci = 0; ci < num_features_; ++ci) {
                float sum = 0.0f;
                for (int ni = 0; ni < input.n; ++ni) {
                    for (int hi = 0; hi < input.h; ++hi) {
                        for (int wi = 0; wi < input.w; ++wi) {
                            sum += input.at(ni, ci, hi, wi);
                        }
                    }
                }
                const float mean = sum / m;

                float var_sum = 0.0f;
                for (int ni = 0; ni < input.n; ++ni) {
                    for (int hi = 0; hi < input.h; ++hi) {
                        for (int wi = 0; wi < input.w; ++wi) {
                            const float diff = input.at(ni, ci, hi, wi) - mean;
                            var_sum += diff * diff;
                        }
                    }
                }
                const float var = var_sum / m;
                const float inv_std = 1.0f / std::sqrt(var + eps_);
                cached_inv_std_[ci] = inv_std;

                running_mean.data[ci] = (1.0f - momentum_) * running_mean.data[ci] + momentum_ * mean;
                running_var.data[ci] = (1.0f - momentum_) * running_var.data[ci] + momentum_ * var;

                const float g = gamma.data[ci];
                const float b = beta.data[ci];
                for (int ni = 0; ni < input.n; ++ni) {
                    for (int hi = 0; hi < input.h; ++hi) {
                        for (int wi = 0; wi < input.w; ++wi) {
                            const std::size_t idx = input.index(ni, ci, hi, wi);
                            const float x_hat = (input.data[idx] - mean) * inv_std;
                            cached_x_hat_.data[idx] = x_hat;
                            out.data[idx] = g * x_hat + b;
                        }
                    }
                }
            }
        } else {
            for (int ci = 0; ci < num_features_; ++ci) {
                const float mean = running_mean.data[ci];
                const float inv_std = 1.0f / std::sqrt(running_var.data[ci] + eps_);
                const float g = gamma.data[ci];
                const float b = beta.data[ci];
                for (int ni = 0; ni < input.n; ++ni) {
                    for (int hi = 0; hi < input.h; ++hi) {
                        for (int wi = 0; wi < input.w; ++wi) {
                            const std::size_t idx = input.index(ni, ci, hi, wi);
                            out.data[idx] = g * ((input.data[idx] - mean) * inv_std) + b;
                        }
                    }
                }
            }
        }

        return out;
    }

    Tensor backward(const Tensor& grad_output) override {
        assert(grad_output.n == cached_x_hat_.n);
        assert(grad_output.c == cached_x_hat_.c);
        assert(grad_output.h == cached_x_hat_.h);
        assert(grad_output.w == cached_x_hat_.w);

        Tensor grad_input(grad_output.n, grad_output.c, grad_output.h, grad_output.w);
        const float m = static_cast<float>(grad_output.n * grad_output.h * grad_output.w);

        for (int ci = 0; ci < num_features_; ++ci) {
            float dbeta = 0.0f;
            float dgamma = 0.0f;
            for (int ni = 0; ni < grad_output.n; ++ni) {
                for (int hi = 0; hi < grad_output.h; ++hi) {
                    for (int wi = 0; wi < grad_output.w; ++wi) {
                        const std::size_t idx = grad_output.index(ni, ci, hi, wi);
                        const float dy = grad_output.data[idx];
                        dbeta += dy;
                        dgamma += dy * cached_x_hat_.data[idx];
                    }
                }
            }

            beta.grad[ci] += dbeta;
            gamma.grad[ci] += dgamma;

            const float scale = (gamma.data[ci] * cached_inv_std_[ci]) / m;
            for (int ni = 0; ni < grad_output.n; ++ni) {
                for (int hi = 0; hi < grad_output.h; ++hi) {
                    for (int wi = 0; wi < grad_output.w; ++wi) {
                        const std::size_t idx = grad_output.index(ni, ci, hi, wi);
                        const float dy = grad_output.data[idx];
                        const float x_hat = cached_x_hat_.data[idx];
                        grad_input.data[idx] = scale * (m * dy - dbeta - x_hat * dgamma);
                    }
                }
            }
        }

        return grad_input;
    }

    std::vector<Param> parameters() override {
        return {Param{&gamma}, Param{&beta}};
    }

    void train_mode(bool is_train) override { is_train_ = is_train; }

    [[nodiscard]] int num_features() const { return num_features_; }
    [[nodiscard]] float eps() const { return eps_; }
    [[nodiscard]] float momentum() const { return momentum_; }
    [[nodiscard]] bool is_training() const { return is_train_; }

private:
    int num_features_ = 0;
    float eps_ = 1e-5f;
    float momentum_ = 0.1f;
    bool is_train_ = true;
    Tensor cached_x_hat_;
    std::vector<float> cached_inv_std_;
};

/**
 * LeakyReLU: f(x) = x > 0 ? x : alpha * x.
 */
class LeakyReLU : public Layer {
public:
    explicit LeakyReLU(float alpha = 0.1f) : alpha_(alpha) {}

    Tensor forward(const Tensor& input) override {
        Tensor out(input.n, input.c, input.h, input.w);
        cached_input_ = input;

        for (std::size_t i = 0; i < out.data.size(); ++i) {
            out.data[i] = (input.data[i] > 0.0f) ? input.data[i] : alpha_ * input.data[i];
        }
        return out;
    }

    Tensor backward(const Tensor& grad_output) override {
        Tensor grad_input(cached_input_.n, cached_input_.c, cached_input_.h, cached_input_.w);
        assert(grad_input.data.size() == grad_output.data.size());

        for (std::size_t i = 0; i < grad_input.size(); ++i) {
            grad_input.data[i] = (cached_input_.data[i] > 0.0f)
                ? grad_output.data[i]
                : alpha_ * grad_output.data[i];
        }
        return grad_input;
    }

    [[nodiscard]] float alpha() const { return alpha_; }

private:
    float alpha_ = 0.1f;
    Tensor cached_input_;
};

class MaxPool2d : public Layer {
public:
    explicit MaxPool2d(int kernel_size = 2, int stride = 2)
        : kernel_size_(kernel_size), stride_(stride) {}

    Tensor forward(const Tensor& input) override {
        cached_in_h_ = input.h;
        cached_in_w_ = input.w;

        const int out_h = (input.h - kernel_size_) / stride_ + 1;
        const int out_w = (input.w - kernel_size_) / stride_ + 1;
        Tensor out(input.n, input.c, out_h, out_w);
        argmax_indices_.resize(out.size());

        for (int ni = 0; ni < input.n; ++ni) {
            for (int ci = 0; ci < input.c; ++ci) {
                for (int oh = 0; oh < out.h; ++oh) {
                    for (int ow = 0; ow < out.w; ++ow) {
                        float best_val = -std::numeric_limits<float>::infinity();
                        int best_idx = 0;
                        for (int kh = 0; kh < kernel_size_; ++kh) {
                            for (int kw = 0; kw < kernel_size_; ++kw) {
                                const std::size_t in_idx = input.index(ni, ci, oh * stride_ + kh, ow * stride_ + kw);
                                if (input.data[in_idx] > best_val) {
                                    best_val = input.data[in_idx];
                                    best_idx = static_cast<int>(in_idx);
                                }
                            }
                        }
                        const std::size_t out_idx = out.index(ni, ci, oh, ow);
                        out.data[out_idx] = best_val;
                        argmax_indices_[out_idx] = best_idx;
                    }
                }
            }
        }
        return out;
    }

    Tensor backward(const Tensor& grad_output) override {
        Tensor grad_input(grad_output.n, grad_output.c, cached_in_h_, cached_in_w_);
        for (std::size_t i = 0; i < grad_output.size(); ++i) {
            grad_input.data[argmax_indices_[i]] += grad_output.data[i];
        }
        return grad_input;
    }

    [[nodiscard]] int kernel_size() const { return kernel_size_; }
    [[nodiscard]] int stride() const { return stride_; }

private:
    int kernel_size_ = 2;
    int stride_ = 2;
    int cached_in_h_ = 0;
    int cached_in_w_ = 0;
    std::vector<int> argmax_indices_;
};

}  // namespace yolo
