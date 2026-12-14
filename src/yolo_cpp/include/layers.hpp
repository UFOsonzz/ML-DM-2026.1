#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <vector>

#ifdef USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

#include "tensor.hpp"
#include "thread_pool.hpp"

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

        cached_n_ = input.n;
        cached_h_ = input.h;
        cached_w_ = input.w;
        Tensor out(input.n, out_c_, out_h, out_w);

        const int k_col = in_c_ * kernel_size_ * kernel_size_;
        const int n_col = out_h * out_w;
        const std::size_t in_img_stride = static_cast<std::size_t>(in_c_) * input.h * input.w;
        const std::size_t col_img_stride = static_cast<std::size_t>(k_col) * n_col;
        const std::size_t out_img_stride = static_cast<std::size_t>(out_c_) * n_col;
        cached_col_.resize(static_cast<std::size_t>(input.n) * col_img_stride);

        parallel_for(input.n, [&](int ni) {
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
        });

        return out;
    }

    Tensor backward(const Tensor& grad_output) override {
        assert(grad_output.n == cached_n_);
        assert(grad_output.c == out_c_);
        const int out_h = grad_output.h;
        const int out_w = grad_output.w;
        const int k_col = in_c_ * kernel_size_ * kernel_size_;
        const int n_col = out_h * out_w;
        const std::size_t in_img_stride = static_cast<std::size_t>(in_c_) * cached_h_ * cached_w_;
        const std::size_t col_img_stride = static_cast<std::size_t>(k_col) * n_col;
        const std::size_t out_img_stride = static_cast<std::size_t>(out_c_) * n_col;

        Tensor grad_input(cached_n_, in_c_, cached_h_, cached_w_);

        auto process_image = [&](int ni, float* dw_ptr, float* db_ptr, float* grad_col_ptr) {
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
                    db_ptr[oc] += sum;
                }
            }

            sgemm(false, true, out_c_, k_col, n_col,
                  1.0f, dy_ptr, n_col, col_ptr, n_col,
                  1.0f, dw_ptr, k_col);

            sgemm(true, false, k_col, n_col, out_c_,
                  1.0f, weight.data.data(), k_col, dy_ptr, n_col,
                  0.0f, grad_col_ptr, n_col);

            col2im(grad_col_ptr, in_c_, cached_h_, cached_w_,
                   kernel_size_, stride_, padding_, dx_ptr);
        };

        const int max_chunks = std::max(1, std::min(cached_n_, get_num_threads()));
        if (max_chunks == 1) {
            std::vector<float> grad_col(col_img_stride, 0.0f);
            float* db_ptr = use_bias_ ? bias.grad.data() : nullptr;
            for (int ni = 0; ni < cached_n_; ++ni) {
                process_image(ni, weight.grad.data(), db_ptr, grad_col.data());
            }
        } else {
            std::vector<std::vector<float>> chunk_dw(
                static_cast<std::size_t>(max_chunks), std::vector<float>(weight.size(), 0.0f));
            std::vector<std::vector<float>> chunk_db(
                static_cast<std::size_t>(max_chunks),
                std::vector<float>(use_bias_ ? static_cast<std::size_t>(out_c_) : 0, 0.0f));

            parallel_for_chunks(cached_n_, [&](int cid, int begin, int end) {
                std::vector<float> grad_col(col_img_stride, 0.0f);
                float* dw_ptr = chunk_dw[cid].data();
                float* db_ptr = use_bias_ ? chunk_db[cid].data() : nullptr;
                for (int ni = begin; ni < end; ++ni) {
                    process_image(ni, dw_ptr, db_ptr, grad_col.data());
                }
            });

            const std::size_t w_size = weight.size();
            for (int cid = 0; cid < max_chunks; ++cid) {
                const float* dw = chunk_dw[cid].data();
                for (std::size_t i = 0; i < w_size; ++i) {
                    weight.grad[i] += dw[i];
                }
                if (use_bias_) {
                    for (int oc = 0; oc < out_c_; ++oc) {
                        bias.grad[oc] += chunk_db[cid][oc];
                    }
                }
            }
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
    int cached_n_ = 0;
    int cached_h_ = 0;
    int cached_w_ = 0;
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
        const std::size_t img_stride = static_cast<std::size_t>(num_features_) * spatial;

        if (is_train_) {
            cached_x_hat_ = Tensor(input.n, input.c, input.h, input.w);
            cached_inv_std_.assign(static_cast<std::size_t>(num_features_), 0.0f);

            parallel_for(num_features_, [&](int ci) {
                const std::size_t ch_offset = static_cast<std::size_t>(ci) * spatial;
                float sum = 0.0f;
                for (int ni = 0; ni < input.n; ++ni) {
                    const float* x_ptr = input.data.data() + static_cast<std::size_t>(ni) * img_stride + ch_offset;
                    for (int s = 0; s < spatial; ++s) {
                        sum += x_ptr[s];
                    }
                }
                const float mean = sum / m;

                float var_sum = 0.0f;
                for (int ni = 0; ni < input.n; ++ni) {
                    const float* x_ptr = input.data.data() + static_cast<std::size_t>(ni) * img_stride + ch_offset;
                    for (int s = 0; s < spatial; ++s) {
                        const float diff = x_ptr[s] - mean;
                        var_sum += diff * diff;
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
                    const std::size_t off = static_cast<std::size_t>(ni) * img_stride + ch_offset;
                    const float* x_ptr = input.data.data() + off;
                    float* xh_ptr = cached_x_hat_.data.data() + off;
                    float* y_ptr = out.data.data() + off;
                    for (int s = 0; s < spatial; ++s) {
                        const float x_hat = (x_ptr[s] - mean) * inv_std;
                        xh_ptr[s] = x_hat;
                        y_ptr[s] = g * x_hat + b;
                    }
                }
            });
        } else {
            parallel_for(num_features_, [&](int ci) {
                const std::size_t ch_offset = static_cast<std::size_t>(ci) * spatial;
                const float mean = running_mean.data[ci];
                const float inv_std = 1.0f / std::sqrt(running_var.data[ci] + eps_);
                const float g = gamma.data[ci];
                const float b = beta.data[ci];
                for (int ni = 0; ni < input.n; ++ni) {
                    const std::size_t off = static_cast<std::size_t>(ni) * img_stride + ch_offset;
                    const float* x_ptr = input.data.data() + off;
                    float* y_ptr = out.data.data() + off;
                    for (int s = 0; s < spatial; ++s) {
                        y_ptr[s] = g * ((x_ptr[s] - mean) * inv_std) + b;
                    }
                }
            });
        }

        return out;
    }

    Tensor backward(const Tensor& grad_output) override {
        assert(grad_output.n == cached_x_hat_.n);
        assert(grad_output.c == cached_x_hat_.c);
        assert(grad_output.h == cached_x_hat_.h);
        assert(grad_output.w == cached_x_hat_.w);

        Tensor grad_input(grad_output.n, grad_output.c, grad_output.h, grad_output.w);
        const int spatial = grad_output.h * grad_output.w;
        const float m = static_cast<float>(grad_output.n * spatial);
        const std::size_t img_stride = static_cast<std::size_t>(num_features_) * spatial;

        parallel_for(num_features_, [&](int ci) {
            const std::size_t ch_offset = static_cast<std::size_t>(ci) * spatial;
            float dbeta = 0.0f;
            float dgamma = 0.0f;
            for (int ni = 0; ni < grad_output.n; ++ni) {
                const std::size_t off = static_cast<std::size_t>(ni) * img_stride + ch_offset;
                const float* dy_ptr = grad_output.data.data() + off;
                const float* xh_ptr = cached_x_hat_.data.data() + off;
                for (int s = 0; s < spatial; ++s) {
                    const float dy = dy_ptr[s];
                    dbeta += dy;
                    dgamma += dy * xh_ptr[s];
                }
            }

            beta.grad[ci] += dbeta;
            gamma.grad[ci] += dgamma;

            const float scale = (gamma.data[ci] * cached_inv_std_[ci]) / m;
            for (int ni = 0; ni < grad_output.n; ++ni) {
                const std::size_t off = static_cast<std::size_t>(ni) * img_stride + ch_offset;
                const float* dy_ptr = grad_output.data.data() + off;
                const float* xh_ptr = cached_x_hat_.data.data() + off;
                float* dx_ptr = grad_input.data.data() + off;
                for (int s = 0; s < spatial; ++s) {
                    dx_ptr[s] = scale * (m * dy_ptr[s] - dbeta - xh_ptr[s] * dgamma);
                }
            }
        });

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
        const int total = static_cast<int>(out.data.size());

        if (total < 8192) {
            for (int i = 0; i < total; ++i) {
                out.data[i] = (input.data[i] > 0.0f) ? input.data[i] : alpha_ * input.data[i];
            }
        } else {
            parallel_for_chunks(total, [&](int /*cid*/, int begin, int end) {
                for (int i = begin; i < end; ++i) {
                    out.data[i] = (input.data[i] > 0.0f) ? input.data[i] : alpha_ * input.data[i];
                }
            });
        }
        return out;
    }

    Tensor backward(const Tensor& grad_output) override {
        Tensor grad_input(cached_input_.n, cached_input_.c, cached_input_.h, cached_input_.w);
        assert(grad_input.data.size() == grad_output.data.size());
        const int total = static_cast<int>(grad_input.size());

        if (total < 8192) {
            for (int i = 0; i < total; ++i) {
                grad_input.data[i] = (cached_input_.data[i] > 0.0f)
                    ? grad_output.data[i]
                    : alpha_ * grad_output.data[i];
            }
        } else {
            parallel_for_chunks(total, [&](int /*cid*/, int begin, int end) {
                for (int i = begin; i < end; ++i) {
                    grad_input.data[i] = (cached_input_.data[i] > 0.0f)
                        ? grad_output.data[i]
                        : alpha_ * grad_output.data[i];
                }
            });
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

        const int in_plane = input.h * input.w;
        const int out_plane = out_h * out_w;
        const int total_planes = input.n * input.c;

        parallel_for(total_planes, [&](int plane_idx) {
            const int in_base = plane_idx * in_plane;
            const int out_base = plane_idx * out_plane;
            const float* in_ptr = input.data.data() + in_base;
            float* out_ptr = out.data.data() + out_base;
            int* arg_ptr = argmax_indices_.data() + out_base;

            for (int oh = 0; oh < out_h; ++oh) {
                for (int ow = 0; ow < out_w; ++ow) {
                    float best_val = -std::numeric_limits<float>::infinity();
                    int best_idx = 0;
                    for (int kh = 0; kh < kernel_size_; ++kh) {
                        const int ih = oh * stride_ + kh;
                        for (int kw = 0; kw < kernel_size_; ++kw) {
                            const int local_idx = ih * input.w + (ow * stride_ + kw);
                            if (in_ptr[local_idx] > best_val) {
                                best_val = in_ptr[local_idx];
                                best_idx = in_base + local_idx;
                            }
                        }
                    }
                    const int out_local = oh * out_w + ow;
                    out_ptr[out_local] = best_val;
                    arg_ptr[out_local] = best_idx;
                }
            }
        });
        return out;
    }

    Tensor backward(const Tensor& grad_output) override {
        Tensor grad_input(grad_output.n, grad_output.c, cached_in_h_, cached_in_w_);
        const std::size_t out_img_stride = static_cast<std::size_t>(grad_output.c) * grad_output.h * grad_output.w;
        parallel_for(grad_output.n, [&](int ni) {
            const std::size_t begin = static_cast<std::size_t>(ni) * out_img_stride;
            const std::size_t end = begin + out_img_stride;
            for (std::size_t i = begin; i < end; ++i) {
                grad_input.data[argmax_indices_[i]] += grad_output.data[i];
            }
        });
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

/**
 * Nearest-neighbor 2x spatial upsampling layer.
 */
class Upsample2x : public Layer {
public:
    Tensor forward(const Tensor& input) override {
        const int out_h = input.h * 2;
        const int out_w = input.w * 2;
        Tensor out(input.n, input.c, out_h, out_w);

        const int in_plane = input.h * input.w;
        const int out_plane = out_h * out_w;
        const int total_planes = input.n * input.c;

        parallel_for(total_planes, [&](int plane_idx) {
            const float* in_ptr = input.data.data() + static_cast<std::size_t>(plane_idx) * in_plane;
            float* out_ptr = out.data.data() + static_cast<std::size_t>(plane_idx) * out_plane;
            for (int h = 0; h < input.h; ++h) {
                const float* src_row = in_ptr + static_cast<std::size_t>(h) * input.w;
                float* dst_row0 = out_ptr + static_cast<std::size_t>(2 * h) * out_w;
                float* dst_row1 = dst_row0 + out_w;
                for (int w = 0; w < input.w; ++w) {
                    const float v = src_row[w];
                    const int w2 = 2 * w;
                    dst_row0[w2] = v;
                    dst_row0[w2 + 1] = v;
                    dst_row1[w2] = v;
                    dst_row1[w2 + 1] = v;
                }
            }
        });
        return out;
    }

    Tensor backward(const Tensor& grad_output) override {
        assert(grad_output.h % 2 == 0 && grad_output.w % 2 == 0);
        const int in_h = grad_output.h / 2;
        const int in_w = grad_output.w / 2;
        Tensor grad_in(grad_output.n, grad_output.c, in_h, in_w);

        const int in_plane = in_h * in_w;
        const int out_plane = grad_output.h * grad_output.w;
        const int total_planes = grad_output.n * grad_output.c;

        parallel_for(total_planes, [&](int plane_idx) {
            const float* dy_ptr = grad_output.data.data() + static_cast<std::size_t>(plane_idx) * out_plane;
            float* dx_ptr = grad_in.data.data() + static_cast<std::size_t>(plane_idx) * in_plane;
            for (int h = 0; h < in_h; ++h) {
                const float* row0 = dy_ptr + static_cast<std::size_t>(2 * h) * grad_output.w;
                const float* row1 = row0 + grad_output.w;
                float* dst_row = dx_ptr + static_cast<std::size_t>(h) * in_w;
                for (int w = 0; w < in_w; ++w) {
                    const int w2 = 2 * w;
                    dst_row[w] = row0[w2] + row0[w2 + 1] + row1[w2] + row1[w2 + 1];
                }
            }
        });
        return grad_in;
    }
};

/**
 * Concatenate two NCHW tensors along the channel axis.
 */
inline Tensor concat_channels(const Tensor& a, const Tensor& b) {
    assert(a.n == b.n && a.h == b.h && a.w == b.w);
    Tensor out(a.n, a.c + b.c, a.h, a.w);
    const std::size_t spatial = static_cast<std::size_t>(a.h) * a.w;
    const std::size_t a_stride = static_cast<std::size_t>(a.c) * spatial;
    const std::size_t b_stride = static_cast<std::size_t>(b.c) * spatial;
    const std::size_t out_stride = a_stride + b_stride;

    parallel_for(a.n, [&](int ni) {
        float* dst = out.data.data() + static_cast<std::size_t>(ni) * out_stride;
        std::copy_n(a.data.data() + static_cast<std::size_t>(ni) * a_stride, a_stride, dst);
        std::copy_n(b.data.data() + static_cast<std::size_t>(ni) * b_stride, b_stride, dst + a_stride);
    });
    return out;
}

/**
 * Split channel-concatenated gradient tensor back into two branch gradients.
 */
inline void split_channels_grad(const Tensor& grad_cat, int c_a, int c_b, Tensor& grad_a, Tensor& grad_b) {
    assert(grad_cat.c == c_a + c_b);
    grad_a = Tensor(grad_cat.n, c_a, grad_cat.h, grad_cat.w);
    grad_b = Tensor(grad_cat.n, c_b, grad_cat.h, grad_cat.w);
    const std::size_t spatial = static_cast<std::size_t>(grad_cat.h) * grad_cat.w;
    const std::size_t a_stride = static_cast<std::size_t>(c_a) * spatial;
    const std::size_t b_stride = static_cast<std::size_t>(c_b) * spatial;
    const std::size_t cat_stride = a_stride + b_stride;

    parallel_for(grad_cat.n, [&](int ni) {
        const float* src = grad_cat.data.data() + static_cast<std::size_t>(ni) * cat_stride;
        std::copy_n(src, a_stride, grad_a.data.data() + static_cast<std::size_t>(ni) * a_stride);
        std::copy_n(src + a_stride, b_stride, grad_b.data.data() + static_cast<std::size_t>(ni) * b_stride);
    });
}

/**
 * Element-wise tensor addition out = a + b.
 */
inline Tensor add_tensors(const Tensor& a, const Tensor& b) {
    assert(a.n == b.n && a.c == b.c && a.h == b.h && a.w == b.w);
    Tensor out(a.n, a.c, a.h, a.w);
    const int total = static_cast<int>(out.size());
    if (total < 8192) {
        for (int i = 0; i < total; ++i) {
            out.data[i] = a.data[i] + b.data[i];
        }
    } else {
        parallel_for_chunks(total, [&](int /*cid*/, int begin, int end) {
            for (int i = begin; i < end; ++i) {
                out.data[i] = a.data[i] + b.data[i];
            }
        });
    }
    return out;
}

/**
 * In-place element-wise tensor addition dst += src.
 */
inline void add_inplace(Tensor& dst, const Tensor& src) {
    assert(dst.n == src.n && dst.c == src.c && dst.h == src.h && dst.w == src.w);
    const int total = static_cast<int>(dst.size());
    if (total < 8192) {
        for (int i = 0; i < total; ++i) {
            dst.data[i] += src.data[i];
        }
    } else {
        parallel_for_chunks(total, [&](int /*cid*/, int begin, int end) {
            for (int i = begin; i < end; ++i) {
                dst.data[i] += src.data[i];
            }
        });
    }
}

}  // namespace yolo
