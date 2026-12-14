#pragma once
#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>
template <class T, std::size_t N, std::size_t M> struct Matrix {
    std::array<T, N * M> data{};
    constexpr std::span<T, M> operator[](std::size_t i) {
        return std::span<T, M>(data.data() + i * M, M);
    }
    constexpr std::span<const T, M> operator[](std::size_t i) const {
        return std::span<const T, M>(data.data() + i * M, M);
    }
};
template <class T> struct MatrixOperator {
    template <std::size_t N, std::size_t M> static auto transpose(const Matrix<T, N, M> &x);
    template <std::size_t N, std::size_t K, std::size_t M>
    static auto mat_mul(const Matrix<T, N, K> &x, const Matrix<T, K, M> &y);
    template <std::size_t M>
    static T dot_product(const Matrix<T, 1, M> &x, const Matrix<T, 1, M> &y) {
        T sum{};
        for (std::size_t i = 0; i < M; ++i)
            sum += x[0][i] * y[0][i];
        return sum;
    }
    template <std::size_t N, std::size_t M, class U>
        requires std::convertible_to<U, T>
    static auto mul(const Matrix<T, N, M> &x, U factor) {
        auto out = x;
        for (auto &v : out.data)
            v *= factor;
        return out;
    }
    template <std::size_t N, std::size_t M, class U>
        requires std::convertible_to<U, T>
    static auto div(const Matrix<T, N, M> &x, U factor) {
        auto out = x;
        for (auto &v : out.data)
            v /= factor;
        return out;
    }
    template <std::size_t N, std::size_t M>
    static auto add(const Matrix<T, N, M> &x, const Matrix<T, N, M> &y) {
        auto out = x;
        for (std::size_t i = 0; i < N * M; ++i)
            out.data[i] += y.data[i];
        return out;
    }
    template <std::size_t N, std::size_t M>
    static auto sub(const Matrix<T, N, M> &x, const Matrix<T, N, M> &y) {
        auto out = x;
        for (std::size_t i = 0; i < N * M; ++i)
            out.data[i] -= y.data[i];
        return out;
    }
};
#include "detail/math.tpp"
