#pragma once

#include <array>
#include <ranges>
#include <algorithm>
#include <stdfloat>
#include <numeric>
#include <type_traits>
#include <span>
// #include "include/accelerate.hpp"

template <typename T>
struct MatrixOperator;

template <typename T, std::size_t N, std::size_t M>
class Matrix {
    friend struct MatrixOperator;
public:
    Matrix& operator=(const Matrix& other) {
        if (this == &other)
            return *this;
        this->mat = other.mat;
        return *this;
    }

    Matrix& operator=(Matrix&& other) noexcept {
        this->mat = other.mat;
        return *this;
    }
    
private:
    using Container = std::array<std::array<T, M>, N>;
    Container mat;
};

template <typename T>
struct MatrixOperator {
    template <std::size_t Nx, std::size_t Mx, std::size_t Ny, std::size_t My>
    requires (Nx == Ny) && (Mx == My) && (Nx == 1uz)
    [[nodiscard]] static constexpr T dot_product(const Matrix<T, Nx, Mx>& x, const Matrix<T, Ny, My>& y) noexcept;
    
    template <std::size_t N, std::size_t M>
    [[nodiscard]] static constexpr Matrix<T, M, N> transpose(const Matrix<T, N, M>& x) noexcept;

    template <std::size_t Nx, std::size_t Mx, std::size_t Ny, std::size_t My>
    requires (Mx == Ny)
    [[nodiscard]] static constexpr Matrix<T, Nx, My> mat_mul(const Matrix<T, Nx, Mx>& x, const Matrix<T, Ny, My>& y) noexcept;

    template <typename U, std::size_t Nx, std::size_t Mx>
    requires std::is_convertible_v<U, T>
    [[nodiscard]] static constexpr Matrix<T, Nx, Mx> mul(const Matrix<T, Nx, Mx>& x, U&& factor) noexcept;

    template <std::size_t Nx, std::size_t Mx, std::size_t Ny, std::size_t My>
    requires (Nx == Ny) && (Mx == My)
    [[nodiscard]] static constexpr Matrix<T, Nx, Ny> add(const Matrix<T, Nx, Mx>& x, const Matrix<T, Ny, My>& y) noexcept;

    template <std::size_t Nx, std::size_t Mx, std::size_t Ny, std::size_t My>
    requires (Nx == Ny) && (Mx == My)
    [[nodiscard]] static constexpr Matrix<T, Nx, Ny> sub(const Matrix<T, Nx, Mx>& x, const Matrix<T, Ny, My>& y) noexcept;

    template <typename U, std::size_t Nx, std::size_t Mx>
    requires std::is_convertible_v<U, T>
    [[nodiscard]] static constexpr Matrix<T, Nx, Mx> div(const Matrix<T, Nx, Mx>& x, U&& factor) noexcept;
};

#include "detail/math.tpp"