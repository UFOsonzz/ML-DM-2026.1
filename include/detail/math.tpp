#include "include/math.hpp"

template <typename T>
template <std::size_t Nx, std::size_t Mx, std::size_t Ny, std::size_t My>
requires (Nx == Ny) && (Mx == My) && (Nx == 1uz)
[[nodiscard]] constexpr T MatrixOperator<T>::dot_product(const Matrix<T, Nx, Mx>& x, const Matrix<T, Ny, My>& y) noexcept {
    // return std::inner_product(x[0].begin(), x[0].end(), y[0].begin(), T{0});
    T return_value{};
    
    // remember to compile with -O3 -fopenmp <name>.cpp -o
    // openmp currently only works for traditional loop

    const std::size_t OMP_OVERHEAD_LOWER_BOUND = 10000uz;
    #pragma omp parallel for simd reduction(+:return_value) if(Mx > OMP_OVERHEAD_LOWER_BOUND)
    for (std::size_t i{0}; i < Mx; i++) {
        return_value += x[0][i] * y[0][i];
    }

    return return_value;
}

template <typename T>
template <std::size_t N, std::size_t M>
[[nodiscard]] constexpr Matrix<T, M, N> MatrixOperator<T>::transpose(const Matrix<T, N, M>& x) noexcept {
    Matrix<T, M, N> return_matrix;
    const std::size_t BATCH_SIZE = 32uz;
    
    #pragma omp parallel for collapse(2) schedule(static)
    for (std::size_t i{0}; i < N; i += BATCH_SIZE) {
        for (std::size_t j{0}; j < M; j += BATCH_SIZE) {
            
            std::size_t row_lim = std::min(i + BATCH_SIZE, N);
            std::size_t col_lim = std::min(j + BATCH_SIZE, M);

            for (std::size_t sub_i{i}; sub_i < row_lim; sub_i++) {
                for (std::size_t sub_j{j}; sub_j < col_lim; sub_j++) {
                    return_matrix[sub_i][sub_j] = x[sub_j][sub_i];
                }
            }
        }
    }

    return return_matrix;
}

template <typename T>
template <std::size_t Nx, std::size_t Mx, std::size_t Ny, std::size_t My>
requires (Mx == Ny)
[[nodiscard]] constexpr Matrix<T, Nx, My> MatrixOperator<T>::mat_mul(const Matrix<T, Nx, Mx>& x, const Matrix<T, Ny, My>& y) noexcept {
    Matrix<T, Nx, My> return_matrix{};
    
    constexpr std::size_t BATCH_SIZE = 32uz;
    
    #pragma omp parallel for collapse(2) schedule(static)
    for (std::size_t i{0}; i < Nx; i += BATCH_SIZE) {
        for (std::size_t k{0}; k < Mx; k += BATCH_SIZE) {
            for (std::size_t j{0}; j < My; j += BATCH_SIZE) {
                
                const std::size_t max_i = std::min(i + BATCH_SIZE, Nx);
                const std::size_t max_j = std::min(j + BATCH_SIZE, My);
                const std::size_t max_k = std::min(k + BATCH_SIZE, Mx);

                for (std::size_t sub_i{i}; sub_i < max_i; sub_i++) {
                    for (std::size_t sub_k{k}; sub_k < max_k; sub_k++) {
                        const T temp_x = x[sub_i][sub_k];
                        for (std::size_t sub_j{j}; sub_j < max_j; sub_j++) {
                            return_matrix[sub_i][sub_j] += temp_x * y[sub_k][sub_j];
                        }
                    }
                }
            }
        }
    }

    return return_matrix;
}

template <typename T> 
template <typename U, std::size_t Nx, std::size_t Mx>
requires std::is_convertible_v<U, T>
[[nodiscard]] constexpr Matrix<T, Nx, Mx> MatrixOperator<T>::mul(const Matrix<T, Nx, Mx>& x, U&& factor) noexcept {
    Matrix<T, Nx, Mx> return_matrix;
    constexpr std::size_t mat_size = Nx * Mx;
    std::span<const T, mat_size> src(&x[0][0], mat_size);
    std::span<T, mat_size> dst(&return_matrix[0][0], mat_size);
    
    const std::size_t OMP_OVERHEAD_LOWER_BOUND = 50000uz
    #pragma omp parallel for simd if (mat_size > OMP_OVERHEAD_LOWER_BOUND)
    for (std::size_t i{}; i < mat_size; i++) {
        dst[i] = factor * src[i];
    }

    return return_matrix;
}