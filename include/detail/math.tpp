#pragma once
template <class T>
template <std::size_t N, std::size_t M>
auto MatrixOperator<T>::transpose(const Matrix<T, N, M> &x) {
    Matrix<T, M, N> out;
#pragma omp parallel for collapse(2) schedule(static) if (N * M > 65536)
    for (std::size_t y = 0; y < N; y += 32)
        for (std::size_t z = 0; z < M; z += 32)
            for (std::size_t i = y; i < std::min(y + 32, N); ++i)
                for (std::size_t j = z; j < std::min(z + 32, M); ++j)
                    out[j][i] = x[i][j];
    return out;
}
template <class T>
template <std::size_t N, std::size_t K, std::size_t M>
auto MatrixOperator<T>::mat_mul(const Matrix<T, N, K> &x, const Matrix<T, K, M> &y) {
    Matrix<T, N, M> out;
// Parallelize output tiles, never the reduction dimension K.
#pragma omp parallel for collapse(2) schedule(static) if (N * K * M > 262144)
    for (std::size_t ii = 0; ii < N; ii += 32)
        for (std::size_t jj = 0; jj < M; jj += 32)
            for (std::size_t kk = 0; kk < K; kk += 32)
                for (std::size_t i = ii; i < std::min(ii + 32, N); ++i)
                    for (std::size_t k = kk; k < std::min(kk + 32, K); ++k) {
                        T a = x[i][k];
#pragma omp simd
                        for (std::size_t j = jj; j < std::min(jj + 32, M); ++j)
                            out[i][j] += a * y[k][j];
                    }
    return out;
}
