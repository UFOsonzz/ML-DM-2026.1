#pragma once
#include <cstddef>
#ifdef _OPENMP
#include <omp.h>
#endif
namespace accelerator {
inline std::size_t get_max_threads() noexcept {
#ifdef _OPENMP
    return static_cast<std::size_t>(omp_get_max_threads());
#else
    return 1;
#endif
}
}
