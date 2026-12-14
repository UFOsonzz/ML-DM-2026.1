#pragma once
#include <cstddef>
#include <thread>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__unix__)
#include <unistd.h>
#endif
namespace accelerator {
inline std::size_t get_max_threads() noexcept {
#ifdef _OPENMP
    return static_cast<std::size_t>(omp_get_max_threads());
#else
    return 1;
#endif
}
inline std::size_t get_l1d_cache_size() noexcept {
#ifdef _SC_LEVEL1_DCACHE_SIZE
    const long size = sysconf(_SC_LEVEL1_DCACHE_SIZE);
    if (size > 0)
        return static_cast<std::size_t>(size);
#endif
    return 32768;
}
}
