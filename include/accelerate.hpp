#pragma once

#include <omp.h>
#include <cstdint>
#include <cstddef>

#if defined(__x86_64__) || defined(_M_x64) || defined(__i386__) || defined(_M_IX86)
    #if defined(_MSC_VER)
        #include <intrin.h>
    #else 
        #include <cpuid.h>
    #endif
#endif

namespace accelerator {
    [[nodiscard]] inline std::size_t get_max_threads() noexcept {
        return omp_get_max_threads();
    }

    inline void run_cpuid(std::uint32_t leaf, std::uint32_t subleaf, std::uint32_t& eax, std::uint32_t& ebx, std::uint32_t& ecx, std::uint32_t& edx) {
        #if defined(_MSC_VER)
            int regs[4]; // old microsoft api
            __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
            eax = static_cast<std::uint32_t>(regs[0]);
            ebx = static_cast<std::uint32_t>(regs[1]);
            ecx = static_cast<std::uint32_t>(regs[2]);
            edx = static_cast<std::uint32_t>(regs[3]);
        #else
            __cpuid_count(static_cast<int>(leaf), static_cast<int>(subleaf), eax, ebx, ecx, edx);
        #endif
    }

    [[nodiscard]] inline std::size_t get_thread_per_core() {
        static const std::size_t THREAD_PER_CORE = [] {
            std::uint32_t eax, ebx, ecx, edx;

            // check hardware multi-threading flag
            run_cpuid(1, 0, eax, ebx, ecx, edx);
            if ((edx & (1u << 28)) == 0) {
                return 1uz; // no multi threading 
            }


        }
    }

    [[nodiscard]] inline std::size_t get_l1d_cache_size() {
        static const std::size_t L1D_CACHE_SIZE = [] {
            #if defined(__x86_64__) || defined(_M_x64) || defined(__i386__) || defined(_M_IX86)
                std::uint32_t eax, ebx, ecx, edx;
                for (std::size_t i{0}; i < 10; i++) { // nothing gets to 10 caches but who knows
                    run_cpuid(4, i, eax, ebx, ecx, edx);

                    std::uint32_t cache_type = eax & 0x1F;
                    if (cache_type == 0) break;

                    std::uint32_t cache_level = (eax >> 5) & 0x7;
                    if (cache_level == 1 && cache_type == 1) {
                        std::uint32_t ways = ((ebx >> 22) & 0x3FF) + 1;
                        std::uint32_t partitions = ((ebx >> 12) & 0x3FF) + 1;
                        std::uint32_t line_size = (ebx & 0xFFF) + 1;
                        std::uint32_t sets = ecx + 1;
                        return static_cast<std::size_t>(ways) * partitions * line_size * sets;
                    }
                }
            #endif
            return 32768uz;
                
        }();

        return L1D_CACHE_SIZE;
    }
}
