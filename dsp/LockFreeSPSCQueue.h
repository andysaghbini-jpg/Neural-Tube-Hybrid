#pragma once
#include <atomic>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <algorithm>

#if defined(__SSE__) || defined(_M_X64) || defined(_M_IX86)
    #include <immintrin.h>
#endif

namespace dsp::rt {

class ScopedNoDenormals {
public:
    ScopedNoDenormals() noexcept {
#if defined(__SSE__) || defined(_M_X64) || defined(_M_IX86)
        oldMxcsr_ = _mm_getcsr();
        _mm_setcsr(oldMxcsr_ | 0x8040U); // Bit 15 = FTZ (0x8000), Bit 6 = DAZ (0x0040)
#elif defined(__aarch64__) || defined(_M_ARM64)
        std::uint64_t fpcr = 0;
        asm volatile("mrs %0, fpcr" : "=r"(fpcr));
        oldFpcr_ = fpcr;
        fpcr |= (1ULL << 24U); // Bit 24 = FZ
        asm volatile("msr fpcr, %0" : : "r"(fpcr));
#endif
    }

    ~ScopedNoDenormals() noexcept {
#if defined(__SSE__) || defined(_M_X64) || defined(_M_IX86)
        _mm_setcsr(oldMxcsr_);
#elif defined(__aarch64__) || defined(_M_ARM64)
        asm volatile("msr fpcr, %0" : : "r"(oldFpcr_));
#endif
    }

    ScopedNoDenormals(const ScopedNoDenormals&) = delete;
    ScopedNoDenormals& operator=(const ScopedNoDenormals&) = delete;

private:
#if defined(__SSE__) || defined(_M_X64) || defined(_M_IX86)
    unsigned int oldMxcsr_ = 0;
#elif defined(__aarch64__) || defined(_M_ARM64)
    std::uint64_t oldFpcr_ = 0;
#endif
};

}