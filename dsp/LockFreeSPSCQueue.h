#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__SSE__) || defined(_M_X64) || defined(_M_IX86)
    #include <immintrin.h>
#elif defined(_MSC_VER) && defined(_M_ARM64)
    #include <float.h>
#endif

namespace dsp::rt {

class ScopedNoDenormals {
public:
    ScopedNoDenormals() noexcept {
#if defined(__SSE__) || defined(_M_X64) || defined(_M_IX86)
        oldMxcsr_ = _mm_getcsr();
        _mm_setcsr(oldMxcsr_ | 0x8040U); // Bit 15 = FTZ (0x8000), Bit 6 = DAZ (0x0040)
#elif defined(__aarch64__) && !defined(_MSC_VER)
        std::uint64_t fpcr = 0;
        asm volatile("mrs %0, fpcr" : "=r"(fpcr));
        oldFpcr_ = fpcr;
        fpcr |= (1ULL << 24U); // Bit 24 = FZ
        asm volatile("msr fpcr, %0" : : "r"(fpcr));
#elif defined(_MSC_VER) && defined(_M_ARM64)
        unsigned int current = 0;
        _controlfp_s(&oldFpCtrl_, 0, 0);
        _controlfp_s(&current, _DN_FLUSH, _MCW_DN);
#endif
    }

    ~ScopedNoDenormals() noexcept {
#if defined(__SSE__) || defined(_M_X64) || defined(_M_IX86)
        _mm_setcsr(oldMxcsr_);
#elif defined(__aarch64__) && !defined(_MSC_VER)
        asm volatile("msr fpcr, %0" : : "r"(oldFpcr_));
#elif defined(_MSC_VER) && defined(_M_ARM64)
        unsigned int current = 0;
        _controlfp_s(&current, oldFpCtrl_, _MCW_DN);
#endif
    }

    ScopedNoDenormals(const ScopedNoDenormals&) = delete;
    ScopedNoDenormals& operator=(const ScopedNoDenormals&) = delete;

private:
#if defined(__SSE__) || defined(_M_X64) || defined(_M_IX86)
    unsigned int oldMxcsr_ = 0;
#elif defined(__aarch64__) && !defined(_MSC_VER)
    std::uint64_t oldFpcr_ = 0;
#elif defined(_MSC_VER) && defined(_M_ARM64)
    unsigned int oldFpCtrl_ = 0;
#endif
};

/**
 * Wait-Free Single-Producer Single-Consumer Ring Buffer.
 * - Zero heap allocations
 * - 128-byte cache-line isolation
 * - Shadow index caching
 * - C++20 Acquire/Release memory ordering
 */
template <typename T, std::size_t Capacity>
class LockFreeSPSCQueue {
    static_assert(std::has_single_bit(Capacity), "Capacity must be a power of 2 (e.g., 1024, 4096).");
    static_assert(std::is_trivially_copyable_v<T>, "Element type T must be trivially copyable for real-time safety.");

public:
    static constexpr std::size_t kMask = Capacity - 1;
    // 128 bytes covers both x86-64 (64B) and Apple Silicon ARM64 (128B) L1 cache lines
    static constexpr std::size_t kCacheLineSize = 128;

    LockFreeSPSCQueue() noexcept = default;

    // push an item from the producer thread
    [[nodiscard]] bool tryPush(const T& item) noexcept {
        const std::size_t write = writeIdx_.load(std::memory_order_relaxed);
        if (write - readIdxCache_ == Capacity) {
            readIdxCache_ = readIdx_.load(std::memory_order_acquire);
            if (write - readIdxCache_ == Capacity) {
                return false; // queue is full
            }
        }

        storage_[write & kMask] = item;
        writeIdx_.store(write + 1, std::memory_order_release);
        return true;
    }

    // pop an item from the consumer thread
    [[nodiscard]] bool tryPop(T& outItem) noexcept {
        const std::size_t read = readIdx_.load(std::memory_order_relaxed);
        if (read == writeIdxCache_) {
            writeIdxCache_ = writeIdx_.load(std::memory_order_acquire);
            if (read == writeIdxCache_) {
                return false; // queue is empty
            }
        }

        outItem = storage_[read & kMask];
        readIdx_.store(read + 1, std::memory_order_release);
        return true;
    }

    // push a block of audio samples and returns the exact same number without blocking
    [[nodiscard]] std::size_t pushBlock(const T* data, std::size_t count) noexcept {
        const std::size_t write = writeIdx_.load(std::memory_order_relaxed);
        std::size_t available = Capacity - (write - readIdxCache_);

        if (available < count) {
            readIdxCache_ = readIdx_.load(std::memory_order_acquire);
            available = Capacity - (write - readIdxCache_);
        }

        const std::size_t toWrite = std::min(count, available);
        if (toWrite == 0) {
            return 0;
        }

        const std::size_t startPos = write & kMask;
        const std::size_t firstChunk = std::min(toWrite, Capacity - startPos);
        std::memcpy(&storage_[startPos], data, firstChunk * sizeof(T));

        if (firstChunk < toWrite) {
            std::memcpy(&storage_[0], data + firstChunk, (toWrite - firstChunk) * sizeof(T));
        }

        writeIdx_.store(write + toWrite, std::memory_order_release);
        return toWrite;
    }

    // // pop a block of audio samples and returns the exact same number of sample reads without blocking
    [[nodiscard]] std::size_t popBlock(T* dest, std::size_t count) noexcept {
        const std::size_t read = readIdx_.load(std::memory_order_relaxed);
        std::size_t available = writeIdxCache_ - read;

        if (available < count) {
            writeIdxCache_ = writeIdx_.load(std::memory_order_acquire);
            available = writeIdxCache_ - read;
        }

        const std::size_t toRead = std::min(count, available);
        if (toRead == 0) {
            return 0;
        }

        const std::size_t startPos = read & kMask;
        const std::size_t firstChunk = std::min(toRead, Capacity - startPos);
        std::memcpy(dest, &storage_[startPos], firstChunk * sizeof(T));

        if (firstChunk < toRead) {
            std::memcpy(dest + firstChunk, &storage_[0], (toRead - firstChunk) * sizeof(T));
        }

        readIdx_.store(read + toRead, std::memory_order_release);
        return toRead;
    }

private:
    // producer-owned cache line
    alignas(kCacheLineSize) std::atomic<std::size_t> writeIdx_{0};
    std::size_t readIdxCache_{0};

    // consumer-owned cache line
    alignas(kCacheLineSize) std::atomic<std::size_t> readIdx_{0};
    std::size_t writeIdxCache_{0};

    // contiguous pre-allocated ring storage on its own cache boundary
    alignas(kCacheLineSize) std::array<T, Capacity> storage_{};
};

}