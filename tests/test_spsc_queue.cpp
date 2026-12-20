#include <catch2/catch_test_macros.hpp>
#include "LockFreeSPSCQueue.h"
#include <array>
#include <atomic>
#include <thread>

TEST_CASE("SPSC queue handles single-threaded capacity and wraparound", "[spsc]") {
    dsp::rt::LockFreeSPSCQueue<int, 8> q;
    int val = 0;

    REQUIRE_FALSE(q.tryPop(val));

    // fill all 8 slots
    for (int i = 0; i < 8; ++i) {
        REQUIRE(q.tryPush(i * 10));
    }
    REQUIRE_FALSE(q.tryPush(999)); // Full

    // drain 5 slots, then push 5 more to force wrap-around
    for (int i = 0; i < 5; ++i) {
        REQUIRE(q.tryPop(val));
        REQUIRE(val == i * 10);
    }
    for (int i = 8; i < 13; ++i) {
        REQUIRE(q.tryPush(i * 10));
    }

    // drain remaining 8 slots and check strict FIFO ordering
    for (int i = 5; i < 13; ++i) {
        REQUIRE(q.tryPop(val));
        REQUIRE(val == i * 10);
    }
    REQUIRE_FALSE(q.tryPop(val));
}

TEST_CASE("SPSC queue transfers 4.8M audio samples concurrently with zero corruption", "[spsc]") {
    constexpr std::size_t kTotalSamples = 4'800'000;
    constexpr std::size_t kBlockSize = 128;

    dsp::rt::LockFreeSPSCQueue<float, 4096> ringBuffer;
    std::size_t corruptedSamples = 0;

    std::thread producer([&]() {
        dsp::rt::ScopedNoDenormals noDenormals;
        std::array<float, kBlockSize> block{};
        std::size_t sent = 0;

        while (sent < kTotalSamples) {
            for (std::size_t i = 0; i < kBlockSize; ++i) {
                block[i] = static_cast<float>((sent + i) % 16384);
            }
            while (ringBuffer.pushBlock(block.data(), kBlockSize) < kBlockSize) {
                std::this_thread::yield();
            }
            sent += kBlockSize;
        }
    });

    std::thread consumer([&]() {
        std::array<float, kBlockSize> out{};
        std::size_t received = 0;

        while (received < kTotalSamples) {
            const std::size_t n = ringBuffer.popBlock(out.data(), kBlockSize);
            for (std::size_t i = 0; i < n; ++i) {
                const float expected = static_cast<float>((received + i) % 16384);
                if (out[i] != expected) {
                    ++corruptedSamples;
                }
            }
            received += n;
        }
    });

    producer.join();
    consumer.join();

    REQUIRE(corruptedSamples == 0);
}