#include <catch2/catch_test_macros.hpp>
#include "HybridNeuralEngine.h"
#include "LockFreeSPSCQueue.h"
#include "TubeStageADAA.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <new>
#include <string>
#include <vector>

// Portable thread-local heap-allocation counter (active in Debug/Release;
// bypassed under ASan so ASan's own allocator interceptor has full control)
#if defined(__SANITIZE_ADDRESS__)
    #define NEURALTUBE_ASAN_ACTIVE 1
#elif defined(__has_feature)
    #if __has_feature(address_sanitizer)
        #define NEURALTUBE_ASAN_ACTIVE 1
    #endif
#endif

namespace {

thread_local bool g_countAllocations = false;
thread_local std::size_t g_allocationCount = 0;

struct ScopedAllocationCounter {
    ScopedAllocationCounter() noexcept {
        g_allocationCount = 0;
        g_countAllocations = true;
    }
    ~ScopedAllocationCounter() noexcept {
        g_countAllocations = false;
    }
    [[nodiscard]] std::size_t count() const noexcept { return g_allocationCount; }
};

} // namespace

#if !defined(NEURALTUBE_ASAN_ACTIVE) && (defined(__APPLE__) || defined(__linux__))
void* operator new(std::size_t size) {
    if (g_countAllocations) ++g_allocationCount;
    if (void* p = std::malloc(size == 0 ? 1 : size)) return p;
    throw std::bad_alloc{};
}

void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
#endif

TEST_CASE("HybridNeuralEngine performs zero heap allocations across irregular block sizes", "[rt]") {
    const std::string weightsPath = std::string(PROJECT_SOURCE_DIR) + "/assets/weights/tube_gru_h16.json";
    std::ifstream jsonFile(weightsPath);
    REQUIRE(jsonFile.is_open());

    dsp::HybridNeuralEngine engine;
    engine.loadPyTorchWeights(nlohmann::json::parse(jsonFile));

    std::vector<float> testIR(1920, 0.0f);
    testIR[0] = 1.0f;
    engine.prepare(48000.0, testIR);

    // Pre-allocate scratch audio buffers before arming the allocation guard
    std::array<float, 512> left{};
    std::array<float, 512> right{};
    const std::array<std::size_t, 7> irregularSizes = { 1, 17, 63, 64, 109, 257, 512 };

    std::size_t allocsDuringAudio = 0;
    {
        dsp::rt::ScopedNoDenormals noDenormals;
        ScopedAllocationCounter guard;

        for (int iter = 0; iter < 20; ++iter) {
            for (const std::size_t blockSize : irregularSizes) {
                for (std::size_t n = 0; n < blockSize; ++n) {
                    left[n] = 0.25f * std::sin(0.05f * static_cast<float>(n));
                    right[n] = -left[n];
                }
                engine.processStereoBlock(left.data(), right.data(), blockSize, 0.7f, 1.0f, true);
            }
        }
        allocsDuringAudio = guard.count();
    }

    REQUIRE(allocsDuringAudio == 0);
}

TEST_CASE("HybridNeuralEngine maintains exact 128-sample PDC latency and survives NaN/Inf", "[rt]") {
    dsp::HybridNeuralEngine engine;
    std::vector<float> diracIR(512, 0.0f);
    diracIR[0] = 1.0f;
    engine.prepare(48000.0, diracIR);

    const int expectedLatency = engine.getLatencySamples();
    REQUIRE(expectedLatency == 128);

    // dry impulse must appear at exact index == getLatencySamples()
    int peakIndex = -1;
    for (int n = 0; n < 300; ++n) {
        const float x = (n == 0) ? 1.0f : 0.0f;
        const float y = engine.processSample(0, x, 0.5f, 0.0f, true); // mix = 0 -> dry path
        if (std::abs(y - 1.0f) < 1e-5f) {
            peakIndex = n;
        }
    }
    REQUIRE(peakIndex == expectedLatency);

    // inject NaN and +/-Inf and verify output stays finite
    const float badInputs[] = {
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        0.5f, 0.25f, 0.0f
    };
    for (float s : badInputs) {
        const float out = engine.processSample(0, s, 0.8f, 1.0f, true);
        REQUIRE(std::isfinite(out));
    }
}

TEST_CASE("TubeStageADAA is numerically stable at silence and extreme overdrive", "[dsp]") {
    dsp::TubeStageADAA adaa;
    adaa.prepare(48000.0);
    adaa.setParameters(20.0f, 0.3f, 1.0f);

    // Silence (du == 0) must trigger midpoint fallback without NaN
    for (int i = 0; i < 64; ++i) {
        REQUIRE(std::isfinite(adaa.processSample(0.0f)));
    }

    // Extreme overdrive (u = 200.0f) must not overflow std::cosh
    for (float x : { 10.0f, -10.0f, 100.0f, -100.0f }) {
        const float y = adaa.processSample(x);
        REQUIRE(std::isfinite(y));
    }
}

namespace {

std::vector<float> readMonoFloatWavForRtTest(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    REQUIRE(file.is_open());
    file.seekg(12);
    while (file.good()) {
        char id[4]{};
        std::uint32_t size = 0;
        file.read(id, 4);
        file.read(reinterpret_cast<char*>(&size), sizeof(size));
        if (!file.good()) break;
        if (std::memcmp(id, "data", 4) == 0) {
            std::vector<float> samples(size / sizeof(float));
            file.read(reinterpret_cast<char*>(samples.data()),
                      static_cast<std::streamsize>(samples.size() * sizeof(float)));
            return samples;
        }
        file.seekg(static_cast<std::streamoff>(size + (size & 1U)), std::ios::cur);
    }
    FAIL("WAV missing data chunk: " << path);
    return {};
}

} // namespace

TEST_CASE("Cabinet IR preserves matched midrange volume and engine never overloads 0 dBFS", "[dsp][gain]") {
    const std::string root = PROJECT_SOURCE_DIR;
    std::ifstream jsonFile(root + "/assets/weights/tube_gru_h16.json");
    REQUIRE(jsonFile.is_open());
    const nlohmann::json weights = nlohmann::json::parse(jsonFile);
    const std::vector<float> cabIR = readMonoFloatWavForRtTest(root + "/assets/irs/cab_4x12_48k.wav");
    REQUIRE(cabIR.size() == 1920);

    dsp::HybridNeuralEngine engine;
    engine.loadPyTorchWeights(weights);
    engine.prepare(48000.0, cabIR);

    constexpr double kFs = 48000.0;
    constexpr int kTotalSamples = 16000;
    constexpr int kMeasureStart = 8000;

    // midrange tones with CAB 4x12 ON must stay within +/-4.5 dB of CAB OFF (no weak-volume collapse)
    for (float freq : { 220.0f, 440.0f, 1000.0f, 2200.0f }) {
        auto measureRms = [&](bool cabOn) {
            engine.reset();
            double sumSq = 0.0;
            for (int n = 0; n < kTotalSamples; ++n) {
                const float x = 0.30f * std::sin(2.0f * 3.14159265f * freq * static_cast<float>(n) / static_cast<float>(kFs));
                const float y = engine.processSample(0, x, 0.50f, 1.0f, cabOn);
                if (n >= kMeasureStart) sumSq += static_cast<double>(y) * static_cast<double>(y);
            }
            return std::sqrt(sumSq / static_cast<double>(kTotalSamples - kMeasureStart));
        };

        const double rmsOff = measureRms(false);
        const double rmsOn  = measureRms(true);
        const double diffDb = 20.0 * std::log10(std::max(rmsOn, 1e-12) / std::max(rmsOff, 1e-12));
        INFO("Freq " << freq << " Hz | rmsOff=" << rmsOff << " | rmsOn=" << rmsOn << " | diff=" << diffDb << " dB");
        REQUIRE(diffDb > -4.5);
        REQUIRE(diffDb < 4.5);
    }

    // output ceiling prevents digital overload even under hot +6 dBFS inputs
    for (float drive : { 0.0f, 0.5f, 1.0f }) {
        for (bool cabOn : { false, true }) {
            for (float freq : { 110.0f, 440.0f, 2200.0f }) {
                engine.reset();
                float peak = 0.0f;
                for (int n = 0; n < 8000; ++n) {
                    const float x = 2.0f * std::sin(2.0f * 3.14159265f * freq * static_cast<float>(n) / static_cast<float>(kFs));
                    const float y = engine.processSample(0, x, drive, 1.0f, cabOn);
                    REQUIRE(std::isfinite(y));
                    peak = std::max(peak, std::abs(y));
                }
                INFO("drive=" << drive << " cab=" << cabOn << " freq=" << freq << " peak=" << peak);
                REQUIRE(peak < 1.0f);
            }
        }
    }

    // fast bypass path preserves exact 128-sample PDC alignment
    engine.reset();
    int bypassPeakIdx = -1;
    for (int n = 0; n < 300; ++n) {
        const float x = (n == 0) ? 1.0f : 0.0f;
        const float y = engine.processBypassSample(0, x);
        if (std::abs(y - 1.0f) < 1e-5f) bypassPeakIdx = n;
    }
    REQUIRE(bypassPeakIdx == engine.getLatencySamples());
}