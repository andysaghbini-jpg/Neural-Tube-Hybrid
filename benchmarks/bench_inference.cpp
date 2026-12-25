#include "HybridNeuralEngine.h"
#include "LockFreeSPSCQueue.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#if defined(__APPLE__)
    #include <pthread/qos.h>
#endif

namespace {

bool requestHighPriorityScheduling() noexcept {
#if defined(__APPLE__)
    // Pin CLI benchmark to a Performance core to avoid Efficiency-core drift and XNU RT-spin throttling
    return pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) == 0;
#else
    return false;
#endif
}

std::vector<float> readMonoFloatWav(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) return { 1.0f };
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
    return { 1.0f };
}

void printStats(const std::string& label, std::vector<double>& timesUs, double deadlineUs) {
    std::sort(timesUs.begin(), timesUs.end());
    const auto atPct = [&](double p) {
        const std::size_t idx = std::min(timesUs.size() - 1,
            static_cast<std::size_t>(p * static_cast<double>(timesUs.size())));
        return timesUs[idx];
    };

    const double mean = std::accumulate(timesUs.begin(), timesUs.end(), 0.0)
                        / static_cast<double>(timesUs.size());
    const double p50  = atPct(0.50);
    const double p95  = atPct(0.95);
    const double p99  = atPct(0.99);
    const double pMax = timesUs.back();

    std::cout << std::fixed << std::setprecision(2)
              << label << "\n"
              << "  Mean : " << std::setw(7) << mean << " us  (" << (mean / deadlineUs * 100.0) << "% budget)\n"
              << "  p50  : " << std::setw(7) << p50  << " us  (" << (p50  / deadlineUs * 100.0) << "% budget)\n"
              << "  p95  : " << std::setw(7) << p95  << " us  (" << (p95  / deadlineUs * 100.0) << "% budget)\n"
              << "  p99  : " << std::setw(7) << p99  << " us  (" << (p99  / deadlineUs * 100.0) << "% budget)\n"
              << "  Max  : " << std::setw(7) << pMax << " us  (" << (pMax / deadlineUs * 100.0) << "% budget)\n\n";
}

} // namespace

int main() {
#ifndef NDEBUG
    std::cout << "[WARNING] Built in Debug mode! Re-run with --preset release for real SIMD numbers.\n\n";
#endif

    constexpr double kSampleRate = 48000.0;
    constexpr std::size_t kBlockSize = 128;
    constexpr double kDeadlineUs = (static_cast<double>(kBlockSize) / kSampleRate) * 1'000'000.0;
    constexpr int kWarmupBlocks = 1000;
    constexpr int kMeasureBlocks = 20000;

    const bool hiPrio = requestHighPriorityScheduling();

    const std::string root = PROJECT_SOURCE_DIR;
    std::ifstream jsonFile(root + "/assets/weights/tube_gru_h16.json");
    if (!jsonFile.is_open()) {
        std::cerr << "Failed to open weights JSON.\n";
        return 1;
    }
    const nlohmann::json weights = nlohmann::json::parse(jsonFile);
    const std::vector<float> cabIR = readMonoFloatWav(root + "/assets/irs/cab_4x12_48k.wav");

    // setup full stereo Hybrid Engine
    dsp::HybridNeuralEngine engine;
    engine.loadPyTorchWeights(weights);
    engine.prepare(kSampleRate, cabIR);

    // setup isolated stereo Neural GRU Core for per-stage breakdown
    std::array<dsp::NeuralTubeChannel, 2> gruOnly;
    for (auto& ch : gruOnly) {
        ch.prepare(kSampleRate);
        ch.loadPyTorchWeights(weights);
    }

    // generate deterministic input block
    std::array<float, kBlockSize> srcL{}, srcR{}, bufL{}, bufR{};
    for (std::size_t n = 0; n < kBlockSize; ++n) {
        srcL[n] = 0.5f * std::sin(2.0f * 3.14159265f * 220.0f * static_cast<float>(n) / 48000.0f);
        srcR[n] = 0.5f * std::cos(2.0f * 3.14159265f * 330.0f * static_cast<float>(n) / 48000.0f);
    }

    dsp::rt::ScopedNoDenormals noDenormals;
    volatile float sink = 0.0f; // Prevents -O3 from optimizing away the audio loop

    // Benchmark A: Isolated Stereo Neural GRU
    std::vector<double> gruTimes;
    gruTimes.reserve(kMeasureBlocks);
    for (int b = 0; b < kWarmupBlocks + kMeasureBlocks; ++b) {
        bufL = srcL;
        bufR = srcR;
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t n = 0; n < kBlockSize; ++n) {
            bufL[n] = gruOnly[0].processSample(bufL[n], 0.65f);
            bufR[n] = gruOnly[1].processSample(bufR[n], 0.65f);
        }
        const auto t1 = std::chrono::steady_clock::now();
        sink = bufL[0] + bufR[0];
        if (b >= kWarmupBlocks) {
            gruTimes.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
    }

    // Benchmark B: Full Stereo Hybrid Engine
    std::vector<double> fullTimes;
    fullTimes.reserve(kMeasureBlocks);
    for (int b = 0; b < kWarmupBlocks + kMeasureBlocks; ++b) {
        bufL = srcL;
        bufR = srcR;
        const auto t0 = std::chrono::steady_clock::now();
        engine.processStereoBlock(bufL.data(), bufR.data(), kBlockSize, 0.65f, 1.0f, true);
        const auto t1 = std::chrono::steady_clock::now();
        sink = bufL[0] + bufR[0];
        if (b >= kWarmupBlocks) {
            fullTimes.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
    }

    std::cout << "=== NeuralTube Hybrid Real-Time Benchmark ===\n"
              << "Config   : Stereo | 48 kHz | 128-sample blocks | IR = " << cabIR.size() << " samples\n"
              << "Sched    : " << (hiPrio ? "macOS QOS_CLASS_USER_INTERACTIVE" : "Standard OS thread") << "\n"
              << "Deadline : " << std::fixed << std::setprecision(2) << kDeadlineUs << " us\n"
              << "Checksum : " << sink << "\n\n";

    printStats("1. Isolated Stereo Neural GRU (H=16, RTNeural XSIMD)", gruTimes, kDeadlineUs);
    printStats("2. Full Stereo Hybrid Engine (EQ + GRU + Partitioned FFT Cab)", fullTimes, kDeadlineUs);
    return 0;
}