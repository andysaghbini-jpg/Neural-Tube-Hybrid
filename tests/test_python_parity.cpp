#include <catch2/catch_test_macros.hpp>
#include "HybridNeuralEngine.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

std::vector<float> readMonoFloatWav(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    REQUIRE(file.is_open());

    char riffHeader[12]{};
    file.read(riffHeader, 12);
    REQUIRE(std::memcmp(riffHeader, "RIFF", 4) == 0);
    REQUIRE(std::memcmp(riffHeader + 8, "WAVE", 4) == 0);

    // Scan subchunks until "data" (handles optional "fact"/"PEAK" chunks from libsndfile)
    while (file.good()) {
        char chunkId[4]{};
        std::uint32_t chunkSize = 0;
        file.read(chunkId, 4);
        file.read(reinterpret_cast<char*>(&chunkSize), sizeof(chunkSize));
        if (!file.good()) break;

        if (std::memcmp(chunkId, "data", 4) == 0) {
            std::vector<float> samples(chunkSize / sizeof(float));
            file.read(reinterpret_cast<char*>(samples.data()),
                      static_cast<std::streamsize>(samples.size() * sizeof(float)));
            return samples;
        }

        // Skip non-data chunk (pad to even byte boundary per RIFF spec)
        file.seekg(static_cast<std::streamoff>(chunkSize + (chunkSize & 1U)), std::ios::cur);
    }

    FAIL("WAV file missing data chunk: " << path);
    return {};
}

} // namespace

TEST_CASE("C++ RTNeural GRU matches PyTorch golden output within 1e-4", "[parity]") {
    const std::string root = PROJECT_SOURCE_DIR;
    const std::string weightsPath  = root + "/assets/weights/tube_gru_h16.json";
    const std::string inputPath    = root + "/tests/golden/input_chirp.wav";
    const std::string expectedPath = root + "/tests/golden/expected_output.wav";

    std::ifstream jsonFile(weightsPath);
    REQUIRE(jsonFile.is_open());
    const nlohmann::json weightsJson = nlohmann::json::parse(jsonFile);

    const std::vector<float> inputSamples    = readMonoFloatWav(inputPath);
    const std::vector<float> expectedSamples = readMonoFloatWav(expectedPath);
    REQUIRE_FALSE(inputSamples.empty());
    REQUIRE(inputSamples.size() == expectedSamples.size());

    dsp::NeuralTubeChannel channel;
    channel.prepare(48000.0);
    channel.loadPyTorchWeights(weightsJson);

    constexpr float kGoldenDrive = 0.65f; // Matches training/generate_golden_test.py
    float maxAbsErr = 0.0f;
    double sumSqErr = 0.0;

    for (std::size_t n = 0; n < inputSamples.size(); ++n) {
        const float yCpp = channel.processSample(inputSamples[n], kGoldenDrive);
        const float err = std::abs(yCpp - expectedSamples[n]);
        maxAbsErr = std::max(maxAbsErr, err);
        sumSqErr += static_cast<double>(err) * static_cast<double>(err);
    }

    const double rmsErr = std::sqrt(sumSqErr / static_cast<double>(inputSamples.size()));
    INFO("Max sample error: " << maxAbsErr << " | RMS error: " << rmsErr);

    REQUIRE(maxAbsErr < 1.0e-4f);
    REQUIRE(rmsErr < 1.0e-5);
}