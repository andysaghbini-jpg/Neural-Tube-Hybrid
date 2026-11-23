#pragma once
#include <RTNeural/RTNeural.h>
#include <json.hpp>
#include <array>
#include <cmath>
#include <complex>
#include <numbers>
#include <vector>
#include <algorithm>

namespace dsp {
//1 pole enveloppe follower & biquad tone filter
class OnePoleEnvelope {
public:
    void prepare(double fs, float attackMs, float releaseMs) noexcept {
        alphaAtt_ = std::exp(-1.0f / (static_cast<float>(fs) * attackMs * 0.001f));
        alphaRel_ = std::exp(-1.0f / (static_cast<float>(fs) * releaseMs * 0.001f));
        state_ = 0.0f;
    }

    [[nodiscard]] inline float process(float x) noexcept {
        const float rect = std::abs(x);
        const float coeff = (rect > state_) ? alphaAtt_ : alphaRel_;
        state_ = coeff * state_ + (1.0f - coeff) * rect;
        return state_;
    }

    void reset() noexcept { state_ = 0.0f; }

private:
    float alphaAtt_ = 0.99f;
    float alphaRel_ = 0.999f;
    float state_ = 0.0f;
};

class BiquadFilter {
public:
    void setHighShelf(double fs, float freqHz, float gainDb, float q = 0.707f) noexcept {
        const float A = std::pow(10.0f, gainDb / 40.0f);
        const float w0 = 2.0f * std::numbers::pi_v<float> * freqHz / static_cast<float>(fs);
        const float cosW0 = std::cos(w0);
        const float alpha = std::sin(w0) / (2.0f * q);
        const float twoSqrtAAlpha = 2.0f * std::sqrt(A) * alpha;

        const float a0 = (A + 1.0f) - (A - 1.0f) * cosW0 + twoSqrtAAlpha;
        b0_ = (A * ((A + 1.0f) + (A - 1.0f) * cosW0 + twoSqrtAAlpha)) / a0;
        b1_ = (-2.0f * A * ((A - 1.0f) + (A + 1.0f) * cosW0)) / a0;
        b2_ = (A * ((A + 1.0f) + (A - 1.0f) * cosW0 - twoSqrtAAlpha)) / a0;
        a1_ = (2.0f * ((A - 1.0f) - (A + 1.0f) * cosW0)) / a0;
        a2_ = ((A + 1.0f) - (A - 1.0f) * cosW0 - twoSqrtAAlpha) / a0;
    }

    [[nodiscard]] inline float process(float x) noexcept {
        const float y = b0_ * x + z1_;
        z1_ = b1_ * x - a1_ * y + z2_;
        z2_ = b2_ * x - a2_ * y;
        return y;
    }

    void reset() noexcept { z1_ = 0.0f; z2_ = 0.0f; }

private:
    float b0_ = 1.0f, b1_ = 0.0f, b2_ = 0.0f, a1_ = 0.0f, a2_ = 0.0f;
    float z1_ = 0.0f, z2_ = 0.0f;
};



// compile time SIMD neural tube core with RTNeural and XSimd

class NeuralTubeChannel {
public:
    using TubeModelT = RTNeural::ModelT<
        float, 4, 1,
        RTNeural::GRULayerT<float, 4, 16>,
        RTNeural::DenseT<float, 16, 1>
    >;

    void prepare(double sampleRate) noexcept {
        envFast_.prepare(sampleRate, 2.0f, 15.0f);
        envSlow_.prepare(sampleRate, 25.0f, 180.0f);
        reset();
    }

    void loadPyTorchWeights(const nlohmann::json& modelJson) {
        RTNeural::torch_helpers::loadGRU<float>(modelJson, "gru.", model_.get<0>());
        RTNeural::torch_helpers::loadDense<float>(modelJson, "head.", model_.get<1>());
        model_.reset();
    }

    void reset() noexcept {
        envFast_.reset();
        envSlow_.reset();
        model_.reset();
    }

    [[nodiscard]] inline float processSample(float x, float driveKnob) noexcept {
        // align 4-float input vector on 16-byte boundary for direct SIMD register load
        alignas(16) float u[4] = {
            x,
            driveKnob,
            envFast_.process(x),
            envSlow_.process(x)
        };
        
        return x + model_.forward(u);
    }

private:
    TubeModelT model_;
    OnePoleEnvelope envFast_;
    OnePoleEnvelope envSlow_;
};

// uniform partitionned fft convolver
class PartitionedConvolver {
public:
    using Complex = std::complex<float>;

    // Pre-allocates all buffers off the audio thread
    void prepare(std::size_t blockSize, const std::vector<float>& impulseResponse) {
        blockSize_ = blockSize;
        fftSize_ = blockSize * 2;
        numBins_ = fftSize_ / 2 + 1;
        numPartitions_ = (impulseResponse.size() + blockSize - 1) / blockSize;

        irPartitions_.assign(numPartitions_, std::vector<Complex>(numBins_, {0.0f, 0.0f}));
        fdl_.assign(numPartitions_, std::vector<Complex>(numBins_, {0.0f, 0.0f}));
        accumSpectrum_.assign(numBins_, {0.0f, 0.0f});
        timeBuf_.assign(fftSize_, 0.0f);
        overlapTail_.assign(blockSize_, 0.0f);
        fdlWritePos_ = 0;

        // Slice IR into chunks of size N, zero-pad to 2N, and pre-compute forward FFTs
        for (std::size_t p = 0; p < numPartitions_; ++p) {
            std::fill(timeBuf_.begin(), timeBuf_.end(), 0.0f);
            const std::size_t start = p * blockSize_;
            const std::size_t count = std::min(blockSize_, impulseResponse.size() - start);
            std::copy_n(impulseResponse.data() + start, count, timeBuf_.data());
            computeRealFFT(timeBuf_, irPartitions_[p]);
        }
    }

    void processBlock(float* audioBlock) noexcept {
        std::copy_n(audioBlock, blockSize_, timeBuf_.data());
        std::fill(timeBuf_.begin() + blockSize_, timeBuf_.end(), 0.0f);

        computeRealFFT(timeBuf_, fdl_[fdlWritePos_]);

        std::fill(accumSpectrum_.begin(), accumSpectrum_.end(), Complex{0.0f, 0.0f});
        for (std::size_t p = 0; p < numPartitions_; ++p) {
            const std::size_t fdlIdx = (fdlWritePos_ + numPartitions_ - p) % numPartitions_;
            const auto& X = fdl_[fdlIdx];
            const auto& H = irPartitions_[p];
            for (std::size_t k = 0; k < numBins_; ++k) {
                accumSpectrum_[k] += X[k] * H[k];
            }
        }

        computeRealIFFT(accumSpectrum_, timeBuf_);
        for (std::size_t n = 0; n < blockSize_; ++n) {
            audioBlock[n] = timeBuf_[n] + overlapTail_[n];
            overlapTail_[n] = timeBuf_[n + blockSize_];
        }

        fdlWritePos_ = (fdlWritePos_ + 1) % numPartitions_;
    }

private:
    void computeRealFFT(const std::vector<float>& in, std::vector<Complex>& out) noexcept;
    void computeRealIFFT(const std::vector<Complex>& in, std::vector<float>& out) noexcept;

    std::size_t blockSize_ = 128;
    std::size_t fftSize_ = 256;
    std::size_t numBins_ = 129;
    std::size_t numPartitions_ = 0;
    std::size_t fdlWritePos_ = 0;

    std::vector<std::vector<Complex>> irPartitions_;
    std::vector<std::vector<Complex>> fdl_;
    std::vector<Complex> accumSpectrum_;
    std::vector<float> timeBuf_;
    std::vector<float> overlapTail_;
};

// Full stereo hybrid engine
class HybridNeuralEngine {
public:
    void prepare(double sampleRate, std::size_t blockSize, const std::vector<float>& cabinetIR) {
        for (std::size_t ch = 0; ch < 2; ++ch) {
            preEQ_[ch].setHighShelf(sampleRate, 3500.0f, 1.5f);
            tubeCore_[ch].prepare(sampleRate);
            convolver_[ch].prepare(blockSize, cabinetIR);
        }
    }

    void processStereoBlock(float* left, float* right, std::size_t numSamples, float driveKnob) noexcept {
        float* channels[2] = { left, right };
        for (std::size_t ch = 0; ch < 2; ++ch) {
            float* buf = channels[ch];
            for (std::size_t n = 0; n < numSamples; ++n) {
                float s = preEQ_[ch].process(buf[n]);
                buf[n] = tubeCore_[ch].processSample(s, driveKnob);
            }
            convolver_[ch].processBlock(buf);
        }
    }

private:
    std::array<BiquadFilter, 2> preEQ_;
    std::array<NeuralTubeChannel, 2> tubeCore_;
    std::array<PartitionedConvolver, 2> convolver_;
};

} // namespace dsp