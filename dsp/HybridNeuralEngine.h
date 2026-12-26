#pragma once
#include <RTNeural/RTNeural.h>
#include <json.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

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
        const float safeFs = static_cast<float>(std::max(fs, 1000.0));
        const float clampedFreq = std::clamp(freqHz, 20.0f, safeFs * 0.45f);
        const float A = std::pow(10.0f, gainDb / 40.0f);
        const float w0 = 2.0f * std::numbers::pi_v<float> * clampedFreq / safeFs;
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

class DCBlocker {
public:
    void prepare(double sampleRate, double cutoffHz = 5.0) noexcept {
        r_ = static_cast<float>(std::exp(-2.0 * std::numbers::pi * cutoffHz / sampleRate));
        reset();
    }

    [[nodiscard]] inline float process(float x) noexcept {
        const float y = x - xPrev_ + r_ * yPrev_;
        xPrev_ = x;
        yPrev_ = y;
        return y;
    }

    void reset() noexcept { xPrev_ = 0.0f; yPrev_ = 0.0f; }

private:
    float r_ = 0.9993f;
    float xPrev_ = 0.0f;
    float yPrev_ = 0.0f;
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
        // Align and pad input vector to the active SIMD register width (e.g. 16B NEON/SSE, 32B AVX, 64B AVX-512)
#if RTNEURAL_USE_XSIMD
        constexpr std::size_t kSimdWidth = xsimd::simd_type<float>::size;
        constexpr std::size_t kInputAlign = alignof(xsimd::simd_type<float>);
        constexpr std::size_t kAlignedInputElems =
            ((4 + kSimdWidth - 1) / kSimdWidth) * kSimdWidth;
#else
        constexpr std::size_t kInputAlign = RTNEURAL_DEFAULT_ALIGNMENT;
        constexpr std::size_t kAlignedInputElems = 4;
#endif
        alignas(kInputAlign) float u[kAlignedInputElems] = {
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

// Zero-dependency, allocation-free Radix-2 FFT (precomputes twiddles in prepare)
class Radix2FFT {
public:
    struct Complex {
        float re = 0.0f;
        float im = 0.0f;
    };

    void prepare(std::size_t fftSize) {
        size_ = fftSize;
        const std::size_t bits = static_cast<std::size_t>(std::countr_zero(fftSize));

        bitRev_.resize(size_);
        for (std::size_t i = 0; i < size_; ++i) {
            std::size_t rev = 0;
            for (std::size_t b = 0; b < bits; ++b) {
                if ((i >> b) & 1U) rev |= (1ULL << (bits - 1U - b));
            }
            bitRev_[i] = rev;
        }

        twiddlesFwd_.resize(size_ / 2);
        for (std::size_t k = 0; k < size_ / 2; ++k) {
            const float angle = -2.0f * std::numbers::pi_v<float> * static_cast<float>(k)
                                / static_cast<float>(size_);
            twiddlesFwd_[k] = Complex{ std::cos(angle), std::sin(angle) };
        }
    }

    void transform(std::vector<Complex>& data, bool inverse) const noexcept {
        Complex* d = data.data();
        const std::size_t* br = bitRev_.data();
        const Complex* twTable = twiddlesFwd_.data();

        for (std::size_t i = 0; i < size_; ++i) {
            const std::size_t j = br[i];
            if (i < j) std::swap(d[i], d[j]);
        }

        const float invSign = inverse ? -1.0f : 1.0f;

        for (std::size_t len = 2; len <= size_; len <<= 1U) {
            const std::size_t halfLen = len >> 1U;
            const std::size_t step = size_ / len;
            for (std::size_t i = 0; i < size_; i += len) {
                for (std::size_t j = 0; j < halfLen; ++j) {
                    const Complex tw = twTable[j * step];
                    const float wr = tw.re;
                    const float wi = tw.im * invSign;
                    const Complex u = d[i + j];
                    const Complex x = d[i + j + halfLen];
                    // Explicit real/imag mul avoids slow IEEE Annex G __mulsc3 calls
                    const float vr = x.re * wr - x.im * wi;
                    const float vi = x.re * wi + x.im * wr;
                    d[i + j]           = { u.re + vr, u.im + vi };
                    d[i + j + halfLen] = { u.re - vr, u.im - vi };
                }
            }
        }

        if (inverse) {
            const float invN = 1.0f / static_cast<float>(size_);
            for (std::size_t i = 0; i < size_; ++i) {
                d[i].re *= invN;
                d[i].im *= invN;
            }
        }
    }

private:
    std::size_t size_ = 0;
    std::vector<std::size_t> bitRev_;
    std::vector<Complex> twiddlesFwd_;
};

// Uniform partitioned FFT convolver with contiguous flat spectral buffers
class PartitionedConvolver {
public:
    using Complex = Radix2FFT::Complex;

    // Pre-allocates all buffers off the audio thread
    void prepare(std::size_t blockSize, const std::vector<float>& impulseResponse) {
        blockSize_ = std::bit_ceil(std::max<std::size_t>(1, blockSize));
        fftSize_ = blockSize_ * 2;
        numBins_ = fftSize_ / 2 + 1;
        fft_.prepare(fftSize_);

        const std::vector<float> safeIR = impulseResponse.empty()
                                            ? std::vector<float>{ 1.0f }
                                            : impulseResponse;
        numPartitions_ = (safeIR.size() + blockSize_ - 1) / blockSize_;

        irPartitions_.assign(numPartitions_ * numBins_, Complex{ 0.0f, 0.0f });
        fdl_.assign(numPartitions_ * numBins_, Complex{ 0.0f, 0.0f });
        accumSpectrum_.assign(numBins_, Complex{ 0.0f, 0.0f });
        fftScratch_.assign(fftSize_, Complex{ 0.0f, 0.0f });
        timeBuf_.assign(fftSize_, 0.0f);
        overlapTail_.assign(blockSize_, 0.0f);
        inFifo_.assign(blockSize_, 0.0f);
        outFifo_.assign(blockSize_, 0.0f);

        // Slice IR into chunks of size N, zero-pad to 2N, and pre-compute forward FFTs
        for (std::size_t p = 0; p < numPartitions_; ++p) {
            std::fill(timeBuf_.begin(), timeBuf_.end(), 0.0f);
            const std::size_t start = p * blockSize_;
            const std::size_t count = std::min(blockSize_, safeIR.size() - start);
            std::copy_n(safeIR.data() + start, count, timeBuf_.data());
            computeRealFFT(timeBuf_.data(), irPartitions_.data() + p * numBins_);
        }

        reset();
    }

    void reset() noexcept {
        std::fill(fdl_.begin(), fdl_.end(), Complex{ 0.0f, 0.0f });
        std::fill(overlapTail_.begin(), overlapTail_.end(), 0.0f);
        std::fill(inFifo_.begin(), inFifo_.end(), 0.0f);
        std::fill(outFifo_.begin(), outFifo_.end(), 0.0f);
        fdlWritePos_ = 0;
        fifoPos_ = 0;
    }

    // Decouples irregular DAW buffer sizes from fixed blockSize_ (latency = blockSize_)
    [[nodiscard]] inline float processSample(float x) noexcept {
        const float y = outFifo_[fifoPos_];
        inFifo_[fifoPos_] = x;
        ++fifoPos_;

        if (fifoPos_ == blockSize_) {
            std::copy_n(inFifo_.data(), blockSize_, outFifo_.data());
            processBlock(outFifo_.data());
            fifoPos_ = 0;
        }
        return y;
    }

    void processBlock(float* audioBlock) noexcept {
        std::copy_n(audioBlock, blockSize_, timeBuf_.data());
        std::fill(timeBuf_.begin() + static_cast<std::ptrdiff_t>(blockSize_), timeBuf_.end(), 0.0f);

        Complex* fdlCurr = fdl_.data() + fdlWritePos_ * numBins_;
        computeRealFFT(timeBuf_.data(), fdlCurr);

        Complex* acc = accumSpectrum_.data();
        std::fill_n(acc, numBins_, Complex{ 0.0f, 0.0f });

        for (std::size_t p = 0; p < numPartitions_; ++p) {
            const std::size_t fdlIdx = (fdlWritePos_ + numPartitions_ - p) % numPartitions_;
            const Complex* X = fdl_.data() + fdlIdx * numBins_;
            const Complex* H = irPartitions_.data() + p * numBins_;
            for (std::size_t k = 0; k < numBins_; ++k) {
                acc[k].re += X[k].re * H[k].re - X[k].im * H[k].im;
                acc[k].im += X[k].re * H[k].im + X[k].im * H[k].re;
            }
        }

        computeRealIFFT(acc, timeBuf_.data());
        float* overlap = overlapTail_.data();
        const float* timeOut = timeBuf_.data();
        for (std::size_t n = 0; n < blockSize_; ++n) {
            audioBlock[n] = timeOut[n] + overlap[n];
            overlap[n] = timeOut[n + blockSize_];
        }

        fdlWritePos_ = (fdlWritePos_ + 1) % numPartitions_;
    }

    [[nodiscard]] std::size_t getLatencySamples() const noexcept { return blockSize_; }

private:
    void computeRealFFT(const float* in, Complex* out) noexcept {
        Complex* scratch = fftScratch_.data();
        for (std::size_t i = 0; i < fftSize_; ++i) {
            scratch[i] = Complex{ in[i], 0.0f };
        }
        fft_.transform(fftScratch_, false);
        std::copy_n(scratch, numBins_, out);
    }

    void computeRealIFFT(const Complex* in, float* out) noexcept {
        Complex* scratch = fftScratch_.data();
        scratch[0] = in[0];
        for (std::size_t k = 1; k < numBins_ - 1; ++k) {
            scratch[k] = in[k];
            scratch[fftSize_ - k] = Complex{ in[k].re, -in[k].im };
        }
        scratch[numBins_ - 1] = in[numBins_ - 1];

        fft_.transform(fftScratch_, true);
        for (std::size_t i = 0; i < fftSize_; ++i) {
            out[i] = scratch[i].re;
        }
    }

    Radix2FFT fft_;
    std::size_t blockSize_ = 128;
    std::size_t fftSize_ = 256;
    std::size_t numBins_ = 129;
    std::size_t numPartitions_ = 1;
    std::size_t fdlWritePos_ = 0;
    std::size_t fifoPos_ = 0;

    std::vector<Complex> irPartitions_;
    std::vector<Complex> fdl_;
    std::vector<Complex> accumSpectrum_;
    std::vector<Complex> fftScratch_;
    std::vector<float> timeBuf_;
    std::vector<float> overlapTail_;
    std::vector<float> inFifo_;
    std::vector<float> outFifo_;
};

class FixedDelayLine {
public:
    void prepare(std::size_t delaySamples) {
        buf_.assign(std::max<std::size_t>(1, delaySamples), 0.0f);
        writePos_ = 0;
    }

    void reset() noexcept {
        std::fill(buf_.begin(), buf_.end(), 0.0f);
        writePos_ = 0;
    }

    [[nodiscard]] inline float process(float x) noexcept {
        const float out = buf_[writePos_];
        buf_[writePos_] = x;
        writePos_ = (writePos_ + 1) % buf_.size();
        return out;
    }

private:
    std::vector<float> buf_{ 128, 0.0f };
    std::size_t writePos_ = 0;
};

// Full stereo hybrid engine with gain-staged neural drive, unity cab IR, and anti-overload ceiling
class HybridNeuralEngine {
public:
    static constexpr std::size_t kPartitionSize = 128;

    void loadPyTorchWeights(const nlohmann::json& modelJson) {
        for (auto& ch : tubeCore_) ch.loadPyTorchWeights(modelJson);
    }

    void prepare(double sampleRate, const std::vector<float>& cabinetIR) {
        prepare(sampleRate, kPartitionSize, cabinetIR);
    }

    void prepare(double sampleRate, std::size_t partitionSize, const std::vector<float>& cabinetIR) {
        partitionSize_ = std::bit_ceil(std::max<std::size_t>(1, partitionSize));
        for (std::size_t ch = 0; ch < 2; ++ch) {
            preEQ_[ch].setHighShelf(sampleRate, 3500.0f, 1.5f);
            tubeCore_[ch].prepare(sampleRate);
            dcBlocker_[ch].prepare(sampleRate, 5.0);
            convolver_[ch].prepare(partitionSize_, cabinetIR);
            dryDelay_[ch].prepare(partitionSize_);
            cabBypassDelay_[ch].prepare(partitionSize_);
            cachedDrive_[ch] = -1.0f;
            cachedPreGain_[ch] = 1.0f;
            cachedPostGain_[ch] = 1.0f;
        }
    }

    void reset() noexcept {
        for (std::size_t ch = 0; ch < 2; ++ch) {
            preEQ_[ch].reset();
            tubeCore_[ch].reset();
            dcBlocker_[ch].reset();
            convolver_[ch].reset();
            dryDelay_[ch].reset();
            cabBypassDelay_[ch].reset();
        }
    }

    // Resets only the wet path (used when re-engaging from full bypass)
    void resetWetPath() noexcept {
        for (std::size_t ch = 0; ch < 2; ++ch) {
            preEQ_[ch].reset();
            tubeCore_[ch].reset();
            dcBlocker_[ch].reset();
            convolver_[ch].reset();
            cabBypassDelay_[ch].reset();
        }
    }

    // Zero-overhead bypass path preserving exact 128-sample PDC alignment
    [[nodiscard]] inline float processBypassSample(int channel, float x) noexcept {
        if (!std::isfinite(x)) x = 0.0f;
        const std::size_t ch = static_cast<std::size_t>(std::clamp(channel, 0, 1));
        return dryDelay_[ch].process(x);
    }

    // Per-sample entry point with smooth cabinet crossfade (cabMix in [0, 1])
    [[nodiscard]] inline float processSample(int channel, float x, float drive,
                                             float mix, float cabMix) noexcept {
        if (!std::isfinite(x)) x = 0.0f;

        const std::size_t ch = static_cast<std::size_t>(std::clamp(channel, 0, 1));
        const float clampedDrive = std::clamp(drive, 0.0f, 1.0f);
        const float clampedMix   = std::clamp(mix, 0.0f, 1.0f);
        const float clampedCab   = std::clamp(cabMix, 0.0f, 1.0f);

        // Cache exponential drive taper & auto-makeup gain when drive is steady
        if (clampedDrive != cachedDrive_[ch]) {
            cachedDrive_[ch] = clampedDrive;
            // Smooth musical drive sweep: 0.36x (-8.9 dB clean) -> 1.08x -> 3.24x (+10.2 dB saturated)
            cachedPreGain_[ch] = 0.36f * std::exp(2.19722458f * clampedDrive);
            // Auto-makeup keeps perceived loudness consistent across DRIVE 0%..100%
            cachedPostGain_[ch] = 0.56f + 0.44f * std::exp(-3.6f * clampedDrive);
        }

        const float eq = preEQ_[ch].process(x);
        // Keep input within the GRU's trained operating range so the residual skip never explodes
        // (smooth C-infinity algebraic soft saturation using hardware fsqrt instead of libm tanh)
        constexpr float kPreSoftLimit = 0.72f;
        const float uPre = (cachedPreGain_[ch] * eq) * (1.0f / kPreSoftLimit);
        const float driven = kPreSoftLimit * (uPre / std::sqrt(1.0f + uPre * uPre));
        const float tubeRaw = tubeCore_[ch].processSample(driven, clampedDrive);
        const float tube = dcBlocker_[ch].process(tubeRaw * cachedPostGain_[ch]);

        const float cabOut = convolver_[ch].processSample(tube);
        const float bypassOut = cabBypassDelay_[ch].process(tube);
        const float wetRaw = bypassOut + clampedCab * (cabOut - bypassOut);
        const float wet = softCeiling(wetRaw);

        const float alignedDry = dryDelay_[ch].process(x);
        return alignedDry + clampedMix * (wet - alignedDry);
    }

    // Backwards-compatible bool overload
    [[nodiscard]] inline float processSample(int channel, float x, float drive,
                                             float mix, bool cabEnabled) noexcept {
        return processSample(channel, x, drive, mix, cabEnabled ? 1.0f : 0.0f);
    }

    // Block helper (channel-outer for optimal L1 cache & NEON register reuse)
    void processStereoBlock(float* left, float* right, std::size_t numSamples,
                            float driveKnob, float mix = 1.0f, bool cabEnabled = true) noexcept {
        const float cabMix = cabEnabled ? 1.0f : 0.0f;
        float* channels[2] = { left, right };
        for (std::size_t ch = 0; ch < 2; ++ch) {
            if (channels[ch] == nullptr) continue;
            float* buf = channels[ch];
            for (std::size_t n = 0; n < numSamples; ++n) {
                buf[n] = processSample(static_cast<int>(ch), buf[n], driveKnob, mix, cabMix);
            }
        }
    }

    [[nodiscard]] int getLatencySamples() const noexcept {
        return static_cast<int>(partitionSize_);
    }

private:
    // Transparent C1 soft output ceiling: linear 1:1 up to -1.4 dBFS (0.85), asymptotes at -0.18 dBFS (0.98)
    [[nodiscard]] static inline float softCeiling(float y) noexcept {
        if (!std::isfinite(y)) return 0.0f;
        constexpr float kThresh = 0.85f;
        constexpr float kHeadroom = 0.13f;
        const float a = std::abs(y);
        if (a <= kThresh) return y;
        const float limited = kThresh + kHeadroom * std::tanh((a - kThresh) * (1.0f / kHeadroom));
        return std::copysign(limited, y);
    }

    std::size_t partitionSize_ = kPartitionSize;
    std::array<BiquadFilter, 2> preEQ_;
    std::array<NeuralTubeChannel, 2> tubeCore_;
    std::array<DCBlocker, 2> dcBlocker_;
    std::array<PartitionedConvolver, 2> convolver_;
    std::array<FixedDelayLine, 2> dryDelay_;
    std::array<FixedDelayLine, 2> cabBypassDelay_;
    std::array<float, 2> cachedDrive_{ -1.0f, -1.0f };
    std::array<float, 2> cachedPreGain_{ 1.0f, 1.0f };
    std::array<float, 2> cachedPostGain_{ 1.0f, 1.0f };
};

} // namespace dsp