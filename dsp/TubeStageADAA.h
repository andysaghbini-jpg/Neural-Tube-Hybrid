#pragma once
#include <cmath>
#include <algorithm>
#include <numbers>

namespace dsp {

class TubeStageADAA {
public:
    void prepare(double sampleRate) noexcept {
        const double cutoffHz = 5.0;
        dcCoeffR_ = static_cast<float>(std::exp(-2.0 * std::numbers::pi * cutoffHz / sampleRate));
        reset(); 
    }

    void reset() noexcept {
        uPrev_ = 0.0f;
        F1Prev_ = 0.0f;
        dryPrev_ = 0.0f;
        dcInPrev_ = 0.0f;
        dcOutPrev_ = 0.0f;
    }

    void setParameters(float drive, float bias, float mix) noexcept {
        drive_ = std::max(0.01f, drive);
        bias_ = std::clamp(bias, -1.5f, 1.5f);
        mix_ = std::clamp(mix, 0.0f, 1.0f);
        biasOffset_ = std::tanh(bias_);
    }

    [[nodiscard]] inline float processSample(float x) noexcept {
        // u[n] = drive * x[n] + bias
        const float u = drive_ * x + bias_;
        const float F1Curr = computeAntiderivative(u);
        const float du = u - uPrev_;

        // First order ADAA
        float wet = 0.0f;
        if (std::abs(du) < kEpsilon) {
            wet = std::tanh(0.5f * (u + uPrev_));
        } else {
            wet = (F1Curr - F1Prev_) / du;
        }

        uPrev_ = u;
        F1Prev_ = F1Curr;

        wet -= biasOffset_;
        const float dcBlocked = wet - dcInPrev_ + dcCoeffR_ * dcOutPrev_;
        dcInPrev_ = wet;
        dcOutPrev_ = dcBlocked;

        const float delayedDry = 0.5f * (x + dryPrev_);
        dryPrev_ = x;
        return (1.0f - mix_) * delayedDry + mix_ * dcBlocked;
    }

    void processBlock(float* buffer, int numSamples) noexcept {
        for (int n = 0; n < numSamples; ++n) {
            buffer[n] = processSample(buffer[n]);
        }
    }

private:
    static constexpr float kEpsilon = 1.0e-5f;
    static constexpr float kLn2 = 0.69314718056f;

    [[nodiscard]] static inline float computeAntiderivative(float u) noexcept {
        const float absU = std::abs(u);
        return absU + std::log1pf(std::exp(-2.0f * absU)) - kLn2;
    }

    float drive_ = 2.0f;
    float bias_ = 0.2f;
    float mix_ = 1.0f;
    float biasOffset_ = 0.0f;
    float dcCoeffR_ = 0.9993f;

    float uPrev_ = 0.0f;
    float F1Prev_ = 0.0f;
    float dryPrev_ = 0.0f;
    float dcInPrev_ = 0.0f;
    float dcOutPrev_ = 0.0f;
};
}