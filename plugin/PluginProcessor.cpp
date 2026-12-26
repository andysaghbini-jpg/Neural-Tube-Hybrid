#include "PluginProcessor.h"
#include "PluginEditor.h"
#include <juce_audio_formats/juce_audio_formats.h>
#include <algorithm>
#include <array>
#include <cmath>

#ifdef HAS_EMBEDDED_ASSETS
    #include "BinaryData.h"
#endif

NeuralTubeProcessor::NeuralTubeProcessor()
    : AudioProcessor(BusesProperties()
          .withInput("Input", juce::AudioChannelSet::stereo(), true)
          .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      apvts(*this, nullptr, "PARAMETERS", createParameterLayout())
{
    driveAtomic_  = apvts.getRawParameterValue("drive");
    mixAtomic_    = apvts.getRawParameterValue("mix");
    cabAtomic_    = apvts.getRawParameterValue("cab");
    activeAtomic_ = apvts.getRawParameterValue("active");

    loadEmbeddedAssets();
    engine_.prepare(48000.0, cabinetIR_);
    setLatencySamples(engine_.getLatencySamples());
}

juce::AudioProcessorValueTreeState::ParameterLayout NeuralTubeProcessor::createParameterLayout() {
    std::vector<std::unique_ptr<juce::RangedAudioParameter>> params;
    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{ "drive", 1 }, "Neural Drive", 0.0f, 1.0f, 0.50f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{ "mix", 1 }, "Dry/Wet Mix", 0.0f, 1.0f, 1.00f));
    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{ "cab", 1 }, "Cabinet IR", true));
    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{ "active", 1 }, "Engine Active", true));
    return { params.begin(), params.end() };
}

void NeuralTubeProcessor::loadEmbeddedAssets() {
#ifdef HAS_EMBEDDED_ASSETS
    // Parse embedded PyTorch GRU weights from BinaryData
    const std::string jsonStr(BinaryData::tube_gru_h16_json,
                              static_cast<std::size_t>(BinaryData::tube_gru_h16_jsonSize));
    auto parsedJson = nlohmann::json::parse(jsonStr);
    engine_.loadPyTorchWeights(parsedJson);

    // Decode embedded 48 kHz mono cabinet IR WAV
    juce::WavAudioFormat wavFormat;
    auto memStream = std::make_unique<juce::MemoryInputStream>(
        BinaryData::cab_4x12_48k_wav,
        static_cast<std::size_t>(BinaryData::cab_4x12_48k_wavSize),
        false);

    if (std::unique_ptr<juce::AudioFormatReader> reader(
            wavFormat.createReaderFor(memStream.release(), true));
        reader != nullptr && reader->lengthInSamples > 0)
    {
        const int numSamples = static_cast<int>(reader->lengthInSamples);
        juce::AudioBuffer<float> irBuffer(1, numSamples);
        reader->read(&irBuffer, 0, numSamples, 0, true, false);
        const float* ptr = irBuffer.getReadPointer(0);
        cabinetIR_.assign(ptr, ptr + numSamples);
        cabinetIRSampleRate_ = (reader->sampleRate > 0.0) ? reader->sampleRate : 48000.0;
    }
#endif
}

std::vector<float> NeuralTubeProcessor::buildResampledCabinetIR(double targetSampleRate) const {
    if (cabinetIR_.size() <= 1 || targetSampleRate <= 0.0
        || std::abs(targetSampleRate - cabinetIRSampleRate_) <= 1.0)
    {
        return cabinetIR_;
    }

    const double ratio = cabinetIRSampleRate_ / targetSampleRate; // source samples per output sample
    const auto outLen = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::lround(static_cast<double>(cabinetIR_.size()) / ratio)));

    // Zero-pad tail so Lagrange interpolator never reads out of bounds
    std::vector<float> paddedIn(cabinetIR_.size() + 8, 0.0f);
    std::copy(cabinetIR_.begin(), cabinetIR_.end(), paddedIn.begin());

    std::vector<float> out(outLen, 0.0f);
    juce::LagrangeInterpolator interp;
    interp.reset();
    interp.process(ratio, paddedIn.data(), out.data(), static_cast<int>(outLen));

    // Scale amplitude by sourceSR / targetSR to preserve unity frequency-domain convolution gain
    const float gainScale = static_cast<float>(ratio);
    for (float& s : out) {
        s *= gainScale;
    }
    return out;
}

bool NeuralTubeProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const {
    const auto mainIn  = layouts.getMainInputChannelSet();
    const auto mainOut = layouts.getMainOutputChannelSet();

    if (mainOut != juce::AudioChannelSet::mono() && mainOut != juce::AudioChannelSet::stereo())
        return false;

    return mainIn == mainOut;
}

void NeuralTubeProcessor::prepareToPlay(double sampleRate, int samplesPerBlock) {
    const double safeSR = (sampleRate > 0.0) ? sampleRate : 48000.0;

    reportedSampleRate.store(safeSR, std::memory_order_relaxed);
    reportedBlockSize.store(samplesPerBlock, std::memory_order_relaxed);

    driveSmoother_.reset(safeSR, 0.015);
    mixSmoother_.reset(safeSR, 0.015);
    cabMixSmoother_.reset(safeSR, 0.015);

    driveSmoother_.setCurrentAndTargetValue(driveAtomic_->load(std::memory_order_relaxed));
    const bool isActive = activeAtomic_->load(std::memory_order_relaxed) >= 0.5f;
    const bool cabOn    = cabAtomic_->load(std::memory_order_relaxed) >= 0.5f;
    mixSmoother_.setCurrentAndTargetValue(isActive ? mixAtomic_->load(std::memory_order_relaxed) : 0.0f);
    cabMixSmoother_.setCurrentAndTargetValue(cabOn ? 1.0f : 0.0f);
    wasFullyBypassed_ = !isActive;

    const auto preparedIR = buildResampledCabinetIR(safeSR);
    engine_.prepare(safeSR, preparedIR);
    setLatencySamples(engine_.getLatencySamples());
}

void NeuralTubeProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& /*midi*/) {
    dsp::rt::ScopedNoDenormals noDenormals;

    const int numSamples  = buffer.getNumSamples();
    const int numChannels = std::min(buffer.getNumChannels(), 2);
    if (numSamples == 0 || numChannels == 0) return;

    for (int ch = numChannels; ch < buffer.getNumChannels(); ++ch) {
        buffer.clear(ch, 0, numSamples);
    }

    reportedBlockSize.store(numSamples, std::memory_order_relaxed);

    const bool isActive   = activeAtomic_->load(std::memory_order_relaxed) >= 0.5f;
    const bool cabEnabled = cabAtomic_->load(std::memory_order_relaxed) >= 0.5f;

    driveSmoother_.setTargetValue(driveAtomic_->load(std::memory_order_relaxed));
    mixSmoother_.setTargetValue(isActive ? mixAtomic_->load(std::memory_order_relaxed) : 0.0f);
    cabMixSmoother_.setTargetValue(cabEnabled ? 1.0f : 0.0f);

    float* chPtrs[2] = {
        buffer.getWritePointer(0),
        (numChannels > 1) ? buffer.getWritePointer(1) : nullptr
    };

    float blockPeak = 0.0f;

    // Fast path when fully bypassed: exact 128-sample PDC dry pass-through with near-zero CPU
    if (!isActive && !mixSmoother_.isSmoothing()) {
        driveSmoother_.skip(numSamples);
        cabMixSmoother_.skip(numSamples);
        wasFullyBypassed_ = true;

        for (int ch = 0; ch < numChannels; ++ch) {
            float* data = chPtrs[ch];
            for (int n = 0; n < numSamples; ++n) {
                const float y = engine_.processBypassSample(ch, data[n]);
                data[n] = y;
                blockPeak = std::max(blockPeak, std::abs(y));
            }
        }
    } else {
        if (wasFullyBypassed_) {
            engine_.resetWetPath();
            wasFullyBypassed_ = false;
        }

        const bool anySmoothing = driveSmoother_.isSmoothing()
                               || mixSmoother_.isSmoothing()
                               || cabMixSmoother_.isSmoothing();

        if (!anySmoothing) {
            // Steady-state channel-outer fast path (keeps GRU state hot in L1 / NEON registers)
            const float drive  = driveSmoother_.getCurrentValue();
            const float mix    = mixSmoother_.getCurrentValue();
            const float cabMix = cabMixSmoother_.getCurrentValue();

            for (int ch = 0; ch < numChannels; ++ch) {
                float* data = chPtrs[ch];
                for (int n = 0; n < numSamples; ++n) {
                    const float y = engine_.processSample(ch, data[n], drive, mix, cabMix);
                    data[n] = y;
                    blockPeak = std::max(blockPeak, std::abs(y));
                }
            }
        } else {
            // Chunked channel-outer smoothing path (zero heap allocation, cache-friendly)
            constexpr int kChunkSize = 64;
            std::array<float, kChunkSize> driveChunk{};
            std::array<float, kChunkSize> mixChunk{};
            std::array<float, kChunkSize> cabChunk{};

            for (int offset = 0; offset < numSamples; offset += kChunkSize) {
                const int len = std::min(kChunkSize, numSamples - offset);
                for (int i = 0; i < len; ++i) {
                    driveChunk[static_cast<std::size_t>(i)] = driveSmoother_.getNextValue();
                    mixChunk[static_cast<std::size_t>(i)]   = mixSmoother_.getNextValue();
                    cabChunk[static_cast<std::size_t>(i)]   = cabMixSmoother_.getNextValue();
                }

                for (int ch = 0; ch < numChannels; ++ch) {
                    float* data = chPtrs[ch] + offset;
                    for (int i = 0; i < len; ++i) {
                        const auto idx = static_cast<std::size_t>(i);
                        const float y = engine_.processSample(
                            ch, data[i], driveChunk[idx], mixChunk[idx], cabChunk[idx]);
                        data[i] = y;
                        blockPeak = std::max(blockPeak, std::abs(y));
                    }
                }
            }
        }
    }

    // Telemetry push to UI (lock-free, wait-free)
    (void) outputMeterQueue.tryPush(blockPeak);
    (void) scopeQueue.pushBlock(buffer.getReadPointer(0), static_cast<std::size_t>(numSamples));
}

juce::AudioProcessorEditor* NeuralTubeProcessor::createEditor() {
    return new NeuralTubeEditor(*this);
}

void NeuralTubeProcessor::getStateInformation(juce::MemoryBlock& destData) {
    auto state = apvts.copyState();
    if (std::unique_ptr<juce::XmlElement> xml(state.createXml()); xml != nullptr) {
        copyXmlToBinary(*xml, destData);
    }
}

void NeuralTubeProcessor::setStateInformation(const void* data, int sizeInBytes) {
    if (std::unique_ptr<juce::XmlElement> xml(getXmlFromBinary(data, sizeInBytes));
        xml != nullptr && xml->hasTagName(apvts.state.getType()))
    {
        apvts.replaceState(juce::ValueTree::fromXml(*xml));
    }
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() {
    return new NeuralTubeProcessor();
}