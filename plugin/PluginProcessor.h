#pragma once
#include <juce_audio_processors/juce_audio_processors.h>
#include <atomic>
#include <vector>
#include "HybridNeuralEngine.h"
#include "LockFreeSPSCQueue.h"

class NeuralTubeProcessor final : public juce::AudioProcessor {
public:
    NeuralTubeProcessor();
    ~NeuralTubeProcessor() override = default;

    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override {}
    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;
    void processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return "NeuralTube Hybrid"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 0.05; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return "Default"; }
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;

    // Lock-free bridges read by PluginEditor on the UI thread
    juce::AudioProcessorValueTreeState apvts;
    dsp::rt::LockFreeSPSCQueue<float, 256> outputMeterQueue;
    dsp::rt::LockFreeSPSCQueue<float, 2048> scopeQueue;

    std::atomic<double> reportedSampleRate{ 48000.0 };
    std::atomic<int> reportedBlockSize{ 128 };

private:
    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();
    void loadEmbeddedAssets();
    [[nodiscard]] std::vector<float> buildResampledCabinetIR(double targetSampleRate) const;

    std::atomic<float>* driveAtomic_  = nullptr;
    std::atomic<float>* mixAtomic_    = nullptr;
    std::atomic<float>* cabAtomic_    = nullptr;
    std::atomic<float>* activeAtomic_ = nullptr;

    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> driveSmoother_;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> mixSmoother_;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> cabMixSmoother_;

    dsp::HybridNeuralEngine engine_;
    std::vector<float> cabinetIR_{ 1.0f };
    double cabinetIRSampleRate_ = 48000.0;
    bool wasFullyBypassed_ = false;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(NeuralTubeProcessor)
};