#include "PluginProcessor.h"
#include "PluginEditor.h"
#include <juce_audio_formats/juce_audio_formats.h>

#ifdef HAS_EMBEDDED_ASSETS
    #include "BinaryData.h"
#endif

NeuralTubeProcessor::NeuralTubeProcessor()
    : AudioProcessor(BusesProperties()
          .withInput("Input", juce::AudioChannelSet::stereo(), true)
          .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      apvts(*this, nullptr, "PARAMETERS", createParameterLayout())
{
    driveAtomic_ = apvts.getRawParameterValue("drive");
    mixAtomic_   = apvts.getRawParameterValue("mix");
    cabAtomic_   = apvts.getRawParameterValue("cab");

    loadEmbeddedAssets();
}

juce::AudioProcessorValueTreeState::ParameterLayout NeuralTubeProcessor::createParameterLayout() {
    std::vector<std::unique_ptr<juce::RangedAudioParameter>> params;
    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{ "drive", 1 }, "Tube Drive", 0.0f, 1.0f, 0.5f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{ "mix", 1 }, "Dry/Wet Mix", 0.0f, 1.0f, 1.0f));
    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{ "cab", 1 }, "Cabinet IR", true));
    return { params.begin(), params.end() };
}

void NeuralTubeProcessor::loadEmbeddedAssets() {
#ifdef HAS_EMBEDDED_ASSETS
    // parse embedded PyTorch GRU weights from BinaryData
    const std::string jsonStr(BinaryData::tube_gru_h16_json,
                              static_cast<std::size_t>(BinaryData::tube_gru_h16_jsonSize));
    auto parsedJson = nlohmann::json::parse(jsonStr);
    engine_.loadPyTorchWeights(parsedJson);

    // decode embedded 48 kHz mono cabinet IR WAV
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
    }
#endif
}

bool NeuralTubeProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const {
    const auto mainIn  = layouts.getMainInputChannelSet();
    const auto mainOut = layouts.getMainOutputChannelSet();

    if (mainOut != juce::AudioChannelSet::mono() && mainOut != juce::AudioChannelSet::stereo())
        return false;

    return mainIn == mainOut;
}

void NeuralTubeProcessor::prepareToPlay(double sampleRate, int /*samplesPerBlock*/) {
    driveSmoother_.reset(sampleRate, 0.015);
    mixSmoother_.reset(sampleRate, 0.015);
    driveSmoother_.setCurrentAndTargetValue(driveAtomic_->load(std::memory_order_relaxed));
    mixSmoother_.setCurrentAndTargetValue(mixAtomic_->load(std::memory_order_relaxed));

    engine_.prepare(sampleRate, cabinetIR_);
    setLatencySamples(engine_.getLatencySamples());
}

void NeuralTubeProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& /*midi*/) {
    dsp::rt::ScopedNoDenormals noDenormals;

    const int numSamples  = buffer.getNumSamples();
    const int numChannels = std::min(buffer.getNumChannels(), 2);
    if (numSamples == 0 || numChannels == 0) return;

    driveSmoother_.setTargetValue(driveAtomic_->load(std::memory_order_relaxed));
    mixSmoother_.setTargetValue(mixAtomic_->load(std::memory_order_relaxed));
    const bool cabEnabled = cabAtomic_->load(std::memory_order_relaxed) >= 0.5f;

    float blockPeak = 0.0f;

    for (int n = 0; n < numSamples; ++n) {
        const float drive = driveSmoother_.getNextValue();
        const float mix   = mixSmoother_.getNextValue();

        for (int ch = 0; ch < numChannels; ++ch) {
            float* data = buffer.getWritePointer(ch);
            data[n] = engine_.processSample(ch, data[n], drive, mix, cabEnabled);
            blockPeak = std::max(blockPeak, std::abs(data[n]));
        }
    }

    // tmemetry push to UI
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