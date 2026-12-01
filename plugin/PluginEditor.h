#pragma once
#include "PluginProcessor.h"

class NeuralTubeEditor final : public juce::AudioProcessorEditor, private juce::Timer {
public:
    explicit NeuralTubeEditor(NeuralTubeProcessor& processor);
    ~NeuralTubeEditor() override = default;

    void paint(juce::Graphics& g) override;
    void resized() override;

private:
    void timerCallback() override;

    using SliderAttach = juce::AudioProcessorValueTreeState::SliderAttachment;
    using ButtonAttach = juce::AudioProcessorValueTreeState::ButtonAttachment;

    NeuralTubeProcessor& processor_;
    juce::Slider driveSlider_, mixSlider_;
    juce::Label driveLabel_, mixLabel_;
    juce::ToggleButton cabToggle_{ "Cabinet IR" };

    std::unique_ptr<SliderAttach> driveAttach_, mixAttach_;
    std::unique_ptr<ButtonAttach> cabAttach_;

    float displayLevel_ = 0.0f;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(NeuralTubeEditor)
};