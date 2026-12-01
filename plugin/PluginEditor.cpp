#include "PluginEditor.h"
#include <algorithm>

NeuralTubeEditor::NeuralTubeEditor(NeuralTubeProcessor& p)
    : AudioProcessorEditor(&p), processor_(p)
{
    auto setupKnob = [this](juce::Slider& s, juce::Label& l, const juce::String& name) {
        s.setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);
        s.setTextBoxStyle(juce::Slider::TextBoxBelow, false, 70, 20);
        addAndMakeVisible(s);

        l.setText(name, juce::dontSendNotification);
        l.setJustificationType(juce::Justification::centred);
        addAndMakeVisible(l);
    };

    setupKnob(driveSlider_, driveLabel_, "TUBE DRIVE");
    setupKnob(mixSlider_,   mixLabel_,   "DRY / WET MIX");
    addAndMakeVisible(cabToggle_);

    driveAttach_ = std::make_unique<SliderAttach>(processor_.apvts, "drive", driveSlider_);
    mixAttach_   = std::make_unique<SliderAttach>(processor_.apvts, "mix",   mixSlider_);
    cabAttach_   = std::make_unique<ButtonAttach>(processor_.apvts, "cab",   cabToggle_);

    setSize(460, 260);
    startTimerHz(60);
}

void NeuralTubeEditor::timerCallback() {
    float peak = 0.0f;
    bool gotSample = false;
    while (processor_.outputMeterQueue.tryPop(peak)) {
        displayLevel_ = std::max(displayLevel_ * 0.85f, peak);
        gotSample = true;
    }

    if (!gotSample) {
        displayLevel_ *= 0.88f;
    }
    repaint();
}

void NeuralTubeEditor::paint(juce::Graphics& g) {
    g.fillAll(juce::Colour(0xff0d1117));

    // Output level meter bar
    const auto barArea = juce::Rectangle<float>(24.0f, static_cast<float>(getHeight()) - 30.0f,
                                                static_cast<float>(getWidth()) - 48.0f, 12.0f);
    g.setColour(juce::Colour(0xff1c2430));
    g.fillRoundedRectangle(barArea, 4.0f);

    const float clamped = std::clamp(displayLevel_, 0.0f, 1.0f);
    g.setColour(clamped > 0.92f ? juce::Colours::orangered : juce::Colour(0xff00ff66));
    g.fillRoundedRectangle(barArea.withWidth(barArea.getWidth() * clamped), 4.0f);
}

void NeuralTubeEditor::resized() {
    driveLabel_.setBounds(30, 16, 150, 20);
    driveSlider_.setBounds(30, 40, 150, 140);

    mixLabel_.setBounds(200, 16, 150, 20);
    mixSlider_.setBounds(200, 40, 150, 140);

    cabToggle_.setBounds(355, 95, 95, 30);
}