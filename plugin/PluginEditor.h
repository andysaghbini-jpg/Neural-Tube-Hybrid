#pragma once
#include "PluginProcessor.h"
#include "VintageLookAndFeel.h"
#include <array>
#include <string>
#include <vector>

class NeuralTubeEditor final : public juce::AudioProcessorEditor, private juce::Timer {
public:
    explicit NeuralTubeEditor(NeuralTubeProcessor& processor);
    ~NeuralTubeEditor() override;

    void resized() override;
    void parentHierarchyChanged() override;

private:
    class VintageCanvas final : public juce::Component {
    public:
        VintageCanvas(NeuralTubeProcessor& processor, VintageLookAndFeel& laf);
        ~VintageCanvas() override;

        void paint(juce::Graphics& g) override;
        void resized() override;
        void tickAnimation(double dtSec, bool reducedMotion);

        void updateAudioTelemetry(float peak, const std::array<float, 1024>& history, std::size_t writePos) noexcept;
        [[nodiscard]] juce::Rectangle<int> getScopeRepaintBounds() const noexcept {
            return scopeRect_.toNearestInt().expanded(2);
        }

    private:
        struct RainColumn {
            float x = 0.0f;
            float phasePx = 0.0f;
            float speedPxPerSec = 14.0f;
            float opacity = 0.38f;
            std::string glyphs;
            juce::Image stripImage;
        };

        void buildPaperTextureTile();
        void initRainColumns();
        void buildStaticOverlay();

        void drawHeader(juce::Graphics& g) const;
        void drawFooterStatic(juce::Graphics& g) const;
        void drawFooterDynamic(juce::Graphics& g) const;
        void drawPanelScrews(juce::Graphics& g) const;
        void drawDigitalRain(juce::Graphics& g) const;
        void drawClearZones(juce::Graphics& g) const;
        void drawKnobLabelsStatic(juce::Graphics& g, juce::Point<float> dialCenter,
                                  const juce::String& title, const juce::String& subLabel) const;
        void drawKnobValueDynamic(juce::Graphics& g, juce::Point<float> dialCenter, float value01) const;
        void drawScopeStatic(juce::Graphics& g) const;
        void drawScopeDynamic(juce::Graphics& g) const;

        using SliderAttach = juce::AudioProcessorValueTreeState::SliderAttachment;
        using ButtonAttach = juce::AudioProcessorValueTreeState::ButtonAttachment;

        NeuralTubeProcessor& processor_;
        VintageLookAndFeel& lookAndFeel_;

        juce::Slider driveSlider_;
        juce::Slider mixSlider_;
        juce::ToggleButton cabToggle_{ juce::String::fromUTF8("CAB 4\xC3\x97" "12") };
        juce::ToggleButton bypassToggle_{ "BYPASS" };

        std::unique_ptr<SliderAttach> driveAttach_;
        std::unique_ptr<SliderAttach> mixAttach_;
        std::unique_ptr<ButtonAttach> cabAttach_;
        std::unique_ptr<ButtonAttach> bypassAttach_;

        juce::Image hairlineTile_;
        juce::Image staticOverlay_;
        std::vector<RainColumn> rainCols_;

        juce::Point<float> driveCenter_{ 210.0f, 351.0f };
        juce::Point<float> mixCenter_{ 1190.0f, 351.0f };
        juce::Rectangle<float> scopeRect_{ 405.0f, 246.0f, 590.0f, 304.0f };

        float displayPeak_ = 0.0f;
        std::array<float, 1024> scopeHistory_{};
        std::size_t scopeWritePos_ = 0;
        mutable double cachedFooterSr_ = -1.0;
        mutable int cachedFooterBuf_ = -1;
        mutable int cachedFooterPdc_ = -1;
        mutable juce::String cachedFooterLeft_;
    };

    void timerCallback() override;
    void drainAudioTelemetry(double dtSec) noexcept;
    static bool isReducedMotionEnabled() noexcept;

    static constexpr int kDesignWidth  = 1400;
    static constexpr int kDesignHeight = 780;
    static constexpr float kUiScale    = 0.70f; // 980 x 546 px

    NeuralTubeProcessor& processor_;
    VintageLookAndFeel lookAndFeel_;
    VintageCanvas canvas_;

    static constexpr std::size_t kScopeHistorySize = 1024;
    std::array<float, kScopeHistorySize> scopeHistory_{};
    std::size_t scopeWritePos_ = 0;
    float displayPeak_ = 0.0f;
    bool reducedMotion_ = false;
    double lastTickTimeSec_ = 0.0;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(NeuralTubeEditor)
};