#pragma once
#include <juce_gui_basics/juce_gui_basics.h>

class MatrixLookAndFeel final : public juce::LookAndFeel_V4 {
public:
    static inline const juce::Colour kBgDark      { 0xff060b08 };
    static inline const juce::Colour kGridDim     { 0xff0f2e1c };
    static inline const juce::Colour kPhosphor    { 0xff00ff66 };
    static inline const juce::Colour kPhosphorHot { 0xffccffe0 };

    void drawRotarySlider(juce::Graphics& g, int x, int y, int width, int height,
                          float sliderPos, float startAngle, float endAngle,
                          juce::Slider&) override
    {
        const float radius = static_cast<float>(juce::jmin(width, height)) * 0.42f;
        const float cx = static_cast<float>(x) + static_cast<float>(width) * 0.5f;
        const float cy = static_cast<float>(y) + static_cast<float>(height) * 0.5f;
        const float angle = startAngle + sliderPos * (endAngle - startAngle);

        // dark recessed dial + thin segmented ring
        g.setColour(juce::Colour(0xff0a140e));
        g.fillEllipse(cx - radius, cy - radius, radius * 2.0f, radius * 2.0f);
        g.setColour(kGridDim);
        g.drawEllipse(cx - radius, cy - radius, radius * 2.0f, radius * 2.0f, 1.5f);

        // background track arc
        juce::Path bgArc;
        bgArc.addCentredArc(cx, cy, radius + 6.0f, radius + 6.0f, 0.0f, startAngle, endAngle, true);
        g.setColour(kGridDim);
        g.strokePath(bgArc, juce::PathStrokeType(2.5f));

        // active value arc — 2-pass phosphor glow (wide dim halo + crisp hot core)
        juce::Path valArc;
        valArc.addCentredArc(cx, cy, radius + 6.0f, radius + 6.0f, 0.0f, startAngle, angle, true);

        g.setColour(kPhosphor.withAlpha(0.22f));
        g.strokePath(valArc, juce::PathStrokeType(9.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

        g.setColour(kPhosphor);
        g.strokePath(valArc, juce::PathStrokeType(2.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

        // crisp glowing pointer needle
        juce::Path needle;
        needle.startNewSubPath(0.0f, -radius * 0.35f);
        needle.lineTo(0.0f, -radius * 0.88f);
        needle.applyTransform(juce::AffineTransform::rotation(angle).translated(cx, cy));

        g.setColour(kPhosphorHot);
        g.strokePath(needle, juce::PathStrokeType(2.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }

    // call once in Editor::resized() to bake scanlines into a cached juce::Image
    static juce::Image buildScanlineOverlay(int width, int height) {
        juce::Image overlay(juce::Image::ARGB, width, height, true);
        juce::Graphics g(overlay);
        g.setColour(juce::Colours::black.withAlpha(0.18f));
        for (int y = 0; y < height; y += 3) {
            g.fillRect(0, y, width, 1);
        }
        return overlay;
    }
};