#pragma once
#include <juce_gui_basics/juce_gui_basics.h>
#include <cmath>

#ifdef HAS_EMBEDDED_FONTS
    #include "BinaryData.h"
#endif

class VintageLookAndFeel final : public juce::LookAndFeel_V4 {
public:
    //color palette
    static inline const juce::Colour kPaper          { 0xfff3e7d3 };
    static inline const juce::Colour kInk            { 0xff141414 };
    static inline const juce::Colour kRed            { 0xffd6322b };
    static inline const juce::Colour kToggleDotLit   { 0xffff6a5e };
    static inline const juce::Colour kScopeCore      { 0xffff7a4d };
    static inline const juce::Colour kScopeGlow      { 0xffff8a4d };
    static inline const juce::Colour kSecondaryText  { 0xff5b5750 };
    static inline const juce::Colour kSilkscreen     { 0xff3a362f };
    static inline const juce::Colour kDivider        { 0xffcdbfa6 };
    static inline const juce::Colour kArcUnfilled    { 0xffdccfb8 };
    static inline const juce::Colour kTickMinor      { 0xff9a8e7a };
    static inline const juce::Colour kKnurl          { 0xff3a3a3a };
    static inline const juce::Colour kScopeText      { 0xffd9cdb5 };
    static inline const juce::Colour kScopeGrid      { 0xff3a3a3a };
    static inline const juce::Colour kPeakMeterBg    { 0xff333333 };

    //bezel ring tones
    static inline const juce::Colour kBezelRing1     { 0xffe6d8bd };
    static inline const juce::Colour kBezelRing2     { 0xff9a8e7a };
    static inline const juce::Colour kBezelRing3     { 0xffdccfb8 };
    static inline const juce::Colour kBezelRing4     { 0xffb5a78d };

    VintageLookAndFeel() {
#ifdef HAS_EMBEDDED_FONTS
        tfMichroma_      = juce::Typeface::createSystemTypefaceFor(BinaryData::MichromaRegular_ttf,      BinaryData::MichromaRegular_ttfSize);
        tfPlexMonoReg_   = juce::Typeface::createSystemTypefaceFor(BinaryData::IBMPlexMonoRegular_ttf,   BinaryData::IBMPlexMonoRegular_ttfSize);
        tfPlexMonoBold_  = juce::Typeface::createSystemTypefaceFor(BinaryData::IBMPlexMonoBold_ttf,      BinaryData::IBMPlexMonoBold_ttfSize);
        tfJostMed_       = juce::Typeface::createSystemTypefaceFor(BinaryData::JostMedium_ttf,           BinaryData::JostMedium_ttfSize);
        tfJostSemiBold_  = juce::Typeface::createSystemTypefaceFor(BinaryData::JostSemiBold_ttf,         BinaryData::JostSemiBold_ttfSize);
        tfShareTechMono_ = juce::Typeface::createSystemTypefaceFor(BinaryData::ShareTechMonoRegular_ttf, BinaryData::ShareTechMonoRegular_ttfSize);
#endif
    }

    // typography accessors
    juce::Font fontTitle()     const { return buildFont(tfMichroma_,      20.0f, 0.13f); }
    juce::Font fontSubtitle()  const { return buildFont(tfPlexMonoReg_,   13.0f, 0.00f); }
    juce::Font fontKnobTitle() const { return buildFont(tfJostSemiBold_,  22.0f, 0.15f); }
    juce::Font fontSubLabel()  const { return buildFont(tfJostMed_,       13.0f, 0.18f); }
    juce::Font fontKnobValue() const { return buildFont(tfShareTechMono_, 32.0f, 0.05f); }
    juce::Font fontNumerals()  const { return buildFont(tfJostMed_,       12.0f, 0.5f / 12.0f); }
    juce::Font fontToggle()    const { return buildFont(tfPlexMonoBold_,  13.0f, 0.00f); }
    juce::Font fontScope()     const { return buildFont(tfPlexMonoReg_,   12.0f, 2.0f / 12.0f); }
    juce::Font fontFooter()    const { return buildFont(tfPlexMonoReg_,   13.0f, 0.08f); }
    juce::Font fontRain()      const { return buildFont(tfPlexMonoReg_,   13.0f, 0.00f); }

    // scope bezel + cream screws
    static void drawScrew(juce::Graphics& g, float cx, float cy, float diameter, float angleDeg) {
        const float r = diameter * 0.5f;

        juce::ColourGradient grad(
            kPaper,    cx - r * 0.6f, cy - r * 0.6f,
            kTickMinor, cx + r * 0.7f, cy + r * 0.7f,
            false);
        grad.addColour(0.55, kDivider);
        g.setGradientFill(grad);
        g.fillEllipse(cx - r, cy - r, diameter, diameter);

        g.setColour(kTickMinor);
        g.drawEllipse(cx - r, cy - r, diameter, diameter, 0.9f);

        const float rad = juce::degreesToRadians(angleDeg);
        const float dx = std::cos(rad) * (r * 0.68f);
        const float dy = std::sin(rad) * (r * 0.68f);
        g.setColour(kSilkscreen);
        g.drawLine(cx - dx, cy - dy, cx + dx, cy + dy, diameter > 11.0f ? 1.5f : 1.1f);
    }

    // silkscreen scale printed on the panel
    void drawKnobSilkscreen(juce::Graphics& g, float cx, float cy) const {
        constexpr float kStartRad = juce::MathConstants<float>::pi * 1.25f; // 135 deg bottom-left
        constexpr float kSweepRad = juce::MathConstants<float>::pi * 1.50f; // 270 deg clockwise
        constexpr float kNumeralR = 147.0f;
        constexpr float kTickR    = 128.0f;

        // 40 minor ticks
        g.setColour(kTickMinor);
        for (int step = 0; step <= 50; ++step) {
            if (step % 5 == 0) continue;
            const float a = kStartRad + (static_cast<float>(step) / 50.0f) * kSweepRad;
            const float s = std::sin(a);
            const float c = std::cos(a);
            g.drawLine(cx + (kTickR - 1.5f) * s, cy - (kTickR - 1.5f) * c,
                       cx + (kTickR + 1.5f) * s, cy - (kTickR + 1.5f) * c, 1.25f);
        }

        // 11 major ticks + numerals 0..10
        g.setFont(fontNumerals());
        for (int i = 0; i <= 10; ++i) {
            const float a = kStartRad + (static_cast<float>(i) / 10.0f) * kSweepRad;
            const float s = std::sin(a);
            const float c = std::cos(a);

            g.setColour(kSilkscreen);
            g.drawLine(cx + (kTickR - 4.0f) * s, cy - (kTickR - 4.0f) * c,
                       cx + (kTickR + 4.0f) * s, cy - (kTickR + 4.0f) * c, 2.0f);

            const float nx = cx + kNumeralR * s;
            const float ny = cy - kNumeralR * c;
            g.drawText(juce::String(i),
                       juce::Rectangle<float>(nx - 14.0f, ny - 8.0f, 28.0f, 16.0f),
                       juce::Justification::centred,
                       false);
        }
    }

    // knobs design
    void drawRotarySlider(juce::Graphics& g, int x, int y, int width, int height,
                          float sliderPos, float startAngle, float endAngle,
                          juce::Slider&) override
    {
        const float cx = static_cast<float>(x) + static_cast<float>(width) * 0.5f;
        const float cy = static_cast<float>(y) + static_cast<float>(height) * 0.5f;
        const float angle = startAngle + sliderPos * (endAngle - startAngle);

        // value arc
        constexpr float kArcR = 110.0f;
        juce::Path trackArc;
        trackArc.addCentredArc(cx, cy, kArcR, kArcR, 0.0f, startAngle, endAngle, true);
        g.setColour(kArcUnfilled);
        g.strokePath(trackArc, juce::PathStrokeType(10.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

        if (sliderPos > 0.001f) {
            juce::Path valueArc;
            valueArc.addCentredArc(cx, cy, kArcR, kArcR, 0.0f, startAngle, angle, true);
            g.setColour(kInk);
            g.strokePath(valueArc, juce::PathStrokeType(10.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        }

        // Bakelite body + dashed knurl ring cached once at Retina resolution
        // (avoids expensive createDashedStroke + radial gradients on every paint)
        ensureKnobBodyCache();
        if (knobBodyCache_.isValid()) {
            constexpr float kBodyHalf = 100.0f; // covers knurl radius 92 + 3px stroke + margin
            g.setImageResamplingQuality(juce::Graphics::mediumResamplingQuality);
            g.drawImage(knobBodyCache_,
                        cx - kBodyHalf, cy - kBodyHalf, kBodyHalf * 2.0f, kBodyHalf * 2.0f,
                        0, 0, knobBodyCache_.getWidth(), knobBodyCache_.getHeight());
        }

        // cream pointer
        const float s = std::sin(angle);
        const float c = std::cos(angle);
        juce::Path pointer;
        pointer.startNewSubPath(cx + 30.0f * s, cy - 30.0f * c);
        pointer.lineTo(cx + 70.0f * s, cy - 70.0f * c);
        g.setColour(kPaper);
        g.strokePath(pointer, juce::PathStrokeType(5.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }

    // header toggles
    void drawToggleButton(juce::Graphics& g, juce::ToggleButton& button,
                          bool /*highlighted*/, bool /*down*/) override
    {
        const auto bounds = button.getLocalBounds().toFloat();
        const bool isBypassBtn = static_cast<bool>(button.getProperties().getWithDefault("isBypassButton", false));
        const bool isLit = isBypassBtn ? !button.getToggleState() : button.getToggleState();

        g.setColour(kInk);
        g.fillRoundedRectangle(bounds, 4.0f);
        g.drawRoundedRectangle(bounds.reduced(0.5f), 4.0f, 1.0f);

        // 8 px indicator dot on the left
        constexpr float kDotD = 8.0f;
        const float dotX = bounds.getX() + 18.0f;
        const float dotY = bounds.getCentreY() - kDotD * 0.5f;

        if (isLit) {
            g.setColour(kToggleDotLit);
            g.fillEllipse(dotX, dotY, kDotD, kDotD);
        } else {
            g.setColour(kPaper);
            g.drawEllipse(dotX + 0.75f, dotY + 0.75f, kDotD - 1.5f, kDotD - 1.5f, 1.5f);
        }

        g.setFont(fontToggle());
        g.setColour(kPaper);
        g.drawText(button.getButtonText(),
                   bounds.withTrimmedLeft(18.0f + kDotD + 10.0f).withTrimmedRight(18.0f),
                   juce::Justification::centredLeft,
                   false);
    }

private:
    void ensureKnobBodyCache() const {
        if (knobBodyCache_.isValid()) return;

        constexpr float kLogicalSize = 200.0f; // [-100, +100] around center
        constexpr float kBakeScale = 1.4f;     // matches 0.70 UI scale * 2x Retina
        const int pxSize = static_cast<int>(std::lround(kLogicalSize * kBakeScale));

        knobBodyCache_ = juce::Image(juce::Image::ARGB, pxSize, pxSize, true);
        juce::Graphics g(knobBodyCache_);
        g.addTransform(juce::AffineTransform::scale(kBakeScale));

        constexpr float cx = kLogicalSize * 0.5f;
        constexpr float cy = kLogicalSize * 0.5f;

        // knurl ring
        juce::Path knurlCircle;
        knurlCircle.addCentredArc(cx, cy, 92.0f, 92.0f, 0.0f, 0.0f, juce::MathConstants<float>::twoPi, true);
        const float dashPattern[2] = { 1.6f, 2.4f };
        juce::Path dashedKnurl;
        juce::PathStrokeType knurlStroke(6.0f, juce::PathStrokeType::mitered, juce::PathStrokeType::butt);
        knurlStroke.createDashedStroke(dashedKnurl, knurlCircle, dashPattern, 2);
        g.setColour(kKnurl);
        g.strokePath(dashedKnurl, knurlStroke);

        // bakelite face
        constexpr float kFaceR = 84.0f;
        const float gradCx = (cx - kFaceR) + (kFaceR * 2.0f) * 0.36f;
        const float gradCy = (cy - kFaceR) + (kFaceR * 2.0f) * 0.30f;

        juce::ColourGradient faceGrad(
            juce::Colour(0xff3b3b3b), gradCx, gradCy,
            juce::Colour(0xff0a0a0a), cx + kFaceR, cy + kFaceR,
            true);
        faceGrad.addColour(0.45, juce::Colour(0xff1b1b1b));
        g.setGradientFill(faceGrad);
        g.fillEllipse(cx - kFaceR, cy - kFaceR, kFaceR * 2.0f, kFaceR * 2.0f);

        g.setColour(kTickMinor);
        g.drawEllipse(cx - kFaceR, cy - kFaceR, kFaceR * 2.0f, kFaceR * 2.0f, 2.0f);

        // cap rings
        g.setColour(juce::Colours::white.withAlpha(0.14f));
        g.drawEllipse(cx - 66.0f, cy - 66.0f, 132.0f, 132.0f, 1.5f);

        g.setColour(juce::Colours::black.withAlpha(0.60f));
        g.drawEllipse(cx - 64.0f, cy - 64.0f, 128.0f, 128.0f, 1.5f);

        // upper-left specular highlight
        g.saveState();
        g.addTransform(juce::AffineTransform::rotation(juce::degreesToRadians(-38.0f))
                           .translated(cx - 28.0f, cy - 34.0f));
        g.setColour(juce::Colours::white.withAlpha(0.08f));
        g.fillEllipse(-20.0f, -9.0f, 40.0f, 18.0f);
        g.restoreState();
    }

    static juce::Font buildFont(const juce::Typeface::Ptr& tf, float cssPx, float kerning) {
        juce::Font f = (tf != nullptr)
#if JUCE_MAJOR_VERSION >= 8
            ? juce::Font(juce::FontOptions(tf).withPointHeight(cssPx))
            : juce::Font(juce::FontOptions(juce::Font::getDefaultMonospacedFontName(), cssPx, juce::Font::plain));
#else
            ? juce::Font(tf).withPointHeight(cssPx)
            : juce::Font(juce::Font::getDefaultMonospacedFontName(), cssPx, juce::Font::plain);
#endif
        if (kerning != 0.0f) f.setExtraKerningFactor(kerning);
        return f;
    }

    juce::Typeface::Ptr tfMichroma_;
    juce::Typeface::Ptr tfPlexMonoReg_;
    juce::Typeface::Ptr tfPlexMonoBold_;
    juce::Typeface::Ptr tfJostMed_;
    juce::Typeface::Ptr tfJostSemiBold_;
    juce::Typeface::Ptr tfShareTechMono_;
    mutable juce::Image knobBodyCache_;
};