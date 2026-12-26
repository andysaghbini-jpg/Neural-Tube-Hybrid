#include "PluginEditor.h"
#include <algorithm>
#include <cmath>
#include <random>

#if defined(__APPLE__)
    #include <CoreFoundation/CoreFoundation.h>
#endif

#ifdef HAS_EMBEDDED_ICON
    #include "BinaryData.h"
#endif

namespace {
constexpr float kHeaderH      = 68.0f;
constexpr float kFooterH      = 52.0f;
constexpr float kMainY        = kHeaderH;
constexpr float kMainH        = 780.0f - kHeaderH - kFooterH; // 660 px
constexpr float kSidePadBar   = 48.0f;
constexpr float kSidePadMain  = 60.0f;
constexpr float kRainStepY    = 18.0f; // 13 px mono + 5 px vertical spacing
constexpr int   kRainNumCols  = 26;
constexpr int   kRainLoopRows = 48;    // 48 * 18 = 864 px seamless tile > 660 px viewport
constexpr float kRainStripW   = 20.0f;
constexpr float kBakeScale    = 1.4f;  // 0.70 UI scale * 2x Retina -> exact 1:1 physical pixels
} // namespace

NeuralTubeEditor::VintageCanvas::VintageCanvas(NeuralTubeProcessor& processor, VintageLookAndFeel& laf)
    : processor_(processor), lookAndFeel_(laf)
{
    setOpaque(true);
    setLookAndFeel(&lookAndFeel_);

    constexpr float kStartRad = juce::MathConstants<float>::pi * 1.25f;
    constexpr float kEndRad   = juce::MathConstants<float>::pi * 2.75f;

    auto setupKnob = [this](juce::Slider& s, double defaultVal) {
        s.setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);
        s.setRotaryParameters(kStartRad, kEndRad, true);
        s.setTextBoxStyle(juce::Slider::NoTextBox, false, 0, 0);
        s.setDoubleClickReturnValue(true, defaultVal);
        s.setMouseDragSensitivity(220);
        s.setBufferedToImage(true);
        addAndMakeVisible(s);
    };

    // defaults
    setupKnob(driveSlider_, 0.50);
    setupKnob(mixSlider_,   1.00);

    // Ensure the numeric readout below each dial updates immediately even under Reduce Motion
    driveSlider_.onValueChange = [this]() {
        repaint(static_cast<int>(driveCenter_.x) - 150, static_cast<int>(driveCenter_.y) + 180, 300, 48);
    };
    mixSlider_.onValueChange = [this]() {
        repaint(static_cast<int>(mixCenter_.x) - 150, static_cast<int>(mixCenter_.y) + 180, 300, 48);
    };

    bypassToggle_.getProperties().set("isBypassButton", true);
    cabToggle_.setBufferedToImage(true);
    bypassToggle_.setBufferedToImage(true);
    addAndMakeVisible(cabToggle_);
    addAndMakeVisible(bypassToggle_);

    driveAttach_  = std::make_unique<SliderAttach>(processor_.apvts, "drive",  driveSlider_);
    mixAttach_    = std::make_unique<SliderAttach>(processor_.apvts, "mix",    mixSlider_);
    cabAttach_    = std::make_unique<ButtonAttach>(processor_.apvts, "cab",    cabToggle_);
    bypassAttach_ = std::make_unique<ButtonAttach>(processor_.apvts, "active", bypassToggle_);

    buildPaperTextureTile();
    initRainColumns();
}

NeuralTubeEditor::VintageCanvas::~VintageCanvas() {
    setLookAndFeel(nullptr);
}

void NeuralTubeEditor::VintageCanvas::buildPaperTextureTile() {
    hairlineTile_ = juce::Image(juce::Image::ARGB, 3, 64, true);
    juce::Graphics g(hairlineTile_);
    g.setColour(juce::Colours::black.withAlpha(0.03f));
    g.fillRect(0, 0, 1, 64);
}

void NeuralTubeEditor::VintageCanvas::initRainColumns() {
    static constexpr char kCharset[] = "0123456789ABCDEF=+/-:";
    constexpr int kCharsetLen = static_cast<int>(sizeof(kCharset) - 1);
    constexpr float kOpacityTiers[3] = { 0.28f, 0.38f, 0.50f };

    const float loopHeightPx = static_cast<float>(kRainLoopRows) * kRainStepY;
    const float colSpacing = 1400.0f / static_cast<float>(kRainNumCols);

    const int stripWpx = static_cast<int>(std::lround(kRainStripW * kBakeScale));
    const int stripHpx = static_cast<int>(std::lround(loopHeightPx * kBakeScale));
    const auto rainFont = lookAndFeel_.fontRain();

    std::mt19937 rng(0x52454431);
    std::uniform_int_distribution<int> tierDist(0, 2);
    std::uniform_real_distribution<float> periodDist(38.0f, 80.0f);
    std::uniform_real_distribution<float> phaseDist(0.0f, loopHeightPx);
    std::uniform_int_distribution<int> charDist(0, kCharsetLen - 1);

    rainCols_.clear();
    rainCols_.reserve(kRainNumCols);

    for (int c = 0; c < kRainNumCols; ++c) {
        RainColumn col;
        col.x = (static_cast<float>(c) + 0.5f) * colSpacing;
        col.opacity = kOpacityTiers[tierDist(rng)];
        col.speedPxPerSec = loopHeightPx / periodDist(rng);
        col.phasePx = phaseDist(rng);

        col.glyphs.resize(kRainLoopRows);
        col.stripImage = juce::Image(juce::Image::ARGB, stripWpx, stripHpx, true);
        {
            juce::Graphics sg(col.stripImage);
            sg.addTransform(juce::AffineTransform::scale(kBakeScale));
            sg.setFont(rainFont);
            sg.setColour(VintageLookAndFeel::kRed.withAlpha(col.opacity));

            for (int r = 0; r < kRainLoopRows; ++r) {
                const char ch = kCharset[charDist(rng)];
                col.glyphs[static_cast<std::size_t>(r)] = ch;
                const float y = static_cast<float>(r) * kRainStepY;
                sg.drawText(juce::String::charToString(ch),
                            juce::Rectangle<float>(0.0f, y, kRainStripW, kRainStepY),
                            juce::Justification::centred,
                            false);
            }
        }
        rainCols_.push_back(std::move(col));
    }
}

void NeuralTubeEditor::VintageCanvas::buildStaticOverlay() {
    const int wPx = static_cast<int>(std::lround(1400.0f * kBakeScale));
    const int hPx = static_cast<int>(std::lround(780.0f * kBakeScale));
    staticOverlay_ = juce::Image(juce::Image::ARGB, wPx, hPx, true);

    juce::Graphics g(staticOverlay_);
    g.addTransform(juce::AffineTransform::scale(kBakeScale));

    // Solid paper masks for header and footer so scrolling rain stays strictly inside main band
    g.setColour(VintageLookAndFeel::kPaper);
    g.fillRect(0.0f, 0.0f, 1400.0f, kHeaderH);
    g.fillRect(0.0f, 780.0f - kFooterH, 1400.0f, kFooterH);

    const float fadeBand = kMainH * 0.15f;
    {
        juce::ColourGradient topFade(
            VintageLookAndFeel::kPaper, 0.0f, kMainY,
            VintageLookAndFeel::kPaper.withAlpha(0.0f), 0.0f, kMainY + fadeBand,
            false);
        g.setGradientFill(topFade);
        g.fillRect(0.0f, kMainY, 1400.0f, fadeBand);

        juce::ColourGradient botFade(
            VintageLookAndFeel::kPaper.withAlpha(0.0f), 0.0f, kMainY + kMainH - fadeBand,
            VintageLookAndFeel::kPaper, 0.0f, kMainY + kMainH,
            false);
        g.setGradientFill(botFade);
        g.fillRect(0.0f, kMainY + kMainH - fadeBand, 1400.0f, fadeBand);
    }

    // Radial clear zones over dials & labels
    drawClearZones(g);

    // Vertical hairline paper texture
    if (hairlineTile_.isValid()) {
        g.setTiledImageFill(hairlineTile_, 0, 0, 1.0f);
        g.fillRect(0.0f, 0.0f, 1400.0f, 780.0f);
    }

    drawHeader(g);
    drawFooterStatic(g);
    drawPanelScrews(g);
    lookAndFeel_.drawKnobSilkscreen(g, driveCenter_.x, driveCenter_.y);
    lookAndFeel_.drawKnobSilkscreen(g, mixCenter_.x,   mixCenter_.y);
    drawKnobLabelsStatic(g, driveCenter_, "DRIVE", "TUBE SATURATION");
    drawKnobLabelsStatic(g, mixCenter_,   "MIX",   "DRY / WET BLEND");
    drawScopeStatic(g);
}

void NeuralTubeEditor::VintageCanvas::tickAnimation(double dtSec, bool reducedMotion) {
    if (reducedMotion || dtSec <= 0.0) return;

    const float loopHeightPx = static_cast<float>(kRainLoopRows) * kRainStepY;
    const float dt = static_cast<float>(std::min(dtSec, 0.1));

    for (auto& col : rainCols_) {
        col.phasePx = std::fmod(col.phasePx + col.speedPxPerSec * dt, loopHeightPx);
    }
}

void NeuralTubeEditor::VintageCanvas::updateAudioTelemetry(
    float peak, const std::array<float, 1024>& history, std::size_t writePos) noexcept
{
    displayPeak_ = peak;
    scopeHistory_ = history;
    scopeWritePos_ = writePos;
}

void NeuralTubeEditor::VintageCanvas::drawHeader(juce::Graphics& g) const {
    // 1 px divider below header
    g.setColour(VintageLookAndFeel::kDivider);
    g.fillRect(0.0f, kHeaderH - 1.0f, 1400.0f, 1.0f);

    const auto titleFont = lookAndFeel_.fontTitle();
    const juce::String partA = "NEURALTUBE ";
    const juce::String partB = "HYBRID";

    const float wA = juce::GlyphArrangement::getStringWidth(titleFont, partA);
    const float wB = juce::GlyphArrangement::getStringWidth(titleFont, partB);

    g.setFont(titleFont);
    g.setColour(VintageLookAndFeel::kInk);
    g.drawText(partA, juce::Rectangle<float>(kSidePadBar, 0.0f, wA + 4.0f, kHeaderH),
               juce::Justification::centredLeft, false);

    g.setColour(VintageLookAndFeel::kRed);
    g.drawText(partB, juce::Rectangle<float>(kSidePadBar + wA, 0.0f, wB + 4.0f, kHeaderH),
               juce::Justification::centredLeft, false);

    g.setFont(lookAndFeel_.fontSubtitle());
    g.setColour(VintageLookAndFeel::kSecondaryText);
    g.drawText("NEURAL AMP MODEL",
               juce::Rectangle<float>(kSidePadBar + wA + wB + 22.0f, 1.0f, 260.0f, kHeaderH),
               juce::Justification::centredLeft, false);
}

void NeuralTubeEditor::VintageCanvas::drawFooterStatic(juce::Graphics& g) const {
    const float footerY = 780.0f - kFooterH;

    g.setColour(VintageLookAndFeel::kDivider);
    g.fillRect(0.0f, footerY, 1400.0f, 1.0f);

    const juce::String rightStr = juce::String::fromUTF8(
        "IN \xE2\x86\x92 GRU-16 \xE2\x86\x92 CAB 4\xC3\x97" "12 \xE2\x86\x92 OUT");

    const juce::Rectangle<float> textArea(kSidePadBar, footerY, 1400.0f - kSidePadBar * 2.0f, kFooterH);
    g.setFont(lookAndFeel_.fontFooter());
    g.setColour(VintageLookAndFeel::kSecondaryText);
    g.drawText(rightStr, textArea, juce::Justification::centredRight, false);
}

void NeuralTubeEditor::VintageCanvas::drawFooterDynamic(juce::Graphics& g) const {
    const float footerY = 780.0f - kFooterH;

    const double sr  = processor_.reportedSampleRate.load(std::memory_order_relaxed);
    const int bufSmp = processor_.reportedBlockSize.load(std::memory_order_relaxed);
    const int pdcSmp = processor_.getLatencySamples();

    if (sr != cachedFooterSr_ || bufSmp != cachedFooterBuf_ || pdcSmp != cachedFooterPdc_) {
        cachedFooterSr_  = sr;
        cachedFooterBuf_ = bufSmp;
        cachedFooterPdc_ = pdcSmp;
        cachedFooterLeft_ = "HOST " + juce::String(sr * 0.001, 1) + " kHz  |  BUF "
                          + juce::String(bufSmp) + " smp  |  PDC "
                          + juce::String(pdcSmp) + " smp";
    }

    const juce::Rectangle<float> textArea(kSidePadBar, footerY, 640.0f, kFooterH);
    g.setFont(lookAndFeel_.fontFooter());
    g.setColour(VintageLookAndFeel::kSecondaryText);
    g.drawText(cachedFooterLeft_, textArea, juce::Justification::centredLeft, false);
}

void NeuralTubeEditor::VintageCanvas::drawPanelScrews(juce::Graphics& g) const {
    // four 14 px screws inset 14 px from each corner of the main area
    constexpr float d = 14.0f;
    constexpr float inset = 14.0f + d * 0.5f; // 21 px to screw center
    VintageLookAndFeel::drawScrew(g, inset,          kMainY + inset,          d, -25.0f);
    VintageLookAndFeel::drawScrew(g, 1400.0f - inset, kMainY + inset,          d,  42.0f);
    VintageLookAndFeel::drawScrew(g, inset,          kMainY + kMainH - inset, d,  15.0f);
    VintageLookAndFeel::drawScrew(g, 1400.0f - inset, kMainY + kMainH - inset, d, -70.0f);
}

void NeuralTubeEditor::VintageCanvas::drawDigitalRain(juce::Graphics& g) const {
    g.saveState();
    g.reduceClipRegion(0, static_cast<int>(kMainY), 1400, static_cast<int>(kMainH));
    g.setImageResamplingQuality(juce::Graphics::lowResamplingQuality);

    const float loopHeightPx = static_cast<float>(kRainLoopRows) * kRainStepY;

    for (const auto& col : rainCols_) {
        if (!col.stripImage.isValid()) continue;
        const float dstX = col.x - kRainStripW * 0.5f;

        // Tile two seamless slices of the pre-rendered vertical glyph strip (0 drawText calls!)
        const float y1 = kMainY + col.phasePx;
        if (y1 < kMainY + kMainH) {
            g.drawImage(col.stripImage, juce::Rectangle<float>(dstX, y1, kRainStripW, loopHeightPx));
        }
        const float y2 = y1 - loopHeightPx;
        if (y2 + loopHeightPx > kMainY) {
            g.drawImage(col.stripImage, juce::Rectangle<float>(dstX, y2, kRainStripW, loopHeightPx));
        }
    }

    g.restoreState();
}

void NeuralTubeEditor::VintageCanvas::drawClearZones(juce::Graphics& g) const {
    auto drawDialClear = [&g](juce::Point<float> c) {
        constexpr float rOuter = 174.0f;
        juce::ColourGradient grad(
            VintageLookAndFeel::kPaper, c.x, c.y,
            VintageLookAndFeel::kPaper.withAlpha(0.0f), c.x + rOuter, c.y,
            true);
        grad.addColour(158.0 / 174.0, VintageLookAndFeel::kPaper);
        g.setGradientFill(grad);
        g.fillEllipse(c.x - rOuter, c.y - rOuter, rOuter * 2.0f, rOuter * 2.0f);
    };

    auto drawLabelClear = [&g](juce::Point<float> dialCenter) {
        const float cx = dialCenter.x;
        const float cy = dialCenter.y + 150.0f + 6.0f + 46.0f;
        const float rx = 148.0f;
        const float ry = 68.0f;

        g.saveState();
        g.addTransform(juce::AffineTransform::scale(rx, ry).translated(cx, cy));
        juce::ColourGradient grad(
            VintageLookAndFeel::kPaper, 0.0f, 0.0f,
            VintageLookAndFeel::kPaper.withAlpha(0.0f), 1.0f, 0.0f,
            true);
        grad.addColour(0.70, VintageLookAndFeel::kPaper);
        g.setGradientFill(grad);
        g.fillRect(-1.0f, -1.0f, 2.0f, 2.0f);
        g.restoreState();
    };

    drawDialClear(driveCenter_);
    drawLabelClear(driveCenter_);
    drawDialClear(mixCenter_);
    drawLabelClear(mixCenter_);
}

void NeuralTubeEditor::VintageCanvas::drawKnobLabelsStatic(
    juce::Graphics& g, juce::Point<float> dialCenter,
    const juce::String& title, const juce::String& subLabel) const
{
    const float boxX = dialCenter.x - 150.0f;
    const float dialBottom = dialCenter.y + 150.0f;

    const float titleY = dialBottom + 6.0f;
    g.setFont(lookAndFeel_.fontKnobTitle());
    g.setColour(VintageLookAndFeel::kInk);
    g.drawText(title, juce::Rectangle<float>(boxX, titleY, 300.0f, 26.0f),
               juce::Justification::centred, false);

    const float subY = titleY + 26.0f + 4.0f + 36.0f + 4.0f;
    g.setFont(lookAndFeel_.fontSubLabel());
    g.setColour(VintageLookAndFeel::kSecondaryText);
    g.drawText(subLabel, juce::Rectangle<float>(boxX, subY, 300.0f, 18.0f),
               juce::Justification::centred, false);
}

void NeuralTubeEditor::VintageCanvas::drawKnobValueDynamic(
    juce::Graphics& g, juce::Point<float> dialCenter, float value01) const
{
    const float boxX = dialCenter.x - 150.0f;
    const float valY = dialCenter.y + 150.0f + 6.0f + 26.0f + 4.0f;
    g.setFont(lookAndFeel_.fontKnobValue());
    g.setColour(VintageLookAndFeel::kInk);
    g.drawText(juce::String(value01 * 100.0f, 1) + "%",
               juce::Rectangle<float>(boxX, valY, 300.0f, 36.0f),
               juce::Justification::centred, false);
}

void NeuralTubeEditor::VintageCanvas::drawScopeStatic(juce::Graphics& g) const {
    g.setColour(VintageLookAndFeel::kBezelRing4);
    g.fillRoundedRectangle(scopeRect_.expanded(16.0f), 22.0f);

    g.setColour(VintageLookAndFeel::kBezelRing3);
    g.fillRoundedRectangle(scopeRect_.expanded(15.0f), 21.0f);

    g.setColour(VintageLookAndFeel::kBezelRing2);
    g.fillRoundedRectangle(scopeRect_.expanded(8.0f), 14.0f);

    g.setColour(VintageLookAndFeel::kBezelRing1);
    g.fillRoundedRectangle(scopeRect_.expanded(7.0f), 13.0f);

    g.setColour(VintageLookAndFeel::kInk);
    g.fillRoundedRectangle(scopeRect_, 6.0f);

    constexpr float bezelMid = 8.0f;
    VintageLookAndFeel::drawScrew(g, scopeRect_.getX() - bezelMid,     scopeRect_.getY() - bezelMid,      9.0f,  30.0f);
    VintageLookAndFeel::drawScrew(g, scopeRect_.getRight() + bezelMid, scopeRect_.getY() - bezelMid,      9.0f, -60.0f);
    VintageLookAndFeel::drawScrew(g, scopeRect_.getX() - bezelMid,     scopeRect_.getBottom() + bezelMid, 9.0f,  80.0f);
    VintageLookAndFeel::drawScrew(g, scopeRect_.getRight() + bezelMid, scopeRect_.getBottom() + bezelMid, 9.0f,   5.0f);

    const auto inner = scopeRect_.reduced(22.0f, 18.0f);
    const auto headerRow = juce::Rectangle<float>(inner.getX(), inner.getY(), inner.getWidth(), 20.0f);
    g.setFont(lookAndFeel_.fontScope());
    g.setColour(VintageLookAndFeel::kScopeText);
    g.drawText("OUT SCOPE", headerRow, juce::Justification::centredLeft, false);

    const float plotY = headerRow.getBottom() + 14.0f;
    const juce::Rectangle<float> axisCol(inner.getX(), plotY, 26.0f, 200.0f);
    const juce::Rectangle<float> plotRect(inner.getRight() - 498.0f, plotY, 498.0f, 200.0f);

    g.drawText("+1", juce::Rectangle<float>(axisCol.getX(), plotRect.getY() - 7.0f, 26.0f, 14.0f),
               juce::Justification::centredLeft, false);
    g.drawText("0",  juce::Rectangle<float>(axisCol.getX(), plotRect.getCentreY() - 7.0f, 26.0f, 14.0f),
               juce::Justification::centredLeft, false);
    g.drawText("-1", juce::Rectangle<float>(axisCol.getX(), plotRect.getBottom() - 7.0f, 26.0f, 14.0f),
               juce::Justification::centredLeft, false);

    g.setColour(VintageLookAndFeel::kScopeGrid);
    g.drawHorizontalLine(static_cast<int>(plotRect.getY()),       plotRect.getX(), plotRect.getRight());
    g.drawHorizontalLine(static_cast<int>(plotRect.getCentreY()), plotRect.getX(), plotRect.getRight());
    g.drawHorizontalLine(static_cast<int>(plotRect.getBottom()),  plotRect.getX(), plotRect.getRight());

    for (int v = 1; v <= 5; ++v) {
        const float vx = plotRect.getX() + plotRect.getWidth() * (static_cast<float>(v) / 6.0f);
        g.drawVerticalLine(static_cast<int>(vx), plotRect.getY(), plotRect.getBottom());
    }

    const float bottomY = plotRect.getBottom() + 14.0f;
    const auto bottomRow = juce::Rectangle<float>(inner.getX(), bottomY, inner.getWidth(), 20.0f);
    g.setColour(VintageLookAndFeel::kScopeText);
    g.drawText("PEAK", bottomRow.withWidth(52.0f), juce::Justification::centredLeft, false);

    const juce::Rectangle<float> meterTrack(
        inner.getX() + 58.0f,
        bottomRow.getCentreY() - 4.0f,
        inner.getWidth() - 58.0f - 62.0f,
        8.0f);
    g.setColour(VintageLookAndFeel::kPeakMeterBg);
    g.fillRoundedRectangle(meterTrack, 2.0f);
}

void NeuralTubeEditor::VintageCanvas::drawScopeDynamic(juce::Graphics& g) const {
    const auto inner = scopeRect_.reduced(22.0f, 18.0f);
    const bool hasSignal = displayPeak_ > 1.0e-5f;
    const float db = hasSignal ? (20.0f * std::log10(displayPeak_)) : -96.0f;

    const auto headerRow = juce::Rectangle<float>(inner.getX(), inner.getY(), inner.getWidth(), 20.0f);
    g.setFont(lookAndFeel_.fontScope());
    g.setColour(VintageLookAndFeel::kScopeText);
    const juce::String rightHeader = hasSignal
        ? (juce::String(db, 1) + " dBFS")
        : juce::String::fromUTF8("NO SIGNAL \xC2\xB7 -inf dBFS");
    g.drawText(rightHeader, headerRow, juce::Justification::centredRight, false);

    const float plotY = headerRow.getBottom() + 14.0f;
    const juce::Rectangle<float> plotRect(inner.getRight() - 498.0f, plotY, 498.0f, 200.0f);

    juce::Path trace;
    const float midY = plotRect.getCentreY();

    if (!hasSignal) {
        trace.startNewSubPath(plotRect.getX(), midY);
        trace.lineTo(plotRect.getRight(), midY);
    } else {
        constexpr std::size_t kDrawSamples = 256;
        constexpr std::size_t kHistSize = 1024;
        std::size_t startIdx = (scopeWritePos_ + kHistSize - kDrawSamples) % kHistSize;

        for (std::size_t offset = kDrawSamples; offset < 512; ++offset) {
            const std::size_t idxPrev = (scopeWritePos_ + kHistSize - offset - 1) % kHistSize;
            const std::size_t idxCurr = (scopeWritePos_ + kHistSize - offset) % kHistSize;
            if (scopeHistory_[idxPrev] <= 0.0f && scopeHistory_[idxCurr] > 0.0f) {
                startIdx = idxCurr;
                break;
            }
        }

        const float halfH = plotRect.getHeight() * 0.48f;
        const float xStep = plotRect.getWidth() / static_cast<float>(kDrawSamples - 1);
        for (std::size_t i = 0; i < kDrawSamples; ++i) {
            const float sample = std::clamp(scopeHistory_[(startIdx + i) % kHistSize], -1.0f, 1.0f);
            const float px = plotRect.getX() + static_cast<float>(i) * xStep;
            const float py = midY - sample * halfH;
            if (i == 0) trace.startNewSubPath(px, py);
            else        trace.lineTo(px, py);
        }
    }

    g.saveState();
    g.reduceClipRegion(plotRect.toNearestInt().expanded(0, 4));
    g.setColour(VintageLookAndFeel::kScopeGlow.withAlpha(0.14f));
    g.strokePath(trace, juce::PathStrokeType(7.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    g.setColour(VintageLookAndFeel::kScopeCore.withAlpha(0.85f));
    g.strokePath(trace, juce::PathStrokeType(2.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    g.restoreState();

    const float bottomY = plotRect.getBottom() + 14.0f;
    const auto bottomRow = juce::Rectangle<float>(inner.getX(), bottomY, inner.getWidth(), 20.0f);

    g.setColour(VintageLookAndFeel::kScopeText);
    const juce::String peakStr = hasSignal ? juce::String(db, 1) : "-inf";
    g.drawText(peakStr, bottomRow.withTrimmedLeft(inner.getWidth() - 56.0f),
               juce::Justification::centredRight, false);

    const juce::Rectangle<float> meterTrack(
        inner.getX() + 58.0f,
        bottomRow.getCentreY() - 4.0f,
        inner.getWidth() - 58.0f - 62.0f,
        8.0f);

    const float clampedPeak = std::clamp(displayPeak_, 0.0f, 1.0f);
    if (clampedPeak > 0.002f) {
        g.setColour(VintageLookAndFeel::kScopeCore);
        g.fillRoundedRectangle(meterTrack.withWidth(meterTrack.getWidth() * clampedPeak), 2.0f);
    }
}

void NeuralTubeEditor::VintageCanvas::paint(juce::Graphics& g) {
    g.fillAll(VintageLookAndFeel::kPaper);
    drawDigitalRain(g);

    if (staticOverlay_.isValid()) {
        g.setImageResamplingQuality(juce::Graphics::lowResamplingQuality);
        g.drawImage(staticOverlay_, 0, 0, 1400, 780,
                    0, 0, staticOverlay_.getWidth(), staticOverlay_.getHeight());
    }

    drawFooterDynamic(g);
    drawKnobValueDynamic(g, driveCenter_, static_cast<float>(driveSlider_.getValue()));
    drawKnobValueDynamic(g, mixCenter_,   static_cast<float>(mixSlider_.getValue()));
    drawScopeDynamic(g);
}

void NeuralTubeEditor::VintageCanvas::resized() {
    // header toggles
    constexpr int kToggleH = 44;
    constexpr int kToggleY = (static_cast<int>(kHeaderH) - kToggleH) / 2;
    constexpr int kBypassW = 108;
    constexpr int kCabW    = 128;
    constexpr int kGap     = 12;

    const int bypassX = 1400 - static_cast<int>(kSidePadBar) - kBypassW;
    const int cabX    = bypassX - kGap - kCabW;

    cabToggle_.setBounds(cabX, kToggleY, kCabW, kToggleH);
    bypassToggle_.setBounds(bypassX, kToggleY, kBypassW, kToggleH);

    // main row: drive => 300 px | scope => 590 px | mix => 300 px, side padding => 60 px
    // Vertically centered in main area, y = 68..728, centerY = 398
    // knob column height = 300 + 6 + 26 + 4 + 36 + 4 + 18 = 394 -> dialTop = 398 - 197 = 201
    constexpr int kDialTop = 201;
    driveSlider_.setBounds(static_cast<int>(kSidePadMain), kDialTop, 300, 300);
    mixSlider_.setBounds(1400 - static_cast<int>(kSidePadMain) - 300, kDialTop, 300, 300);

    driveCenter_ = { static_cast<float>(driveSlider_.getBounds().getCentreX()),
                     static_cast<float>(driveSlider_.getBounds().getCentreY()) };
    mixCenter_   = { static_cast<float>(mixSlider_.getBounds().getCentreX()),
                     static_cast<float>(mixSlider_.getBounds().getCentreY()) };

    // scope centered independently in main area width 590, height 304
    scopeRect_ = juce::Rectangle<float>((1400.0f - 590.0f) * 0.5f,
                                        kMainY + (kMainH - 304.0f) * 0.5f,
                                        590.0f,
                                        304.0f);

    if (!staticOverlay_.isValid()) {
        buildStaticOverlay();
    }
}

// Fixed 980 x 546 window hosting scaled VintageCanvas
NeuralTubeEditor::NeuralTubeEditor(NeuralTubeProcessor& p)
    : AudioProcessorEditor(&p), processor_(p), canvas_(p, lookAndFeel_)
{
    reducedMotion_ = isReducedMotionEnabled();
    lastTickTimeSec_ = juce::Time::getMillisecondCounterHiRes() * 0.001;

    addAndMakeVisible(canvas_);
    canvas_.setBounds(0, 0, kDesignWidth, kDesignHeight);
    canvas_.setTransform(juce::AffineTransform::scale(kUiScale));

    setOpaque(true);
    setResizable(false, false);
    setSize(static_cast<int>(std::lround(kDesignWidth * kUiScale)),
            static_cast<int>(std::lround(kDesignHeight * kUiScale))); // 980 x 546
    drainAudioTelemetry(0.0);
    canvas_.updateAudioTelemetry(displayPeak_, scopeHistory_, scopeWritePos_);
    startTimerHz(30);
}

NeuralTubeEditor::~NeuralTubeEditor() {
    stopTimer();
}

void NeuralTubeEditor::resized() {
    canvas_.setBounds(0, 0, kDesignWidth, kDesignHeight);
}

void NeuralTubeEditor::parentHierarchyChanged() {
#if defined(__linux__) && defined(HAS_EMBEDDED_ICON)
    if (processor_.wrapperType == juce::AudioProcessor::wrapperType_Standalone) {
        if (auto* win = findParentComponentOfClass<juce::DocumentWindow>()) {
            auto icon = juce::ImageCache::getFromMemory(
                BinaryData::app_icon_128_png, BinaryData::app_icon_128_pngSize);
            if (icon.isValid()) {
                win->setIcon(icon);
            }
        }
    }
#endif
}

bool NeuralTubeEditor::isReducedMotionEnabled() noexcept {
#if defined(__APPLE__)
    Boolean keyExists = false;
    const Boolean reduce = CFPreferencesGetAppBooleanValue(
        CFSTR("reduceMotion"), CFSTR("com.apple.universalaccess"), &keyExists);
    return keyExists && reduce;
#else
    return false;
#endif
}

void NeuralTubeEditor::drainAudioTelemetry(double dtSec) noexcept {
    // Always drain SPSC queues so audio telemetry never goes stale
    const float decay = (dtSec > 0.0) ? std::exp(-static_cast<float>(dtSec) / 0.14f) : 1.0f;
    float peak = 0.0f;
    bool gotPeak = false;
    while (processor_.outputMeterQueue.tryPop(peak)) {
        displayPeak_ = std::max(displayPeak_ * decay, peak);
        gotPeak = true;
    }
    if (!gotPeak) {
        displayPeak_ *= decay;
        if (displayPeak_ < 1.0e-6f) displayPeak_ = 0.0f;
    }

    std::array<float, 512> chunk{};
    while (true) {
        const std::size_t n = processor_.scopeQueue.popBlock(chunk.data(), chunk.size());
        if (n == 0) break;
        for (std::size_t i = 0; i < n; ++i) {
            scopeHistory_[scopeWritePos_] = chunk[i];
            scopeWritePos_ = (scopeWritePos_ + 1) % kScopeHistorySize;
        }
    }
}

void NeuralTubeEditor::timerCallback() {
    const double nowSec = juce::Time::getMillisecondCounterHiRes() * 0.001;
    const double dtSec = std::clamp(nowSec - lastTickTimeSec_, 0.0, 0.25);
    lastTickTimeSec_ = nowSec;

    drainAudioTelemetry(dtSec);

    // Do zero GPU/CoreGraphics repainting when the plugin editor window is hidden
    if (!isShowing()) return;

    canvas_.tickAnimation(dtSec, reducedMotion_);
    canvas_.updateAudioTelemetry(displayPeak_, scopeHistory_, scopeWritePos_);

    if (reducedMotion_) {
        // When rain is static, only repaint the scope region (knobs repaint themselves on drag)
        canvas_.repaint(canvas_.getScopeRepaintBounds());
    } else {
        canvas_.repaint();
    }
}