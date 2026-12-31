#include "PluginEditor.h"

static void cfgFader(juce::Slider& s, const juce::String& suffix = {}) {
    s.setSliderStyle(juce::Slider::LinearVertical);
    s.setTextBoxStyle(juce::Slider::TextBoxBelow, false, 58, 18);
    if (suffix.isNotEmpty()) s.setTextValueSuffix(suffix);
}

HypertonePluginEditor::HypertonePluginEditor(HypertonePluginProcessor& p)
    : AudioProcessorEditor(&p), proc_(p) {
    setSize(680, 340);
    for (auto* s : {&sHit_, &sEdgy_, &sLive_, &sNest_, &sRelax_, &sMix_, &sPlatter_}) {
        cfgFader(*s);
        addAndMakeVisible(*s);
    }
    sXfader_.setSliderStyle(juce::Slider::LinearHorizontal);
    sXfader_.setTextBoxStyle(juce::Slider::TextBoxRight, false, 52, 18);
    addAndMakeVisible(sXfader_);
    for (auto* b : {&bScratch_, &bCut_, &bCrackle_, &bNestKeys_}) addAndMakeVisible(*b);

    stressLbl_.setJustificationType(juce::Justification::centredRight);
    stressLbl_.setColour(juce::Label::textColourId, juce::Colour(0xffe0be78));
    addAndMakeVisible(stressLbl_);

    auto& v = proc_.apvts;
    aHit_     = std::make_unique<SA>(v, "hit", sHit_);
    aEdgy_    = std::make_unique<SA>(v, "edgy", sEdgy_);
    aLive_    = std::make_unique<SA>(v, "live", sLive_);
    aNest_    = std::make_unique<SA>(v, "nest", sNest_);
    aRelax_   = std::make_unique<SA>(v, "relax", sRelax_);
    aMix_     = std::make_unique<SA>(v, "dry_wet", sMix_);
    aPlatter_ = std::make_unique<SA>(v, "platter_vel", sPlatter_);
    aXfader_  = std::make_unique<SA>(v, "xfader", sXfader_);

    aScratch_  = std::make_unique<BA>(v, "scratch_on", bScratch_);
    aCut_      = std::make_unique<BA>(v, "xfader_cut", bCut_);
    aCrackle_  = std::make_unique<BA>(v, "vinyl_crackle", bCrackle_);
    aNestKeys_ = std::make_unique<BA>(v, "nest_keys", bNestKeys_);
    startTimerHz(15);
}

void HypertonePluginEditor::timerCallback() {
    stressLbl_.setText(
        "Sigma^-1 Stress Cut: " + juce::String(proc_.lastStressCutPct.load(), 1) + "%",
        juce::dontSendNotification
    );
}

void HypertonePluginEditor::paint(juce::Graphics& g) {
    g.fillAll(juce::Colour(0xff181c16));
    g.setColour(juce::Colour(0xffc9a85d));
    g.drawRect(getLocalBounds().reduced(6), 2);
    g.setFont(juce::FontOptions(17.0f, juce::Font::bold));
    g.drawText("HYPERTONE ABSTRACTION PEDAL & MC RED PLENTY DECK (VST3/AU)", 16, 12, 480, 24, juce::Justification::left);
    g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
    g.setColour(juce::Colour(0xffd6d0be));
    const char* lbls[] = {"HIT", "EDGY/VIS", "LIVE!", "A>B NEST", "RELAX", "MIX", "PLATTER"};
    for (int i = 0; i < 7; ++i) g.drawText(lbls[i], 14 + i * 94, 52, 86, 16, juce::Justification::centred);
    g.drawText("MC RED PLENTY CROSSFADER (A HOST <-> B SCRATCH)", 16, 224, 340, 16, juce::Justification::left);
}

void HypertonePluginEditor::resized() {
    juce::Slider* knobs[] = {&sHit_, &sEdgy_, &sLive_, &sNest_, &sRelax_, &sMix_, &sPlatter_};
    for (int i = 0; i < 7; ++i) knobs[i]->setBounds(14 + i * 94, 72, 86, 110);
    stressLbl_.setBounds(470, 12, 194, 24);
    sXfader_.setBounds(16, 244, 420, 34);
    bScratch_.setBounds(452, 232, 102, 26);
    bCut_.setBounds(560, 232, 102, 26);
    bCrackle_.setBounds(452, 268, 102, 26);
    bNestKeys_.setBounds(560, 268, 102, 26);
}
