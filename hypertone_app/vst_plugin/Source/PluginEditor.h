#pragma once

#include "PluginProcessor.h"

class HypertonePluginEditor : public juce::AudioProcessorEditor, private juce::Timer {
public:
    explicit HypertonePluginEditor(HypertonePluginProcessor&);
    ~HypertonePluginEditor() override = default;

    void paint(juce::Graphics&) override;
    void resized() override;

private:
    void timerCallback() override;
    HypertonePluginProcessor& proc_;

    juce::Slider sHit_, sEdgy_, sLive_, sNest_, sRelax_, sMix_, sPlatter_, sXfader_;
    juce::ToggleButton bScratch_{"SCRATCH"}, bCut_{"CUT"}, bCrackle_{"VINYL"}, bNestKeys_{"NEST KEYS"};
    juce::Label stressLbl_;

    using SA = juce::AudioProcessorValueTreeState::SliderAttachment;
    using BA = juce::AudioProcessorValueTreeState::ButtonAttachment;
    std::unique_ptr<SA> aHit_, aEdgy_, aLive_, aNest_, aRelax_, aMix_, aPlatter_, aXfader_;
    std::unique_ptr<BA> aScratch_, aCut_, aCrackle_, aNestKeys_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(HypertonePluginEditor)
};
