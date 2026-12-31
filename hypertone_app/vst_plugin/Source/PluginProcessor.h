#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include "hypertone_dsp_core.hpp"

class HypertonePluginProcessor : public juce::AudioProcessor {
public:
    HypertonePluginProcessor();
    ~HypertonePluginProcessor() override = default;

    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override {}
    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;
    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return "HYPERTONE Abstraction Pedal"; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 1.5; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;

    juce::AudioProcessorValueTreeState apvts;
    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();

    std::atomic<float> lastStressCutPct{0.0f};

private:
    hypertone::HypertoneStompboxProcessor dsp_;
    bool nestTargetActive_ = false;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(HypertonePluginProcessor)
};
