#include "PluginProcessor.h"
#include "PluginEditor.h"

HypertonePluginProcessor::HypertonePluginProcessor()
    : AudioProcessor(BusesProperties()
                         .withInput("Input", juce::AudioChannelSet::stereo(), true)
                         .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      apvts(*this, nullptr, "HYPERTONE_STATE", createParameterLayout()) {}

juce::AudioProcessorValueTreeState::ParameterLayout HypertonePluginProcessor::createParameterLayout() {
    std::vector<std::unique_ptr<juce::RangedAudioParameter>> p;
    p.push_back(std::make_unique<juce::AudioParameterFloat>("hit", "Hit", 0.0f, 1.0f, 0.65f));
    p.push_back(std::make_unique<juce::AudioParameterFloat>("edgy", "Edgy / Vision", 0.0f, 1.0f, 0.55f));
    p.push_back(std::make_unique<juce::AudioParameterFloat>("live", "LIVE! 88deg", 0.0f, 1.0f, 0.62f));
    p.push_back(std::make_unique<juce::AudioParameterFloat>("nest", "A > B Nest", 0.0f, 1.0f, 0.50f));
    p.push_back(std::make_unique<juce::AudioParameterFloat>("relax", "Sigma-1 Relax", 0.0f, 1.0f, 0.18f));
    p.push_back(std::make_unique<juce::AudioParameterFloat>("dry_wet", "Pedal Mix", 0.0f, 1.0f, 0.85f));
    // MC Red Plenty Turntable & Battle-Mixer parameters
    p.push_back(std::make_unique<juce::AudioParameterBool>("scratch_on", "Scratch Active", false));
    p.push_back(std::make_unique<juce::AudioParameterFloat>("platter_vel", "Platter Velocity", -3.5f, 3.5f, 1.0f));
    p.push_back(std::make_unique<juce::AudioParameterFloat>("xfader", "DJ Crossfader A/B", 0.0f, 1.0f, 0.75f));
    p.push_back(std::make_unique<juce::AudioParameterBool>("xfader_cut", "Transform Cut", false));
    p.push_back(std::make_unique<juce::AudioParameterChoice>("juggle_div", "Beat Juggle", juce::StringArray{"OFF", "1/4", "1/8"}, 0));
    p.push_back(std::make_unique<juce::AudioParameterBool>("vinyl_crackle", "Vinyl Crackle", false));
    p.push_back(std::make_unique<juce::AudioParameterBool>("nest_keys", "Keys Inject Nest B", false));
    return {p.begin(), p.end()};
}

void HypertonePluginProcessor::prepareToPlay(double sampleRate, int) {
    dsp_.prepare(sampleRate);
}

bool HypertonePluginProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const {
    return layouts.getMainOutputChannelSet() == juce::AudioChannelSet::stereo();
}

void HypertonePluginProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midiMessages) {
    juce::ScopedNoDenormals noDenormals;
    if (buffer.getNumChannels() < 2) return;

    nestTargetActive_ = (*apvts.getRawParameterValue("nest_keys") > 0.5f);
    for (const auto metadata : midiMessages) {
        const auto msg = metadata.getMessage();
        if (msg.isNoteOn()) {
            dsp_.noteOn(msg.getNoteNumber(), msg.getFloatVelocity(), nestTargetActive_);
        } else if (msg.isNoteOff()) {
            dsp_.noteOff(msg.getNoteNumber());
        } else if (msg.isController()) {
            const int cc = msg.getControllerNumber();
            const float val = msg.getControllerValue() / 127.0f;
            if (cc == 1) { if (auto* rp = apvts.getParameter("edgy")) rp->setValueNotifyingHost(val); }
            else if (cc == 2 || cc == 11) { if (auto* rp = apvts.getParameter("nest")) rp->setValueNotifyingHost(val); }
            else if (cc == 74) { if (auto* rp = apvts.getParameter("hit")) rp->setValueNotifyingHost(val); }
            else if (cc == 8 || cc == 9) { if (auto* rp = apvts.getParameter("xfader")) rp->setValueNotifyingHost(val); }
            else if (cc == 16) {
                // DJ Jog Wheel relative/absolute scratch velocity
                if (auto* rp = apvts.getParameter("platter_vel")) rp->setValueNotifyingHost(val);
            }
        }
    }

    hypertone::StompboxParams p;
    p.hit = *apvts.getRawParameterValue("hit");
    p.edgy = *apvts.getRawParameterValue("edgy");
    p.live = *apvts.getRawParameterValue("live");
    p.nest = *apvts.getRawParameterValue("nest");
    p.relax = *apvts.getRawParameterValue("relax");
    p.dry_wet = *apvts.getRawParameterValue("dry_wet");
    p.scratch_active = (*apvts.getRawParameterValue("scratch_on") > 0.5f);
    p.platter_vel = *apvts.getRawParameterValue("platter_vel");
    p.xfader = *apvts.getRawParameterValue("xfader");
    p.xfader_cut = (*apvts.getRawParameterValue("xfader_cut") > 0.5f);
    const int jidx = static_cast<int>(*apvts.getRawParameterValue("juggle_div"));
    p.juggle_div = (jidx == 1) ? 4 : ((jidx == 2) ? 8 : 0);
    p.vinyl_crackle = (*apvts.getRawParameterValue("vinyl_crackle") > 0.5f);
    if (auto* ph = getPlayHead()) {
        if (auto pos = ph->getPosition(); pos.hasValue() && pos->getBpm().hasValue())
            p.bpm = *pos->getBpm();
    }

    const auto proj = dsp_.processBlock(buffer.getWritePointer(0), buffer.getWritePointer(1), buffer.getNumSamples(), p);
    lastStressCutPct.store(static_cast<float>(proj.stress_cut_pct), std::memory_order_relaxed);
}

juce::AudioProcessorEditor* HypertonePluginProcessor::createEditor() {
    return new HypertonePluginEditor(*this);
}

void HypertonePluginProcessor::getStateInformation(juce::MemoryBlock& destData) {
    if (auto xml = apvts.copyState().createXml()) copyXmlToBinary(*xml, destData);
}

void HypertonePluginProcessor::setStateInformation(const void* data, int sizeInBytes) {
    if (auto xml = getXmlFromBinary(data, sizeInBytes))
        if (xml->hasTagName(apvts.state.getType())) apvts.replaceState(juce::ValueTree::fromXml(*xml));
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new HypertonePluginProcessor(); }
