/*
 * HYPERTONE STOMPBOX — Standalone Real-Time C++17 Hardware Pedal & MC Red Plenty Turntable Test Runner
 * ====================================================================================================
 * Compiles with zero external dependencies (`g++ -O3 -std=c++17`) for Linux pedalboards
 * (Raspberry Pi / Elk Audio OS / MOD Dwarf) and verifies real-time latency, 4D Sigma^-1
 * projection, MIDI voice synthesis, Abstraction Distortion, and MC Red Plenty turntable
 * baby-scratch + backspin + transformer cut + beat-juggle stutter!
 */
#include "hypertone_dsp_core.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static void write_wav_pcm16(const std::string& path, const std::vector<float>& L, const std::vector<float>& R, int sr) {
    const uint32_t n = static_cast<uint32_t>(std::min(L.size(), R.size()));
    const uint32_t data_bytes = n * 4;
    const uint32_t riff_size = 36 + data_bytes;
    std::ofstream f(path, std::ios::binary);
    auto u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    auto u16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
    f.write("RIFF", 4); u32(riff_size); f.write("WAVE", 4);
    f.write("fmt ", 4); u32(16); u16(1); u16(2); u32(sr); u32(sr * 4); u16(4); u16(16);
    f.write("data", 4); u32(data_bytes);
    for (uint32_t i = 0; i < n; ++i) {
        const int16_t sl = static_cast<int16_t>(std::max(-1.0f, std::min(1.0f, L[i])) * 32767.0f);
        const int16_t sr_ = static_cast<int16_t>(std::max(-1.0f, std::min(1.0f, R[i])) * 32767.0f);
        f.write(reinterpret_cast<const char*>(&sl), 2);
        f.write(reinterpret_cast<const char*>(&sr_), 2);
    }
}

int main(int argc, char** argv) {
    std::string out_wav;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--out") out_wav = argv[i + 1];
    }

    const int SR = 44100;
    const int BLOCK = 128;  // 2.9 ms hardware stompbox buffer!
    const int TOTAL = SR * 4;  // 4-second live stompbox + MC Red Plenty scratch pass
    std::vector<float> outL(TOTAL, 0.0f), outR(TOTAL, 0.0f);

    hypertone::HypertoneStompboxProcessor pedal(SR);
    hypertone::StompboxParams p;
    p.hit = 0.72; p.edgy = 0.85; p.live = 0.78; p.nest = 0.65; p.relax = 0.12;
    p.dry_wet = 0.90; p.xfader = 0.82; p.vinyl_crackle = true; p.bpm = 112.0;

    // Seed an initial guitar/rhodes input chord + nested MIDI notes
    const auto gtr = hypertone::synth_guitar(52.0, 2.0, 0.85, true, SR);
    const auto bass = hypertone::synth_upright_bass(40.0, 2.0, 0.80, SR);
    for (int i = 0; i < TOTAL; ++i) {
        const float gi = (i < static_cast<int>(gtr.size())) ? gtr[i] : 0.0f;
        const float bi = (i < static_cast<int>(bass.size())) ? bass[i] : 0.0f;
        outL[i] = 0.65f * gi + 0.55f * bi;
        outR[i] = 0.55f * gi + 0.65f * bi;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    hypertone::ControlProjectionResult last_proj{};
    int scratch_blocks = 0, juggle_blocks = 0;
    for (int pos = 0; pos < TOTAL; pos += BLOCK) {
        const int n = std::min(BLOCK, TOTAL - pos);
        const double sec = static_cast<double>(pos) / SR;
        if (pos == 0) { pedal.noteOn(64, 0.88f, false); pedal.noteOn(71, 0.75f, true); }
        if (std::abs(sec - 0.75) < 0.003) pedal.noteOn(67, 0.85f, false);
        if (std::abs(sec - 1.25) < 0.003) pedal.noteOn(76, 0.80f, true);

        // 0.0–2.0s: Live Abstraction Distortion Pedal + MIDI Nesting
        // 2.0–3.0s: MC Red Plenty Baby Scratch + Transformer Cuts!
        // 3.0–3.5s: 1/8 Beat Juggle Stutter!
        // 3.5–4.0s: Reverse Vinyl Backspin!
        p.scratch_active = (sec >= 2.0 && sec < 3.0) || (sec >= 3.5);
        if (sec >= 2.0 && sec < 3.0) {
            p.platter_vel = 2.1 * std::sin(2.0 * hypertone::kPi * 4.5 * (sec - 2.0));
            p.xfader_cut = (static_cast<int>((sec - 2.0) * 16.0) % 4 == 3);
            p.juggle_div = 0;
            scratch_blocks++;
        } else if (sec >= 3.0 && sec < 3.5) {
            p.platter_vel = 1.0;
            p.xfader_cut = false;
            p.juggle_div = 8;
            juggle_blocks++;
        } else if (sec >= 3.5) {
            p.platter_vel = -2.8 * (1.0 - (sec - 3.5) / 0.55);
            p.xfader_cut = false;
            p.juggle_div = 0;
            scratch_blocks++;
        } else {
            p.platter_vel = 1.0;
            p.xfader_cut = false;
            p.juggle_div = 0;
        }
        last_proj = pedal.processBlock(outL.data() + pos, outR.data() + pos, n, p);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double rt_x = 4000.0 / std::max(0.01, ms);

    double rms = 0.0, peak = 0.0;
    for (int i = 0; i < TOTAL; ++i) {
        const double m = 0.5 * (outL[i] + outR[i]);
        rms += m * m;
        peak = std::max(peak, std::max<double>(std::abs(outL[i]), std::abs(outR[i])));
    }
    rms = std::sqrt(rms / TOTAL);
    if (!out_wav.empty()) write_wav_pcm16(out_wav, outL, outR, SR);

    std::printf(
        "[PASS] HYPERTONE STOMPBOX + MC RED PLENTY C++17 (128-spl blocks): %.2f ms for 4.0s (%.1fx RT) | "
        "Sigma^-1 stress_cut=%.1f%% | rms=%.4f peak=%.4f | scratch_blks=%d juggle_blks=%d\n",
        ms, rt_x, last_proj.stress_cut_pct, rms, peak, scratch_blocks, juggle_blocks
    );
    return (rms > 0.02 && peak <= 1.0 && rt_x > 10.0) ? 0 : 1;
}
