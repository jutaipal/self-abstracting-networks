#include "hypertone_dsp_core.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>

static void write_wav16(const std::string& path, const hypertone::StereoBuffer& buf) {
    std::ofstream f(path, std::ios::binary);
    const uint32_t n_frames = static_cast<uint32_t>(buf.L.size());
    const uint32_t data_bytes = n_frames * 4;
    const uint32_t chunk_size = 36 + data_bytes;
    auto u16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
    auto u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    f.write("RIFF", 4); u32(chunk_size); f.write("WAVE", 4);
    f.write("fmt ", 4); u32(16); u16(1); u16(2);
    u32(static_cast<uint32_t>(buf.sample_rate));
    u32(static_cast<uint32_t>(buf.sample_rate * 4));
    u16(4); u16(16);
    f.write("data", 4); u32(data_bytes);
    for (uint32_t i = 0; i < n_frames; ++i) {
        int16_t sL = static_cast<int16_t>(hypertone::clampd(buf.L[i], -1.0, 1.0) * 32767.0);
        int16_t sR = static_cast<int16_t>(hypertone::clampd(buf.R[i], -1.0, 1.0) * 32767.0);
        f.write(reinterpret_cast<const char*>(&sL), 2);
        f.write(reinterpret_cast<const char*>(&sR), 2);
    }
}

int main() {
    using namespace hypertone;

    // 1. Verify Sigma^-1 projection cuts stress at RELAX=0 and preserves identity at RELAX=1
    SigmaInvProjector4D proj;
    const std::array<double, 4> u_ext{0.98, 0.96, 0.92, 0.95};
    const auto r_lock = proj.project(u_ext, 0.0);
    const auto r_raw = proj.project(u_ext, 1.0);
    assert(r_lock.stress_eff < r_raw.stress_eff);
    assert(r_lock.stress_cut_pct > 25.0);
    for (int i = 0; i < 4; ++i) assert(std::abs(r_raw.u_eff[i] - u_ext[i]) < 1e-9);

    // 2. Render a 4-bar stereo lounge phrase in pure C++17 and benchmark real-time speedup!
    constexpr int SR = 44100;
    const double bpm = 112.0;
    const double beat_s = 60.0 / bpm;
    const double bar_s = 4.0 * beat_s;
    const auto t0 = std::chrono::steady_clock::now();
    StereoBuffer buf(SR, static_cast<int>(std::llround((4.0 * bar_s + 0.4) * SR)));

    const int chords[4][4] = {{50, 57, 60, 64}, {55, 58, 62, 65}, {53, 57, 60, 64}, {52, 57, 61, 64}};
    const int bass[4] = {38, 43, 41, 45};
    const int lead[8] = {69, 72, 74, 72, 69, 67, 65, 69};

    for (int b = 0; b < 4; ++b) {
        const double tb = b * bar_s;
        for (int c = 0; c < 4; ++c)
            buf.add_mono(synth_rhodes(chords[b][c], bar_s * 0.92, 0.45, SR), tb + c * 0.015, -0.3 + 0.2 * c, 1.0);
        for (int bt = 0; bt < 4; ++bt)
            buf.add_mono(synth_upright_bass(bass[b] + (bt == 2 ? 7 : 0), beat_s * 0.9, 0.85, SR), tb + bt * beat_s, -0.05, 1.0);
        buf.add_mono(synth_guitar(lead[(b * 2) % 8], beat_s * 1.4, 0.78, false, SR), tb + 0.5 * beat_s, -0.22, 1.0);
        buf.add_mono(synth_guitar(lead[(b * 2 + 1) % 8] + 5, beat_s * 1.1, 0.72, true, SR), tb + 2.5 * beat_s, 0.28, 1.0);
    }
    buf.apply_hall_reverb_and_master(0.22);

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double audio_s = static_cast<double>(buf.L.size()) / SR;

    double rms = 0.0;
    for (size_t i = 0; i < buf.L.size(); ++i) {
        assert(std::isfinite(buf.L[i]) && std::isfinite(buf.R[i]));
        rms += 0.5 * (buf.L[i] * buf.L[i] + buf.R[i] * buf.R[i]);
    }
    rms = std::sqrt(rms / buf.L.size());
    assert(rms > 0.05 && rms < 0.6);

    write_wav16("/tmp/hypertone_cpp_core_test.wav", buf);
    std::cout << "HYPERTONE C++17 CORE OK | stress cut=" << r_lock.stress_cut_pct
              << "% | rendered " << audio_s << "s stereo in " << ms << " ms ("
              << (audio_s * 1000.0 / std::max(ms, 0.1)) << "x RT) | RMS=" << rms << "\n";
    return 0;
}
