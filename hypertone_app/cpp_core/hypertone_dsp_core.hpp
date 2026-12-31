#pragma once
/*
 * HYPERTONE C++17 Portable Real-Time DSP & Manifold Core (`hypertone_dsp_core.hpp`)
 * =================================================================================
 * Zero external dependencies (pure C++17 stdlib). Designed to drop directly into a
 * JUCE AudioProcessor (macOS AU/VST3, Windows VST3, iOS AUv3, Android Oboe) while
 * sharing the exact same mathematical equations as `san.visionary.SigmaInvControlProjector`
 * and `HYPERTONE STUDIO`:
 *   1. Exact 4D Riemannian Sigma^-1 Orthogonal Control Projection + `RELAX` dial
 *   2. Real-time Velvet Rhodes EP, Hollowbody/Tube Guitar, Smoky Brass & Upright Bass
 *   3. Prime-tap Stereo Hall Reverb + transparent soft-clip mastering limiter
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace hypertone {

constexpr double kPi = 3.14159265358979323846;

inline double clampd(double v, double lo, double hi) {
    return std::max(lo, std::min(hi, v));
}

inline double midi_to_hz(double midi) {
    return 440.0 * std::pow(2.0, (midi - 69.0) / 12.0);
}

struct ControlProjectionResult {
    std::array<double, 4> u_eff{};
    double stress_raw = 0.0;
    double stress_eff = 0.0;
    double stress_cut_pct = 0.0;
};

class SigmaInvProjector4D {
public:
    std::array<double, 4> center{0.35, 0.55, 0.55, 0.50};
    std::array<double, 4> lo{0.02, 0.05, 0.05, 0.05};
    std::array<double, 4> hi{0.98, 0.98, 0.96, 0.96};
    double radius_cap = 2.1;

    // Default calibrated Gram G and whitening P_orth (overwritable from `hypertone_bundle.json`)
    std::array<std::array<double, 4>, 4> G{{
        {{1.40, 0.55, 0.05, 0.20}},
        {{0.55, 1.35, 0.12, 0.35}},
        {{0.05, 0.12, 1.10, 0.10}},
        {{0.20, 0.35, 0.10, 1.25}},
    }};
    std::array<std::array<double, 4>, 4> P_orth{{
        {{0.94, -0.22, -0.02, -0.08}},
        {{-0.22, 0.95, -0.05, -0.14}},
        {{-0.02, -0.05, 1.04, -0.04}},
        {{-0.08, -0.14, -0.04, 0.98}},
    }};

    double quad(const std::array<double, 4>& v) const {
        double s = 0.0;
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                s += v[i] * G[i][j] * v[j];
        return std::max(0.0, s);
    }

    ControlProjectionResult project(const std::array<double, 4>& u_raw, double relax) const {
        std::array<double, 4> du{};
        for (int i = 0; i < 4; ++i) du[i] = u_raw[i] - center[i];
        const double s_raw = quad(du);

        std::array<double, 4> du_orth{};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                du_orth[i] += P_orth[i][j] * du[j];

        const double s_orth = quad(du_orth);
        const double cap2 = radius_cap * radius_cap;
        if (s_orth > cap2 && s_orth > 1e-12) {
            const double sc = std::sqrt(cap2 / s_orth);
            for (int i = 0; i < 4; ++i) du_orth[i] *= sc;
        }

        const double rlx = clampd(relax, 0.0, 1.0);
        ControlProjectionResult out;
        std::array<double, 4> du_eff{};
        for (int i = 0; i < 4; ++i) {
            const double u_lock = clampd(center[i] + du_orth[i], lo[i], hi[i]);
            out.u_eff[i] = (1.0 - rlx) * u_lock + rlx * u_raw[i];
            du_eff[i] = out.u_eff[i] - center[i];
        }
        out.stress_raw = s_raw;
        out.stress_eff = quad(du_eff);
        out.stress_cut_pct = (s_raw > 1e-9) ? 100.0 * std::max(0.0, 1.0 - out.stress_eff / s_raw) : 0.0;
        return out;
    }
};

class StereoBuffer {
public:
    int sample_rate;
    std::vector<float> L, R;

    StereoBuffer(int sr, int n_samples) : sample_rate(sr), L(n_samples, 0.0f), R(n_samples, 0.0f) {}

    void add_mono(const std::vector<float>& sig, double start_s, double pan, double gain) {
        const int i0 = std::max(0, static_cast<int>(std::llround(start_s * sample_rate)));
        const int n = std::min(static_cast<int>(sig.size()), static_cast<int>(L.size()) - i0);
        if (n <= 0) return;
        const double ang = (clampd(pan, -1.0, 1.0) + 1.0) * 0.25 * kPi;
        const float gL = static_cast<float>(gain * std::cos(ang));
        const float gR = static_cast<float>(gain * std::sin(ang));
        for (int i = 0; i < n; ++i) {
            L[i0 + i] += sig[i] * gL;
            R[i0 + i] += sig[i] * gR;
        }
    }

    void apply_hall_reverb_and_master(double wet = 0.22) {
        const int N = static_cast<int>(L.size());
        std::vector<float> rL(N, 0.0f), rR(N, 0.0f);
        const std::array<std::pair<double, float>, 6> tapsL{{
            {0.029, 0.36f}, {0.047, 0.27f}, {0.073, 0.20f}, {0.113, 0.14f}, {0.167, 0.09f}, {0.233, 0.06f}
        }};
        const std::array<std::pair<double, float>, 6> tapsR{{
            {0.031, 0.36f}, {0.053, 0.27f}, {0.079, 0.20f}, {0.121, 0.14f}, {0.179, 0.09f}, {0.251, 0.06f}
        }};
        for (auto [ds, g] : tapsL) {
            const int d = static_cast<int>(ds * sample_rate);
            for (int i = d; i < N; ++i) rL[i] += g * (0.72f * L[i - d] + 0.28f * R[i - d]);
        }
        for (auto [ds, g] : tapsR) {
            const int d = static_cast<int>(ds * sample_rate);
            for (int i = d; i < N; ++i) rR[i] += g * (0.72f * R[i - d] + 0.28f * L[i - d]);
        }
        float peak = 1e-6f;
        for (int i = 0; i < N; ++i) {
            L[i] = std::tanh((L[i] + static_cast<float>(wet) * rL[i]) * 1.15f);
            R[i] = std::tanh((R[i] + static_cast<float>(wet) * rR[i]) * 1.15f);
            peak = std::max(peak, std::max(std::abs(L[i]), std::abs(R[i])));
        }
        if (peak > 0.89f) {
            const float sc = 0.89f / peak;
            for (int i = 0; i < N; ++i) { L[i] *= sc; R[i] *= sc; }
        }
    }
};

inline std::vector<float> synth_rhodes(double midi, double dur_s, double vel, int sr) {
    const int n = std::max(256, static_cast<int>(std::llround((dur_s + 0.35) * sr)));
    std::vector<float> out(n, 0.0f);
    const double f0 = midi_to_hz(midi);
    for (int i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / sr;
        const double trem = 1.0 + 0.07 * std::sin(2.0 * kPi * 4.2 * t);
        const double atk = std::min(1.0, t / 0.006);
        const double s =
            0.74 * std::sin(2.0 * kPi * f0 * t) * std::exp(-t * 1.9) +
            0.24 * std::sin(4.0 * kPi * f0 * t) * std::exp(-t * 4.4) +
            0.11 * std::sin(8.0 * kPi * f0 * t) * std::exp(-t * 14.0);
        out[i] = static_cast<float>(0.34 * vel * s * trem * atk);
    }
    return out;
}

inline std::vector<float> synth_guitar(double midi, double dur_s, double vel, bool overdrive, int sr) {
    const int n = std::max(256, static_cast<int>(std::llround((dur_s + 0.25) * sr)));
    std::vector<float> out(n, 0.0f);
    const double f0 = midi_to_hz(midi);
    double ph = 0.0;
    for (int i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / sr;
        const double vib = (overdrive && t > 0.16) ? 0.25 * std::sin(2.0 * kPi * 4.45 * t) : 0.0;
        const double freq = f0 * std::pow(2.0, vib / 12.0);
        ph += 2.0 * kPi * freq / sr;
        double s = 0.70 * std::sin(ph) * std::exp(-t * (overdrive ? 0.8 : 2.1))
                 + 0.36 * std::sin(2.0 * ph) * std::exp(-t * (overdrive ? 1.1 : 3.8))
                 + 0.20 * std::sin(3.0 * ph) * std::exp(-t * (overdrive ? 1.5 : 6.5));
        if (overdrive) s = std::tanh(2.5 * s) / std::tanh(2.5);
        const double env = std::min(1.0, t / 0.008) * std::min(1.0, std::max(0.0, (dur_s + 0.24 - t) / 0.18));
        out[i] = static_cast<float>(0.42 * vel * s * env);
    }
    return out;
}

inline std::vector<float> synth_upright_bass(double midi, double dur_s, double vel, int sr) {
    const int n = std::max(256, static_cast<int>(std::llround((dur_s + 0.12) * sr)));
    std::vector<float> out(n, 0.0f);
    const double f0 = midi_to_hz(midi);
    for (int i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / sr;
        const double s = 0.78 * std::sin(2.0 * kPi * f0 * t) * std::exp(-t * 2.2)
                       + 0.28 * std::sin(4.0 * kPi * f0 * t) * std::exp(-t * 5.2);
        out[i] = static_cast<float>(0.54 * vel * s * std::min(1.0, t / 0.008));
    }
    return out;
}

/*
 * =============================================================================
 * REAL-TIME STOMPBOX / VST3 / AU / TURNTABLE DSP ENGINE (`HypertoneStompboxProcessor`)
 * =============================================================================
 * Zero-allocation real-time `processBlock()` supporting:
 *   1. Live audio-in "Abstraction Distortion Pedal" (tube/harmonic injection scaled
 *      by 4D Sigma^-1 orthogonalized `(hit, edgy, live, nest)` + `relax` dial)
 *   2. Polyphonic MIDI voice + Wall Ping-Pong Responder echo on pause
 *   3. MC Red Plenty 4-second Stereo Turntable Scratch & Beat-Juggle Ring Buffer
 *      with Hermite interpolation, reverse backspin, and battle-mixer crossfader cut!
 */
struct StompboxParams {
    double hit = 0.62;
    double edgy = 0.55;
    double live = 0.60;
    double nest = 0.45;
    double relax = 0.18;
    double dry_wet = 0.75;
    // MC Red Plenty Turntable Deck controls
    bool scratch_active = false;
    double platter_vel = 1.0;   // -3.5 (backspin) .. 0.0 (stop) .. +1.0 (normal) .. +3.5 (chirp)
    double xfader = 0.5;        // 0.0 = Deck A (Dry/Host), 1.0 = Deck B (Wet/Scratch)
    bool xfader_cut = false;    // Battle-mixer transformer cut switch
    int juggle_div = 0;         // 0=off, 4=quarter-beat stutter, 8=eighth-beat juggle
    double bpm = 108.0;
    bool vinyl_crackle = false;
};

struct ActiveVoice {
    bool active = false;
    int midi = 60;
    double phase = 0.0;
    double age_s = 0.0;
    double vel = 0.8;
    bool is_nest = false;
};

class HypertoneStompboxProcessor {
public:
    SigmaInvProjector4D projector;

    explicit HypertoneStompboxProcessor(double sample_rate = 44100.0) {
        prepare(sample_rate);
    }

    void prepare(double sample_rate) {
        sr_ = std::max(8000.0, sample_rate);
        ring_len_ = static_cast<int>(sr_ * 4.0);
        ringL_.assign(ring_len_, 0.0f);
        ringR_.assign(ring_len_, 0.0f);
        write_pos_ = 0;
        total_written_ = 0;
        read_pos_ = 0.0;
        juggle_start_ = 0.0;
        juggle_phase_ = 0;
        rng_state_ = 0x5EED1234u;
        for (auto& v : voices_) v.active = false;
    }

    void noteOn(int midi, float velocity, bool as_nest = false) {
        // Allocate free voice or steal oldest
        int slot = 0;
        double oldest = -1.0;
        for (int i = 0; i < kMaxVoices; ++i) {
            if (!voices_[i].active) { slot = i; break; }
            if (voices_[i].age_s > oldest) { oldest = voices_[i].age_s; slot = i; }
        }
        voices_[slot] = ActiveVoice{true, midi, 0.0, 0.0, clampd(velocity, 0.05, 1.0), as_nest};
    }

    void noteOff(int midi) {
        for (auto& v : voices_) {
            if (v.active && v.midi == midi) v.age_s = std::max(v.age_s, 1.6);
        }
    }

    ControlProjectionResult processBlock(
        float* bufL, float* bufR, int num_samples, const StompboxParams& p
    ) {
        const auto proj = projector.project({p.hit, p.edgy, p.live, p.nest}, p.relax);
        const double hit_e = proj.u_eff[0];
        const double edgy_e = proj.u_eff[1];
        const double live_e = proj.u_eff[2];
        const double nest_e = proj.u_eff[3];

        const double drive = 1.0 + 3.4 * edgy_e;
        const double norm_tanh = std::tanh(drive);
        const double inv_sr = 1.0 / sr_;
        const int juggle_len = (p.juggle_div > 0)
            ? std::max(256, static_cast<int>((60.0 / std::max(50.0, p.bpm)) * (4.0 / p.juggle_div) * sr_))
            : 0;

        for (int i = 0; i < num_samples; ++i) {
            const float inL = bufL[i];
            const float inR = bufR[i];

            // 1. Polyphonic real-time synth + pocket-nest voice sum
            float synL = 0.0f, synR = 0.0f;
            for (auto& v : voices_) {
                if (!v.active) continue;
                const double f0 = midi_to_hz(static_cast<double>(v.midi) + (v.is_nest ? 12.0 : 0.0));
                v.phase += 2.0 * kPi * f0 * inv_sr;
                if (v.phase > 2.0 * kPi) v.phase -= 2.0 * kPi;
                const double env = std::min(1.0, v.age_s / 0.006) * std::exp(-v.age_s * (v.is_nest ? 4.2 : 1.7));
                double s = 0.68 * std::sin(v.phase)
                         + (0.20 + 0.25 * edgy_e) * std::sin(2.0 * v.phase)
                         + (0.08 + 0.22 * (1.0 - hit_e)) * std::sin(3.0 * v.phase);
                if (edgy_e > 0.55) s = std::tanh(drive * s) / norm_tanh;
                const float out_v = static_cast<float>(0.26 * v.vel * env * s);
                synL += v.is_nest ? out_v * 0.45f : out_v * 0.85f;
                synR += v.is_nest ? out_v * 0.95f : out_v * 0.70f;
                v.age_s += inv_sr;
                if (v.age_s > 2.4) v.active = false;
            }

            // 2. Abstraction Distortion Pedal stage on live audio input + synth
            const float sumL = inL + synL;
            const float sumR = inR + synR;
            const float satL = static_cast<float>(std::tanh(drive * sumL) / norm_tanh);
            const float satR = static_cast<float>(std::tanh(drive * sumR) / norm_tanh);
            const float absL = static_cast<float>((1.0 - 0.55 * edgy_e) * sumL + 0.55 * edgy_e * satL * (0.85 + 0.25 * live_e));
            const float absR = static_cast<float>((1.0 - 0.55 * edgy_e) * sumR + 0.55 * edgy_e * satR * (0.85 + 0.25 * live_e));

            // 3. Feed MC Red Plenty 4-second Turntable Ring Buffer
            if (!p.scratch_active && p.juggle_div == 0) {
                ringL_[write_pos_] = absL;
                ringR_[write_pos_] = absR;
                write_pos_ = (write_pos_ + 1) % ring_len_;
                total_written_ = std::min(ring_len_, total_written_ + 1);
                read_pos_ = static_cast<double>(write_pos_);
                juggle_start_ = static_cast<double>((write_pos_ - std::max(1, juggle_len) + ring_len_) % ring_len_);
                juggle_phase_ = 0;
            }

            float deckL = absL, deckR = absR;
            const int valid_len = std::max(1, total_written_);
            if (p.scratch_active || std::abs(p.platter_vel - 1.0) > 1e-3) {
                read_pos_ += clampd(p.platter_vel, -3.5, 3.5);
                while (read_pos_ < 0.0) read_pos_ += valid_len;
                while (read_pos_ >= valid_len) read_pos_ -= valid_len;
                deckL = readHermite(ringL_, read_pos_, valid_len);
                deckR = readHermite(ringR_, read_pos_, valid_len);
            } else if (juggle_len > 0) {
                const double pos = std::fmod(juggle_start_ + static_cast<double>(juggle_phase_) + valid_len, static_cast<double>(valid_len));
                deckL = readHermite(ringL_, pos, valid_len);
                deckR = readHermite(ringR_, pos, valid_len);
                juggle_phase_ = (juggle_phase_ + 1) % juggle_len;
            }

            // Optional authentic subtle vinyl crackle
            if (p.vinyl_crackle) {
                rng_state_ = rng_state_ * 1664525u + 1013904223u;
                const float u = static_cast<float>(rng_state_ & 0xFFFFu) / 65535.0f;
                const float dust = (u > 0.9985f) ? ((u - 0.9985f) * 32.0f) : ((u - 0.5f) * 0.0022f);
                deckL += dust;
                deckR += dust * 0.85f;
            }

            // 4. Battle-Mixer Crossfader (A=Dry/Host <-> B=Abstraction/Scratch) + Transformer Cut!
            const double xf = clampd(p.xfader, 0.0, 1.0);
            const float cut_gain = p.xfader_cut ? 0.0f : 1.0f;
            const float wetL = static_cast<float>((1.0 - xf) * inL + xf * deckL * cut_gain * (0.85 + 0.25 * nest_e));
            const float wetR = static_cast<float>((1.0 - xf) * inR + xf * deckR * cut_gain * (0.85 + 0.25 * nest_e));
            const float dw = static_cast<float>(clampd(p.dry_wet, 0.0, 1.0));
            bufL[i] = std::tanh((1.0f - dw) * inL + dw * wetL);
            bufR[i] = std::tanh((1.0f - dw) * inR + dw * wetR);
        }
        return proj;
    }

private:
    static constexpr int kMaxVoices = 12;
    double sr_ = 44100.0;
    int ring_len_ = 176400;
    std::vector<float> ringL_, ringR_;
    int write_pos_ = 0;
    int total_written_ = 0;
    double read_pos_ = 0.0;
    double juggle_start_ = 0.0;
    int juggle_phase_ = 0;
    uint32_t rng_state_ = 0x5EED1234u;
    std::array<ActiveVoice, kMaxVoices> voices_{};

    float readHermite(const std::vector<float>& buf, double pos, int mod_len) const {
        const int i1 = static_cast<int>(pos) % mod_len;
        const int i0 = (i1 - 1 + mod_len) % mod_len;
        const int i2 = (i1 + 1) % mod_len;
        const int i3 = (i1 + 2) % mod_len;
        const float f = static_cast<float>(pos - std::floor(pos));
        const float y0 = buf[i0], y1 = buf[i1], y2 = buf[i2], y3 = buf[i3];
        const float c0 = y1;
        const float c1 = 0.5f * (y2 - y0);
        const float c2 = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3;
        const float c3 = 0.5f * (y3 - y0) + 1.5f * (y1 - y2);
        return ((c3 * f + c2) * f + c1) * f + c0;
    }
};

}  // namespace hypertone
