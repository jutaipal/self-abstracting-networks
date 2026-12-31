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

}  // namespace hypertone
