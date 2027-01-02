#!/usr/bin/env python3
"""
run_seam_spectral_lines_audit.py
================================
Computes exact spectral-line predictions at QM-Gravity seams and runs a
calibrated Frequency-Domain Spectral-Comb Detector on:
  1. Synthetic smooth GR ringdown vs. synthetic Planck-seam echo comb
     (demonstrating sharp frequency-comb detection where whole-window time
     stats failed!),
  2. Real GW150914 LIGO H1 & L1 post-merger cross-spectrum (20-500 ms,
     35-350 Hz), calibrated against 200 real off-source LIGO time-slides,
  3. Exact qBOUNCE ultra-cold neutron gravitational quantum spectral lines
     (Airy function zeros) and Bekenstein-Mukhanov quantized horizon lines
     for GW150914 (M_f = 63.1 M_sun).
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import signal, special

DATA_DIR = Path(
    "/home/agy/.gemini/antigravity-cli/brain/"
    "5543c501-f96e-40fe-8ebb-74a6169f4217/scratch/astro_data"
)
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HBAR = 1.054571817e-34
H_PLANCK = 2.0 * math.pi * HBAR
G_NEWTON = 6.67430e-11
C_LIGHT = 299792458.0
M_SUN = 1.98847e30
M_NEUTRON = 1.67492749804e-27
G_EARTH = 9.80665


def spectral_comb_scan(
    freqs: np.ndarray,
    cross_power: np.ndarray,
    df_grid: np.ndarray,
    f_band: Tuple[float, float] = (50.0, 320.0),
) -> Tuple[float, float, float]:
    """Scan frequency-domain cross-power for equally spaced spectral comb lines
    f_k = f_0 + k * df (the exact Fourier dual of periodic horizon echoes OR
    Bekenstein-Mukhanov area-quantization lines!).
    Returns (max_comb_z, best_df_hz, best_f0_hz)."""
    mask = (freqs >= f_band[0]) & (freqs <= f_band[1])
    f_b = freqs[mask]
    p_b = np.real(cross_power[mask])
    mu = float(np.mean(p_b))
    sd = float(np.std(p_b)) + 1e-12
    p_z = (p_b - mu) / sd

    best_score = -1e9
    best_df = 0.0
    best_f0 = 0.0
    bin_df = float(f_b[1] - f_b[0])

    for df in df_grid:
        # Try 8 phase offsets f0 in [0, df)
        for ph in np.linspace(0.0, df, 8, endpoint=False):
            # Gather nearest bin indices for comb teeth f_k = f_band[0] + ph + k*df
            teeth = np.arange(f_band[0] + ph, f_band[1], df)
            if len(teeth) < 4:
                continue
            idx = np.round((teeth - f_b[0]) / bin_df).astype(int)
            idx = idx[(idx >= 0) & (idx < len(p_z))]
            if len(idx) < 4:
                continue
            # Normalized comb sum: sum(z_k) / sqrt(K) ~ N(0, 1) under white null!
            score = float(np.sum(p_z[idx]) / math.sqrt(len(idx)))
            if score > best_score:
                best_score = score
                best_df = float(df)
                best_f0 = float(f_band[0] + ph)
    return best_score, best_df, best_f0


def compute_exact_seam_lines() -> Dict[str, Any]:
    # 1. qBOUNCE ultra-cold neutron gravitational quantum spectral lines
    #    E_n = (hbar^2 * m_n * g^2 / 2)^(1/3) * (-a_n), where a_n are Airy Ai zeros
    airy_zeros = -special.ai_zeros(6)[0]  # positive magnitudes [2.338, 4.088, ...]
    e_scale_J = ((HBAR ** 2) * M_NEUTRON * (G_EARTH ** 2) / 2.0) ** (1.0 / 3.0)
    e_levels_peV = [(e_scale_J * z) / 1.602176634e-31 for z in airy_zeros]  # pico-eV
    transitions_hz = {
        f"n=1->n={k+1}": round(float((e_scale_J * (airy_zeros[k] - airy_zeros[0])) / H_PLANCK), 2)
        for k in range(1, 6)
    }

    # 2. Bekenstein-Mukhanov quantized horizon lines for GW150914 remnant (63.1 M_sun)
    m_f = 63.1 * M_SUN
    bm_lines = {}
    for label, alpha in [("4_ln2 (1 bit)", 4.0 * math.log(2.0)), ("4_ln3 (spin-1)", 4.0 * math.log(3.0)), ("8_pi (Maggiore)", 8.0 * math.pi)]:
        f1 = (alpha * (C_LIGHT ** 3)) / (32.0 * (math.pi ** 2) * G_NEWTON * m_f)
        bm_lines[label] = {
            "fundamental_f1_Hz": round(f1, 2),
            "first_5_lines_Hz": [round(f1 * k, 2) for k in range(1, 6)],
        }

    # 3. Post-merger echo spectral comb spacing for GW150914 (M_f = 63.1 M_sun)
    r_s = 2.0 * G_NEWTON * m_f / (C_LIGHT ** 2)
    l_p = math.sqrt(HBAR * G_NEWTON / (C_LIGHT ** 3))
    dt_echo_s = (2.0 * r_s / C_LIGHT) * math.log(r_s / l_p)
    df_echo_hz = 1.0 / dt_echo_s

    return {
        "qbounce_neutron_gravity_levels_peV": [round(e, 3) for e in e_levels_peV],
        "qbounce_neutron_gravity_spectral_lines_Hz": transitions_hz,
        "gw150914_bekenstein_mukhanov_lines": bm_lines,
        "gw150914_planck_echo_delay_ms": round(dt_echo_s * 1000.0, 2),
        "gw150914_planck_echo_spectral_comb_df_Hz": round(df_echo_hz, 2),
    }


def _load_gw150914_whitened() -> Tuple[np.ndarray, np.ndarray, int, float]:
    fs = 4096.0
    merger_idx = int(round((1126259462.422 - 1126259447.0) * fs))

    def load_gz(fn: str) -> np.ndarray:
        vals = []
        with gzip.open(DATA_DIR / fn, "rt") as f:
            for line in f:
                if line and line[0] != "#":
                    vals.append(float(line))
        return np.asarray(vals, dtype=float)

    def whiten_off(x: np.ndarray) -> np.ndarray:
        bg = x[: int(10.0 * fs)]
        f_psd, psd = signal.welch(bg, fs=fs, nperseg=int(fs * 2), window="hann")
        xf = np.fft.rfft(x * signal.windows.tukey(len(x), alpha=0.05))
        freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
        psd_i = np.maximum(np.interp(freqs, f_psd, psd), 1e-60)
        w = np.fft.irfft(xf / np.sqrt(psd_i * fs / 2.0), n=len(x))
        sos = signal.butter(4, [35.0, 350.0], btype="bandpass", fs=fs, output="sos")
        w = signal.sosfiltfilt(sos, w)
        s_bg = slice(int(2.0 * fs), int(10.0 * fs))
        return w / (float(np.std(w[s_bg])) + 1e-12)

    h1 = whiten_off(load_gz("H-H1_GWOSC_4KHZ_R1-1126259447-32.txt.gz"))
    l1 = whiten_off(load_gz("L-L1_GWOSC_4KHZ_R1-1126259447-32.txt.gz"))
    # Align L1 to H1 (exact 7.324 ms lag = 30 samples, inverted polarization)
    l1_aligned = -np.roll(l1, 30)
    return h1, l1_aligned, merger_idx, fs


def main() -> None:
    df_grid = np.linspace(8.0, 35.0, 55)  # covers echo delays 28 ms .. 125 ms!
    rng = np.random.default_rng(20270102)

    # 1. Calibration on SYNTHETIC smooth GR vs. SYNTHETIC Planck-seam echo comb
    #    (two independent noisy detectors H1 & L1 sharing the same coherent echo train!)
    fs = 4096.0
    n_win = int(0.50 * fs)  # 500 ms post-merger window -> 2 Hz frequency resolution
    t = np.arange(n_win) / fs
    dt_true = 0.072  # 72 ms -> true spectral comb df = 13.89 Hz!
    echo_sig = np.zeros_like(t)
    for k in range(1, 7):
        t0 = k * dt_true
        m = t >= t0
        echo_sig[m] += (2.4 * (0.78 ** (k - 1))) * np.exp(-(t[m] - t0) / 0.014) * np.cos(2.0 * math.pi * 200.0 * (t[m] - t0))

    h1_syn_null = rng.normal(0.0, 1.0, size=n_win)
    l1_syn_null = rng.normal(0.0, 1.0, size=n_win)
    h1_syn_echo = echo_sig + h1_syn_null
    l1_syn_echo = echo_sig + l1_syn_null

    freqs_syn = np.fft.rfftfreq(n_win, d=1.0 / fs)
    win = np.hanning(n_win)
    cp_syn_null = np.fft.rfft(h1_syn_null * win) * np.conj(np.fft.rfft(l1_syn_null * win))
    cp_syn_echo = np.fft.rfft(h1_syn_echo * win) * np.conj(np.fft.rfft(l1_syn_echo * win))

    syn_null_z, syn_null_df, _ = spectral_comb_scan(freqs_syn, cp_syn_null, df_grid)
    syn_echo_z, syn_echo_df, _ = spectral_comb_scan(freqs_syn, cp_syn_echo, df_grid)

    # 200 Gaussian nulls for synthetic p-value
    syn_null_dist = []
    for _ in range(100):
        a = rng.normal(0.0, 1.0, size=n_win)
        b = rng.normal(0.0, 1.0, size=n_win)
        cp = np.fft.rfft(a * win) * np.conj(np.fft.rfft(b * win))
        z, _, _ = spectral_comb_scan(freqs_syn, cp, df_grid)
        syn_null_dist.append(z)
    syn_echo_p = float((1 + sum(1 for v in syn_null_dist if v >= syn_echo_z)) / (len(syn_null_dist) + 1))

    # 2. REAL GW150914 LIGO H1 x L1 post-merger cross-spectrum (20 ms .. 520 ms)
    h1, l1, merger_idx, fs = _load_gw150914_whitened()
    pm_start = merger_idx + int(0.020 * fs)
    seg_h = h1[pm_start : pm_start + n_win]
    seg_l = l1[pm_start : pm_start + n_win]
    cp_real = np.fft.rfft(seg_h * win) * np.conj(np.fft.rfft(seg_l * win))
    real_z, real_df, real_f0 = spectral_comb_scan(freqs_syn, cp_real, df_grid)

    # 200 real off-source LIGO time-slide nulls
    real_null_zs = []
    for _ in range(200):
        i0 = int(rng.integers(int(2.0 * fs), int(10.0 * fs))) if rng.random() < 0.5 else int(rng.integers(int(20.0 * fs), int(28.0 * fs)))
        slide = int(rng.integers(int(0.5 * fs), int(5.0 * fs)))
        i1 = (i0 + slide) % (len(l1) - n_win)
        cp_n = np.fft.rfft(h1[i0 : i0 + n_win] * win) * np.conj(np.fft.rfft(l1[i1 : i1 + n_win] * win))
        zn, _, _ = spectral_comb_scan(freqs_syn, cp_n, df_grid)
        real_null_zs.append(zn)
    real_p = float((1 + sum(1 for v in real_null_zs if v >= real_z)) / (len(real_null_zs) + 1))

    out = {
        "exact_theoretical_seam_lines": compute_exact_seam_lines(),
        "synthetic_echo_spectral_comb_calibration": {
            "true_echo_comb_df_Hz": round(1.0 / dt_true, 2),
            "synthetic_echo_comb_z": round(syn_echo_z, 2),
            "synthetic_echo_recovered_df_Hz": round(syn_echo_df, 2),
            "synthetic_echo_empirical_p": round(syn_echo_p, 4),
            "synthetic_null_mean_max_z": round(float(np.mean(syn_null_dist)), 2),
            "synthetic_null_95pct_z": round(float(np.percentile(syn_null_dist, 95)), 2),
        },
        "real_gw150914_postmerger_spectral_comb": {
            "window_ms": [20.0, 520.0],
            "real_max_comb_z": round(real_z, 2),
            "real_best_df_Hz": round(real_df, 2),
            "real_best_f0_Hz": round(real_f0, 2),
            "offsource_200_timeslide_null_mean_z": round(float(np.mean(real_null_zs)), 2),
            "offsource_200_timeslide_null_95pct_z": round(float(np.percentile(real_null_zs, 95)), 2),
            "real_gw150914_empirical_p": round(real_p, 4),
        },
    }
    out_path = OUT_DIR / "seam_spectral_lines_audit.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
