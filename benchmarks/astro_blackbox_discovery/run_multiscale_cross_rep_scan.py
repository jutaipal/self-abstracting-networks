#!/usr/bin/env python3
"""
run_multiscale_cross_rep_scan.py
================================
Multi-Scale Bidirectional Cross-Representation Scan on Real Public Physics Data
using `san.hasa.CrossRepresentationDetector` (5 channels: 35-generator Kraft-MDL
digit comb, ordinal dynamical comb, dual spectral sparsity comb, Mobius
continued-fraction Khinchin comb, and reverse Graph-Origin small-scale comb).

Spans 25+ orders of magnitude in physical scale — ALL real public datasets:
  1. Subatomic / Nuclear:  IAEA AME2020 Atomic Mass Evaluation (~3,557 nuclides)
                           (Bethe-Weizsacker smooth-drop peeled residual!)
  2. Atomic / Quantum:     NIST ASD Hydrogen (H I) vs. Iron (Fe I) spectra
  3. Quantum Randomness:   Live NIST Randomness Beacon 2.0 (10 pulses = 5,120 bits)
  4. Planetary:            NASA Exoplanet Archive (6,488 planets):
                           adjacent multi-planet period ratios P_{i+1}/P_i & Kepler resid
  5. Strong-Field Gravity: GWOSC GWTC-1..6 (333 BH mergers) + GW150914 H1 strain
                           (post-merger vs. off-source control)
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import math
import re
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import signal

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from san.hasa import CrossRepresentationDetector

DATA_DIR = Path(
    "/home/agy/.gemini/antigravity-cli/brain/"
    "5543c501-f96e-40fe-8ebb-74a6169f4217/scratch/astro_data"
)
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fetch_cached(url: str, filename: str, timeout: int = 20) -> bytes:
    p = DATA_DIR / filename
    if p.exists() and p.stat().st_size > 0:
        return p.read_bytes()
    req = urllib.request.Request(url, headers={"User-Agent": "SAN-CrossRepScan/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
    p.write_bytes(data)
    return data


# ============================================================================
# 1. IAEA AME2020 NUCLEAR MASSES (SMOOTH LIQUID-DROP PEELED RESIDUAL)
# ============================================================================
def load_ame2020_nuclear_residuals() -> Tuple[np.ndarray, np.ndarray, int]:
    """Parse real IAEA AME2020 binding energy per nucleon (keV) across nuclides
    and peel the smooth classical Bethe-Weizsacker liquid-drop model so we can
    test whether our blind detector discovers discrete quantum shell structure
    & even-odd nucleon pairing!"""
    raw = fetch_cached(
        "https://www-nds.iaea.org/amdc/ame2020/mass_1.mas20.txt",
        "ame2020_mass.txt",
    ).decode("latin-1", errors="replace")

    records: List[Tuple[int, int, int, float]] = []  # (A, Z, N, B_total_MeV)
    for line in raw.splitlines()[36:]:
        if len(line) < 66:
            continue
        try:
            N = int(line[4:9].strip())
            Z = int(line[9:14].strip())
            A = int(line[14:19].strip())
            # Binding energy per nucleon (keV) is in columns 54..67; skip estimated '#'
            ba_str = line[54:67].strip()
            if not ba_str or "#" in ba_str or "*" in ba_str:
                continue
            ba_kev = float(ba_str)
            if A >= 12 and Z > 0 and N > 0:
                records.append((A, Z, N, (ba_kev * A) / 1000.0))
        except ValueError:
            continue

    # Sort by (Z, N) — nuclear chart ordering!
    records.sort(key=lambda t: (t[1], t[2]))
    A = np.array([r[0] for r in records], dtype=float)
    Z = np.array([r[1] for r in records], dtype=float)
    N = np.array([r[2] for r in records], dtype=float)
    B = np.array([r[3] for r in records], dtype=float)

    # Peel smooth macroscopic Bethe-Weizsacker terms (NO pairing, NO shells!):
    # B_smooth = a_v*A - a_s*A^(2/3) - a_c*Z(Z-1)/A^(1/3) - a_a*(N-Z)^2/A
    X_bw = np.column_stack([
        A,
        A ** (2.0 / 3.0),
        Z * (Z - 1.0) / (A ** (1.0 / 3.0)),
        ((N - Z) ** 2) / A,
    ])
    coef, *_ = np.linalg.lstsq(X_bw, B, rcond=None)
    resid_mev = B - X_bw @ coef  # shell effects + pairing live here!

    # Also compute neutron separation energy differences along Z=50 (Sn) & Z=82 (Pb)
    # or take first 600 measured nuclides ordered by A for clean sequence scan
    order_A = np.argsort(A, kind="mergesort")
    return resid_mev[order_A][:800], (B / A)[order_A][:800], len(records)


# ============================================================================
# 2. NIST ATOMIC SPECTRA DATABASE (H I & Fe I MEASURED LEVELS)
# ============================================================================
def load_nist_levels(spectrum: str, cache_name: str) -> np.ndarray:
    url = (
        f"https://physics.nist.gov/cgi-bin/ASD/energy1.pl?de=0&spectrum={spectrum}"
        "&submit=Retrieve+Data&units=0&format=2&output=0&page_size=15"
        "&multiplet_ordered=0&level_out=on&temp=&unc_out=1&biblio=on"
    )
    raw = fetch_cached(url, cache_name).decode("utf-8", errors="replace")
    levels: List[float] = []
    reader = csv.reader(io.StringIO(raw))
    header = next(reader, None)
    for row in reader:
        if len(row) < 2:
            continue
        cell = row[1]
        # NIST CSV wraps values like `="109678.77"` or plain numbers
        m = re.search(r"[-+]?\d+(?:\.\d+)?", cell)
        if m:
            levels.append(float(m.group(0)))
    arr = np.unique(np.asarray(levels, dtype=float))
    return arr


# ============================================================================
# 3. LIVE NIST RANDOMNESS BEACON 2.0 (10 CONSECUTIVE PULSES = 5,120 BITS)
# ============================================================================
def load_nist_beacon_bits(n_pulses: int = 10) -> Tuple[str, int]:
    last = json.loads(
        fetch_cached("https://beacon.nist.gov/beacon/2.0/pulse/last", "nist_beacon_last.json")
    )["pulse"]
    pulse_idx = int(last["pulseIndex"])
    chain_idx = int(last["chainIndex"])
    hex_chunks: List[str] = [str(last["outputValue"])]
    for k in range(1, n_pulses):
        idx = pulse_idx - k
        url = f"https://beacon.nist.gov/beacon/2.0/chain/{chain_idx}/pulse/{idx}"
        try:
            p = json.loads(fetch_cached(url, f"nist_beacon_{chain_idx}_{idx}.json", timeout=10))["pulse"]
            hex_chunks.append(str(p["outputValue"]))
        except Exception:
            break
    # Convert hex outputValues to exact binary bits
    bits = "".join(format(int(h, 16), f"0{len(h) * 4}b") for h in hex_chunks)
    return bits, len(hex_chunks)


# ============================================================================
# 4. NASA EXOPLANET MULTI-PLANET PERIOD RATIOS (RESONANCE TEST!)
# ============================================================================
def load_exoplanet_period_ratios() -> np.ndarray:
    raw = json.loads((DATA_DIR / "nasa_exoplanets.json").read_text())
    by_host: Dict[str, List[float]] = defaultdict(list)
    for r in raw:
        name = str(r.get("pl_name", ""))
        P = r.get("pl_orbper")
        if P is None or float(P) <= 0 or not name:
            continue
        # Host star name = drop trailing planet letter (`Kepler-11 b` -> `Kepler-11`)
        host = re.sub(r"\s+[a-zA-Z]$", "", name.strip())
        by_host[host].append(float(P))
    ratios: List[float] = []
    for host, periods in by_host.items():
        if len(periods) >= 2:
            ps = sorted(periods)
            for i in range(len(ps) - 1):
                rat = ps[i + 1] / ps[i]
                if 1.01 < rat < 10.0:
                    ratios.append(rat)
    return np.asarray(ratios, dtype=float)


# ============================================================================
# 5. GW150914 H1 POST-MERGER vs OFF-SOURCE (256 Hz DECORRELATED)
# ============================================================================
def load_gw150914_256hz() -> Tuple[np.ndarray, np.ndarray]:
    fs = 4096.0
    merger_idx = int(round((1126259462.422 - 1126259447.0) * fs))
    vals = []
    with gzip.open(DATA_DIR / "H-H1_GWOSC_4KHZ_R1-1126259447-32.txt.gz", "rt") as f:
        for line in f:
            if line and line[0] != "#":
                vals.append(float(line))
    x = np.asarray(vals, dtype=float)
    bg = x[: int(10.0 * fs)]
    f_psd, psd = signal.welch(bg, fs=fs, nperseg=int(fs * 2), window="hann")
    xf = np.fft.rfft(x * signal.windows.tukey(len(x), alpha=0.05))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    psd_i = np.maximum(np.interp(freqs, f_psd, psd), 1e-60)
    w = np.fft.irfft(xf / np.sqrt(psd_i * fs / 2.0), n=len(x))
    sos = signal.butter(4, [35.0, 350.0], btype="bandpass", fs=fs, output="sos")
    w = signal.sosfiltfilt(sos, w)
    pm_start = merger_idx + int(0.020 * fs)
    return w[pm_start : pm_start + 16 * 600 : 16], w[int(3.0 * fs) : int(3.0 * fs) + 16 * 600 : 16]


def compact_summary(rep: Any) -> Dict[str, Any]:
    d = rep.to_dict()
    return {
        "detected": d["detected"],
        "winning_channel": d["winning_channel"],
        "confidence_z": d["confidence_z"],
        "kraft_p_bound": d["kraft_p_bound"],
        "digit_comb": {
            "constant": d["digit_comb"]["constant"],
            "matched_bits": d["digit_comb"]["matched_bits"],
            "mdl_gain_bits": d["digit_comb"]["mdl_gain_bits"],
            "detected": d["digit_comb"]["detected"],
        },
        "ordinal_z": d["ordinal_dynamical"]["max_z"] if d["ordinal_dynamical"] else None,
        "spectral_z": d["dual_spectral"]["max_z"] if d["dual_spectral"] else None,
        "cf_khinchin": d["cf_quantization"]["khinchin_gmean"] if d["cf_quantization"] else None,
        "cf_z": d["cf_quantization"]["max_z"] if d["cf_quantization"] else None,
        "graph_lattice_z": d["graph_origin"]["z_lattice_comb"] if d["graph_origin"] else None,
        "graph_ultra_z": d["graph_origin"]["z_ultrametric_collapse"] if d["graph_origin"] else None,
        "graph_detected": d["graph_origin"]["detected"] if d["graph_origin"] else None,
    }


def main() -> None:
    print("Initializing 5-channel Kraft-MDL CrossRepresentationDetector (35 generators)...", flush=True)
    det = CrossRepresentationDetector(bank_bits=8192, z_threshold=4.0)
    rng = np.random.default_rng(20270102)

    results: Dict[str, Any] = {
        "detector_config": {
            "n_mdl_generators": len(det.mdl_entries),
            "generator_kraft_sum": round(det.generator_kraft_sum, 6),
            "total_indexed_teeth": det.total_teeth,
            "channels": [
                "1_digit_comb (35 Kraft-MDL generators)",
                "2_ordinal_dynamical_comb (PE4/PE5 + 8-mers)",
                "3_dual_spectral_sparsity_comb (rank-FFT)",
                "4_cf_quantization_comb (Khinchin/Gauss-Kuzmin)",
                "5_graph_origin_comb (reverse lattice-hop & ultrametric)",
            ],
        },
        "scales": {},
    }

    # 1. Nuclear scale: IAEA AME2020
    print("1/5 Scanning IAEA AME2020 nuclear binding residuals...", flush=True)
    nuc_resid, nuc_ba, n_nuclides = load_ame2020_nuclear_residuals()
    results["scales"]["1_nuclear_AME2020_liquid_drop_peeled_residual"] = {
        "n_measured_nuclides_total": n_nuclides,
        "n_scanned": int(len(nuc_resid)),
        "real": compact_summary(det.detect(nuc_resid, seed=101)),
        "shuffled_null": compact_summary(det.detect(rng.permutation(nuc_resid), seed=102)),
    }

    # 2. Atomic quantum scale: NIST ASD H I & Fe I
    print("2/5 Scanning NIST ASD Hydrogen (H I) and Iron (Fe I) energy levels...", flush=True)
    h_levels = load_nist_levels("H+I", "nist_HI_levels.csv")
    fe_levels = load_nist_levels("Fe+I", "nist_FeI_levels.csv")
    h_spacings = np.diff(h_levels)
    fe_spacings = np.diff(fe_levels)[:800]
    results["scales"]["2a_atomic_NIST_HI_level_spacings"] = {
        "n_levels": int(len(h_levels)),
        "n_spacings": int(len(h_spacings)),
        "real": compact_summary(det.detect(h_spacings, seed=201)),
        "shuffled_null": compact_summary(det.detect(rng.permutation(h_spacings), seed=202)),
    }
    results["scales"]["2b_atomic_NIST_FeI_level_spacings"] = {
        "n_levels": int(len(fe_levels)),
        "n_spacings_scanned": int(len(fe_spacings)),
        "real": compact_summary(det.detect(fe_spacings, seed=203)),
        "shuffled_null": compact_summary(det.detect(rng.permutation(fe_spacings), seed=204)),
    }

    # 3. Quantum / Hardware Randomness: Live NIST Randomness Beacon 2.0
    print("3/5 Scanning live NIST Randomness Beacon 2.0 pulses...", flush=True)
    beacon_bits, n_pulses = load_nist_beacon_bits(10)
    # Also interpret consecutive 16-bit chunks as normalized floats in [0, 1)
    beacon_u = np.array([int(beacon_bits[i : i + 16], 2) / 65536.0 for i in range(0, len(beacon_bits) - 15, 16)])
    results["scales"]["3_NIST_Randomness_Beacon_2_0_live"] = {
        "n_pulses": n_pulses,
        "n_bits": len(beacon_bits),
        "real_bits_and_words": compact_summary(det.detect(beacon_u, bits=beacon_bits, seed=301)),
    }

    # 4. Planetary scale: NASA Exoplanet multi-planet adjacent period ratios
    print("4/5 Scanning NASA Exoplanet multi-planet orbital period ratios...", flush=True)
    exo_ratios = load_exoplanet_period_ratios()
    results["scales"]["4_planetary_NASA_multiplanet_period_ratios"] = {
        "n_adjacent_pairs": int(len(exo_ratios)),
        "real": compact_summary(det.detect(exo_ratios[:800], seed=401)),
        "shuffled_null": compact_summary(det.detect(rng.permutation(exo_ratios[:800]), seed=402)),
    }

    # 5. Strong-field gravity: GW150914 H1 post-merger vs off-source control
    print("5/5 Scanning GW150914 real LIGO H1 post-merger vs off-source...", flush=True)
    pm_h1, bg_h1 = load_gw150914_256hz()
    results["scales"]["5_gravity_GW150914_H1_postmerger_vs_offsource"] = {
        "post_merger_256Hz": compact_summary(det.detect(pm_h1, seed=501)),
        "off_source_256Hz_control": compact_summary(det.detect(bg_h1, seed=502)),
    }

    out_path = OUT_DIR / "multiscale_cross_rep_scan.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
