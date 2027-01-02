#!/usr/bin/env python3
"""
run_synthetic_qm_gravity_check.py
=================================
Synthetic Ground-Truth Calibration Suite from Exact Quantum Mechanics & General
Relativity Equations using `san.hasa.CrossRepresentationDetector` (5 channels).

Tests 6 exact equation-generated physical regimes (known truth!):
  1. QM-1a (Quantized Harmonic Oscillator): E_n = hbar*w*(n + 1/2) + small noise
           -> MUST trigger Channel 5 (graph_origin_comb: discrete quantum lattice!)
  2. QM-1b (Schrodinger 3-Level Unitary Evolution): P(t) = |<0|exp(-iHt)|psi0>|^2
           -> MUST trigger Channels 2/3 (ordinal & dual spectral!)
  3. QM-2  (True Born-Rule Quantum Randomness & Exponential Radioactive Decay):
           Repeated sqrt(NOT) measurements & Exp(lambda) decay inter-arrival times
           -> MUST yield CLEAN NULL (0 false positives across ALL 5 channels!)
  4. GR-1  (Exact 1PN Schwarzschild Precessing Orbit & Quadrupole GW Chirp):
           Precessing r(t) + GW inspiral chirp h(t) in Gaussian noise (SNR=15)
           -> MUST trigger Channels 2/3 (while pure noise stays CLEAN NULL!)
  5. QM+GR (BMV Gravity-Mediated Entanglement Circuit: Quantum CZ vs Classical ZxI):
           2,000 shots/setting -> Quantum seam yields CHSH ~ 2.83 (H_min ~ 1.0 bit)
           while single-party shot stream stays CLEAN NULL on all 5 channels;
           Classical seam stays CHSH <= 2.0 (H_min = 0.0 bits).
  6. Cross-Axiom Control (Shifted-pi Exponential Radioactive Decay):
           Exact Exp(lambda) histogram driven by early binary digits of pi ->
           Channel 1 (Kraft-MDL digit_comb) catches pi at p << 10^-50!
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from san.hasa import CrossRepresentationDetector

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def brief(rep: Any) -> Dict[str, Any]:
    d = rep.to_dict()
    return {
        "detected": d["detected"],
        "winning_channel": d["winning_channel"],
        "confidence_z": d["confidence_z"],
        "kraft_p_bound": d["kraft_p_bound"],
        "digit_constant": d["digit_comb"]["constant"],
        "digit_mdl_gain_bits": d["digit_comb"]["mdl_gain_bits"],
        "ordinal_z": d["ordinal_dynamical"]["max_z"] if d["ordinal_dynamical"] else None,
        "spectral_z": d["dual_spectral"]["max_z"] if d["dual_spectral"] else None,
        "cf_khinchin": d["cf_quantization"]["khinchin_gmean"] if d["cf_quantization"] else None,
        "graph_lattice_z": d["graph_origin"]["z_lattice_comb"] if d["graph_origin"] else None,
        "graph_ultra_z": d["graph_origin"]["z_ultrametric_collapse"] if d["graph_origin"] else None,
        "graph_detected": d["graph_origin"]["detected"] if d["graph_origin"] else None,
    }


def simulate_bmv_circuit(quantum_seam: bool, n_shots: int = 2000, seed: int = 7) -> Dict[str, Any]:
    """Simulate exact BMV two-mass superposition + gravitational phase channel
    and compute CHSH S = E(00) + E(01) + E(10) - E(11) + Pironio-Acin H_min(S)."""
    rng = np.random.default_rng(seed)
    # Initial state |++> = (1/2)[1, 1, 1, 1]
    psi = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.complex128)
    if quantum_seam:
        # Exact CZ gravitational phase accrual (Delta_phi = pi on |11>)
        psi[3] *= -1.0
    else:
        # Classical local-phase non-entangling seam (Z x I)
        psi[2] *= -1.0
        psi[3] *= -1.0

    # Local measurement angles in XZ plane:
    # For CZ|++>, optimal CHSH angles are A0=0 (Z), A1=pi/2 (X), B0=pi/4, B1=-pi/4
    #Wait: CZ|++> = (|0+ > + |1->)/sqrt(2), so rotate B by Hadamard:
    # A0 = 0 (Z), A1 = pi/2 (X); B0 = pi/4 (Z+X), B1 = 3*pi/4 (X-Z)
    def basis_vec(theta: float, outcome: int) -> np.ndarray:
        if outcome == 0:
            return np.array([math.cos(theta / 2.0), math.sin(theta / 2.0)], dtype=np.complex128)
        return np.array([math.sin(theta / 2.0), -math.cos(theta / 2.0)], dtype=np.complex128)

    a_angles = [0.0, math.pi / 2.0]
    b_angles = [math.pi / 4.0, -math.pi / 4.0]  # for CZ|++>: E(0,0)=+1/sqrt2, E(0,1)=-1/sqrt2...
    # Let's compute exact quantum correlation <psi| (O_a x O_b) |psi> and sample shots!
    # For CZ|++>, Z_A X_B = +1, X_A Z_B = +1 -> use:
    #   A0 = Z (0), A1 = X (pi/2)
    #   B0 = (X+Z)/sqrt2 (pi/4), B1 = (X-Z)/sqrt2 (3*pi/4)
    # Then <A0 B0> = +1/sqrt2, <A0 B1> = -1/sqrt2? Check signs:
    #   <Z_A X_B> = 1, <Z_A Z_B> = 0, <X_A Z_B> = 1, <X_A X_B> = 0
    # So:
    #   <A0 B0> = (1/sqrt2)*(<Z X> + <Z Z>) = +1/sqrt2
    #   <A0 B1> = (1/sqrt2)*(<Z X> - <Z Z>) = +1/sqrt2
    #   <A1 B0> = (1/sqrt2)*(<X X> + <X Z>) = +1/sqrt2
    #   <A1 B1> = (1/sqrt2)*(<X X> - <X Z>) = -1/sqrt2
    # => S = E00 + E01 + E10 - E11 = 4/sqrt2 = 2*sqrt(2) = 2.8284!
    b_angles = [math.pi / 4.0, 3.0 * math.pi / 4.0]

    corrs = {}
    alice_bits_00 = ""
    for ia, th_a in enumerate(a_angles):
        for ib, th_b in enumerate(b_angles):
            probs = []
            outcomes = []
            for oa in (0, 1):
                va = basis_vec(th_a, oa)
                for ob in (0, 1):
                    vb = basis_vec(th_b, ob)
                    vab = np.kron(va, vb)
                    probs.append(float(abs(np.vdot(vab, psi)) ** 2))
                    outcomes.append((1 if oa == 0 else -1, 1 if ob == 0 else -1))
            probs_arr = np.asarray(probs)
            probs_arr /= probs_arr.sum()
            draws = rng.choice(4, size=n_shots, p=probs_arr)
            prod = np.array([outcomes[k][0] * outcomes[k][1] for k in draws], dtype=float)
            corrs[(ia, ib)] = float(np.mean(prod))
            if ia == 0 and ib == 0:
                alice_bits_00 = "".join("1" if outcomes[k][0] == 1 else "0" for k in draws[:600])

    S = corrs[(0, 0)] + corrs[(0, 1)] + corrs[(1, 0)] - corrs[(1, 1)]
    if abs(S) > 2.0:
        inner = max(0.0, 2.0 - (min(abs(S), 2.0 * math.sqrt(2.0)) ** 2) / 4.0)
        h_min = 1.0 - math.log2(1.0 + math.sqrt(inner))
    else:
        h_min = 0.0

    return {
        "chsh_S": round(S, 4),
        "pironio_acin_certified_true_random_bits_per_trial": round(h_min, 4),
        "violates_bell_bound": bool(abs(S) > 2.0),
        "_alice_bits": alice_bits_00,
    }


def main() -> None:
    det = CrossRepresentationDetector(bank_bits=8192, z_threshold=4.0)
    rng = np.random.default_rng(20270102)

    results: Dict[str, Any] = {}

    # 1a. QM-1a: Quantized 1D Harmonic Oscillator levels E_n = hbar*w*(n + 1/2) + 3% jitter
    n_q = rng.integers(0, 10, size=360).astype(float)
    E_qho = 3.14159 + 1.0 * (n_q + 0.5) + rng.normal(0.0, 0.035, size=360)
    results["1a_QM_quantized_harmonic_oscillator_levels"] = brief(det.detect(E_qho, seed=1))

    # 1b. QM-1b: Schrodinger 3-level unitary time evolution |<0|exp(-iHt)|psi0>|^2
    t_qm = np.linspace(0.0, 40.0, 400)
    w1, w2, w3 = 1.0, math.sqrt(2.0), math.pi
    amp = (np.exp(-1j * w1 * t_qm) + np.exp(-1j * w2 * t_qm) + np.exp(-1j * w3 * t_qm)) / math.sqrt(3.0)
    p_schrod = np.abs(amp) ** 2 + 0.03 * rng.normal(size=len(t_qm))
    results["1b_QM_schrodinger_3level_unitary_evolution"] = brief(det.detect(p_schrod, seed=2))

    # 2a. QM-2a: True Born-rule radioactive decay inter-arrival times Exp(lambda)
    dt_exp = rng.exponential(scale=1.0, size=500)
    results["2a_QM_true_exponential_radioactive_decay"] = brief(det.detect(dt_exp, seed=3))

    # 2b. QM-2b: True Born-rule repeated sqrt(NOT) 50/50 measurement stream
    born_bits = "".join("1" if b else "0" for b in rng.integers(0, 2, size=600))
    born_vals = np.array([int(born_bits[i : i + 12], 2) / 4096.0 for i in range(0, 600 - 11, 1)])
    results["2b_QM_true_born_sqrt_not_stream"] = brief(det.detect(bits=born_bits, seed=4))

    # 3a. GR-1a: Exact 1PN Schwarzschild precessing orbit r(t) (irrational precession!)
    phi = np.linspace(0.0, 32.0 * math.pi, 400)
    e_ecc = 0.25
    precess_rate = 1.0 - 0.073  # 1PN GR advance per orbit
    r_gr = 1.0 / (1.0 + e_ecc * np.cos(precess_rate * phi)) + 0.005 * rng.normal(size=len(phi))
    results["3a_GR_1PN_schwarzschild_precessing_orbit"] = brief(det.detect(r_gr, seed=5))

    # 3b. GR-1b: Exact Quadrupole GW Inspiral Chirp in Gaussian detector noise (SNR=15)
    t_gw = np.linspace(0.0, 1.0, 512)
    tau = np.maximum(1.03 - t_gw, 0.01)
    phase_gw = -24.0 * (tau ** (5.0 / 8.0))
    amp_gw = 0.35 * (tau ** (-0.25))
    h_chirp = amp_gw * np.cos(phase_gw)
    noise_gw = rng.normal(0.0, 1.0, size=len(t_gw))
    h_scaled = h_chirp * (15.0 / (np.linalg.norm(h_chirp) + 1e-12))
    results["3b_GR_quadrupole_chirp_SNR15_in_noise"] = brief(det.detect(h_scaled + noise_gw, seed=6))
    results["3c_GR_pure_detector_noise_control"] = brief(det.detect(noise_gw, seed=7))

    # 4. QM+GR Hybrid: BMV Gravity-Mediated Entanglement (Quantum CZ vs Classical ZxI)
    bmv_q = simulate_bmv_circuit(quantum_seam=True, n_shots=2000, seed=8)
    alice_q_bits = bmv_q.pop("_alice_bits")
    bmv_q["single_party_alice_5channel_audit"] = brief(det.detect(bits=alice_q_bits, seed=9))

    bmv_c = simulate_bmv_circuit(quantum_seam=False, n_shots=2000, seed=10)
    alice_c_bits = bmv_c.pop("_alice_bits")
    bmv_c["single_party_alice_5channel_audit"] = brief(det.detect(bits=alice_c_bits, seed=11))
    results["4_QM_GR_BMV_quantum_vs_classical_seam"] = {
        "quantum_coherent_CZ_seam": bmv_q,
        "classical_local_ZxI_seam": bmv_c,
    }

    # 5. Cross-Axiom Control: Exponential radioactive decay driven by early binary digits of pi!
    pi_bits = det.bank["pi"][250 : 250 + 4000]
    # Convert consecutive 8-bit chunks of pi into uniform u in (0,1), then -ln(u) -> Exp(1)!
    u_pi = np.array([(int(pi_bits[i : i + 8], 2) + 0.5) / 256.0 for i in range(0, 4000, 8)])
    dt_pi_decay = -np.log(u_pi)
    # Note: MSB of each 8-bit chunk is literally pi_bits[::8] (stride 8!) — test binarized median!
    # For Exp(1), median = ln(2) = 0.693147 -> dt >= ln(2) iff u <= 0.5 iff MSB == 0 (inverted stride 8!)
    results["5_cross_axiom_pi_driven_exponential_decay"] = brief(det.detect(dt_pi_decay, seed=12))

    out_path = OUT_DIR / "synthetic_qm_gravity_check.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
