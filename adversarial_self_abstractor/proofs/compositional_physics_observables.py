#!/usr/bin/env python3
"""
compositional_physics_observables.py
====================================
Quantitative physical-scale verification and empirical discrimination ledger
accompanying the Lean 4 Compositional Physics Closure trilogy:

  1. StepwiseTimeEvolutionTheory.lean      (a19c26d8)
  2. InformationWindConservationTheory.lean (da67aa8c)
  3. CompositionalPhysicsClosureTheory.lean

Computes exact real-world physical scales (CODATA 2022 SI constants) for the
three decisive empirical observables that separate:
  - Fork A (Quantum coherent composition) vs. Fork B (Classical hidden-state),
  - Quantum-coherent QM-Gravity seam vs. Classical/collapsed gravity seam,
  - Pairwise Born-rule composition vs. F56 3-way hypergraph terms,
  - Radioactive-decay Landauer information wind vs. de Sitter horizon capacity.

Run: python3 adversarial_self_abstractor/proofs/compositional_physics_observables.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

# Exact CODATA 2022 / SI physical constants
HBAR = 1.054571817e-34       # J*s
G_NEWTON = 6.67430e-11       # m^3 kg^-1 s^-2
K_BOLTZMANN = 1.380649e-23   # J/K (exact SI)
C_LIGHT = 299792458.0        # m/s (exact SI)
L_PLANCK = math.sqrt(HBAR * G_NEWTON / (C_LIGHT ** 3))
T_CMB = 2.7255               # K (cosmic microwave background radiation sink)
T_ROOM = 300.0               # K (room-temperature laboratory detector)
H0_SI = 67.4e3 / 3.085677581491367e22  # s^-1 (Planck 2018 Hubble constant)
OMEGA_LAMBDA = 0.685         # Dark energy fraction


def compute_bmv_observables() -> dict:
    """
    Bose-Marletto-Vedral (BMV) tabletop gravity-mediated entanglement witness.
    Two micro-diamonds of mass m in spatial superposition, closest branch
    separation d, free-fall interaction time tau:
      Delta_phi = G * m^2 * tau / (hbar * d)
    Maximal Bell/CHSH witness achievable on the resulting bipartite state:
      S_Q(Delta_phi) = 2 * sqrt(1 + sin^2(Delta_phi / 2))
    Classical / non-entangling gravity seam bound:
      S_C <= 2.0  (det2C = 0 identically)
    """
    m = 1.0e-14        # kg (~10^-14 kg micro-diamond, radius ~0.9 um)
    d = 200.0e-6       # m (200 um closest branch separation, beats Casimir)
    tau = 2.5          # s (free-fall flight time)

    delta_phi = (G_NEWTON * m * m * tau) / (HBAR * d)
    # Concurrence of |++> -> (|00> + |01> + |10> + e^{i*delta_phi}|11>)/2
    concurrence = abs(math.sin(delta_phi / 2.0))
    chsh_quantum = 2.0 * math.sqrt(1.0 + concurrence ** 2)
    chsh_classical_max = 2.0

    # Time needed for exact CZ phase (Delta_phi = pi, maximal Bell state!)
    tau_exact_cz = (math.pi * HBAR * d) / (G_NEWTON * m * m)

    return {
        "mass_kg": m,
        "closest_separation_m": d,
        "flight_time_s": tau,
        "gravitational_entanglement_phase_rad": delta_phi,
        "concurrence": concurrence,
        "chsh_quantum_seam": chsh_quantum,
        "chsh_classical_seam_bound": chsh_classical_max,
        "violates_bell_bound": chsh_quantum > chsh_classical_max,
        "exact_cz_pi_flight_time_s": tau_exact_cz,
    }


def compute_stepwise_leggett_garg() -> dict:
    """
    Exact Leggett-Garg K3 and middle-measurement disturbance Delta comparing:
      - Fork A: exact Z[i] sqrt(NOT) gate U = (1/2)[[1+i, 1-i], [1-i, 1+i]]
      - Fork B: 4-state classical reversible cycle4 (non-invasive readout)
    """
    # Fork A: apply U once -> P(flip) = 0.5; twice uninterrupted -> P(flip) = 1.0
    # Twice with middle measurement -> P(flip) = 0.5
    p_s2_uninterrupted_A = 1.0
    p_s2_measured_A = 0.5
    delta_A = p_s2_uninterrupted_A - p_s2_measured_A

    # Fork B (cycle4, read4 = x >= 2):
    # From x=0 or x=1 (both read4=false), 2 steps ALWAYS flips to true (100%),
    # and reading read4 in the middle does not disturb x!
    p_s2_uninterrupted_B = 1.0
    p_s2_measured_B = 1.0
    delta_B = p_s2_uninterrupted_B - p_s2_measured_B

    # Standard optimal Leggett-Garg K3 = C12 + C23 - C13 for 3 equal steps
    # of rotation angle theta = pi/3 (cos(pi/3) = 0.5, cos(2pi/3) = -0.5):
    theta = math.pi / 3.0
    k3_fork_A = math.cos(theta) + math.cos(theta) - math.cos(2.0 * theta)
    k3_fork_B_bound = 1.0

    return {
        "middle_measurement_drop_fork_A": delta_A,
        "middle_measurement_drop_fork_B": delta_B,
        "leggett_garg_K3_fork_A": k3_fork_A,
        "leggett_garg_K3_fork_B_bound": k3_fork_B_bound,
        "violates_leggett_garg": k3_fork_A > k3_fork_B_bound,
    }


def compute_radioactive_information_wind() -> dict:
    """
    Exact information-wind accounting for a single C-14 decay timestamp
    (half-life 5730 yr) recorded at 1-nanosecond Geiger resolution,
    Landauer outflow heat, and comparison with the de Sitter cosmic horizon
    bit capacity S_dS = A_dS / (4 * l_P^2 * ln 2).
    """
    half_life_s = 5730.0 * 365.25 * 86400.0
    lam = math.log(2.0) / half_life_s
    dt_resolution_s = 1.0e-9  # 1 ns detector clock resolution

    # Differential entropy of Exp(lam) quantized at resolution dt:
    # H_bits = log2(e / (lam * dt))
    timestamp_bits = math.log2(math.e / (lam * dt_resolution_s))

    # Landauer minimum heat dumped to sink per erased decay record:
    e_landauer_room_J = timestamp_bits * K_BOLTZMANN * T_ROOM * math.log(2.0)
    e_landauer_cmb_J = timestamp_bits * K_BOLTZMANN * T_CMB * math.log(2.0)

    # Cosmic de Sitter horizon radius R_dS = c / (H0 * sqrt(Omega_Lambda))
    r_ds = C_LIGHT / (H0_SI * math.sqrt(OMEGA_LAMBDA))
    area_ds = 4.0 * math.pi * (r_ds ** 2)
    s_ds_nats = area_ds / (4.0 * (L_PLANCK ** 2))
    s_ds_bits = s_ds_nats / math.log(2.0)

    return {
        "c14_half_life_s": half_life_s,
        "detector_resolution_s": dt_resolution_s,
        "timestamp_bits_per_decay": timestamp_bits,
        "landauer_outflow_300K_J": e_landauer_room_J,
        "landauer_outflow_CMB_J": e_landauer_cmb_J,
        "de_sitter_horizon_radius_m": r_ds,
        "de_sitter_capacity_bits": s_ds_bits,
        "log10_de_sitter_capacity_bits": math.log10(s_ds_bits),
        "max_independent_c14_timestamps_before_cosmic_saturation": s_ds_bits / timestamp_bits,
    }


def compute_sorkin_triple_slit_check() -> dict:
    """
    Verify Born-rule I3 = 0 identically across complex amplitudes vs. an F56
    3-way hypergraph perturbation delta.
    """
    a, b, c = 1.0 + 0.5j, -0.7 + 1.2j, 0.3 - 0.9j

    def p_born(z: complex) -> float:
        return (z.real ** 2) + (z.imag ** 2)

    i3_born = (
        p_born(a + b + c)
        - p_born(a + b) - p_born(a + c) - p_born(b + c)
        + p_born(a) + p_born(b) + p_born(c) - p_born(0j)
    )
    i2_scale = p_born(a + b) - p_born(a) - p_born(b)

    # Synthetic F56 3-way hyperedge term delta = 1e-4 * Re(a*b*c)
    delta_f56 = 1.0e-4 * (a * b * c).real
    i3_with_f56 = i3_born + delta_f56

    return {
        "i3_born_exact_complex": i3_born,
        "i2_reference": i2_scale,
        "i3_over_i2_born": abs(i3_born) / abs(i2_scale),
        "i3_with_f56_hyperedge": i3_with_f56,
        "lab_upper_bound_sinha_et_al": 1.0e-5,
    }


def main() -> None:
    report = {
        "1_bmv_gravity_seam": compute_bmv_observables(),
        "2_stepwise_leggett_garg": compute_stepwise_leggett_garg(),
        "3_radioactive_information_wind": compute_radioactive_information_wind(),
        "4_sorkin_triple_slit_f56": compute_sorkin_triple_slit_check(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
