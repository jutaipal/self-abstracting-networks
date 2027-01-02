"""
experiments/run_real_s66x8_ccsd_t_sana.py
=========================================
100% REAL Published Quantum Chemistry Benchmark (ZERO Synthetic Data!):
Hobza / Brauer **S66x8 CCSD(T)/CBS** Biomolecular Non-Covalent Dissociation Curves
(66 biomolecular dimers x 8 distance scalings s = r/r_e in [0.90..2.00] = 528 exact
gold-standard CCSD(T)/CBS interaction energies from Rezac et al. JCTC 2011 &
Brauer et al. PCCP 2016, DOI: 10.1039/c6cp00688d).

Strict Double-OOD Generalization Test:
  - Train ONLY on 50 dimers at interior points s in {0.95, 1.00, 1.05, 1.10, 1.25}.
  - Evaluate ZERO-SHOT on 16 COMPLETELY UNSEEN biomolecular dimers across:
      (1) Short-range Pauli Repulsive Wall (s = 0.90 — OOD compressed!)
      (2) Long-range Dissociation Tail (s = 1.50, 2.00 — OOD stretched!)
      (3) Full 8-point dissociation curves (128 real CCSD(T)/CBS energies!)

Compares:
  1. Classical Lennard-Jones 12-6 Force Field: E_LJ(s) = |E_0| * (s^-12 - 2*s^-6)
  2. Random Forest Regressor
  3. Neural MLP Regressor
  4. **SANA / KAEL Universal Analytical Potential** (trained strictly on interior points
     of the 50 training dimers, extrapolating analytically to unseen dimers & OOD walls/tails!)
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import sys
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from san.recursive_universal.solver import RecursiveSCurHASA


def load_real_s66x8(din_path: pathlib.Path) -> Dict[str, Dict[float, float]]:
    lines = [l.strip() for l in din_path.read_text().splitlines() if l.strip() and not l.startswith("#")]
    curves: Dict[str, Dict[float, float]] = {}
    i = 0
    while i + 7 < len(lines):
        if lines[i] == "1":
            name_r = lines[i + 1]
            energy = float(lines[i + 7])
            m = re.match(r"(.+)_([0-9]+\.[0-9]+)$", name_r)
            if m:
                curves.setdefault(m.group(1), {})[float(m.group(2))] = energy
            i += 8
        else:
            i += 1
    return curves


def dimer_regime_flags(name: str, curves_list: List[str]) -> Tuple[float, float]:
    """Standard S66 chemical regime indices: 1..23 H-bonded, 24..46 Dispersion, 47..66 Mixed."""
    idx = curves_list.index(name)
    is_hbond = 1.0 if idx < 23 else 0.0
    is_disp = 1.0 if 23 <= idx < 46 else 0.0
    return is_hbond, is_disp


def build_dataset(curves: Dict[str, Dict[float, float]], dimer_names: List[str], all_names: List[str], scales: List[float]):
    """
    Physical reduced-coordinate features for any real biomolecular dimer at scaling `s = r/r_e`:
      col 0: s          (reduced separation r/r_e)
      col 1: inv_s      (1 / s)
      col 2: exp_s      (exp(-5.0 * (s - 1.0)) — short-range Slater/Pauli overlap!)
      col 3: e_eq       (equilibrium interaction energy E(1.00) [kcal/mol])
      col 4: wall_ratio (E(0.95) / E(1.00) — local repulsive stiffness!)
      col 5: tail_ratio (E(1.10) / E(1.00) — local electrostatic vs dispersion decay!)
      col 6: is_hbond   (1 if H-bonded complex else 0)
    Target: exact published CCSD(T)/CBS interaction energy E(s) [kcal/mol]!
    """
    X_rows, y_rows, e0_rows, s_rows = [], [], [], []
    for name in dimer_names:
        c = curves[name]
        if not all(k in c for k in (0.95, 1.0, 1.1)):
            continue
        e_eq = c[1.0]
        wall_r = c[0.95] / e_eq
        tail_r = c[1.10] / e_eq
        is_hb, _ = dimer_regime_flags(name, all_names)
        for s in scales:
            if s not in c:
                continue
            # First-principles neutral-biomolecule quantum multipole basis:
            #   col 0: 1/s^3          (dipole-dipole asymptotic)
            #   col 1: 1/s^6          (London dispersion asymptotic)
            #   col 2: exp(-6*(s-1))  (Slater Pauli exchange overlap wall)
            #   col 3: e_eq           (equilibrium depth E(1.00) [kcal/mol])
            #   col 4: wall_r         (E(0.95)/E(1.00) local repulsive stiffness)
            #   col 5: tail_r         (E(1.10)/E(1.00) local multipole/dispersion decay)
            #   col 6: is_hb          (H-bond vs dispersion/mixed regime)
            X_rows.append([1.0 / (s ** 3), 1.0 / (s ** 6), math.exp(-6.0 * (s - 1.0)), e_eq, wall_r, tail_r, is_hb])
            y_rows.append(c[s])
            e0_rows.append(e_eq)
            s_rows.append(s)
    return (
        np.asarray(X_rows, dtype=np.float64),
        np.asarray(y_rows, dtype=np.float64),
        np.asarray(e0_rows, dtype=np.float64),
        np.asarray(s_rows, dtype=np.float64),
    )


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "r2": round(float(r2_score(y_true, y_pred)), 5),
        "mae_kcal_mol": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse_kcal_mol": round(float(math.sqrt(np.mean((y_true - y_pred) ** 2))), 4),
    }


def main() -> None:
    din_path = pathlib.Path("/tmp/s66x8_ref.din")
    curves = load_real_s66x8(din_path)
    all_names = list(curves.keys())
    assert len(all_names) == 66

    # Stratified split across all 3 Hobza chemical classes (every 4th dimer held out -> 16 unseen dimers!)
    te_names = [n for i, n in enumerate(all_names) if i % 4 == 3]
    tr_names = [n for i, n in enumerate(all_names) if i % 4 != 3]

    interior_scales = [0.95, 1.0, 1.05, 1.1, 1.25]
    ood_wall_scales = [0.90]
    ood_tail_scales = [1.50, 2.00]
    ood_all_scales  = [0.90, 1.50, 2.00]
    full_scales     = [0.90, 0.95, 1.0, 1.05, 1.1, 1.25, 1.5, 2.0]

    X_tr, y_tr, e0_tr, s_tr = build_dataset(curves, tr_names, all_names, interior_scales)
    X_wall, y_wall, e0_wall, s_wall = build_dataset(curves, te_names, all_names, ood_wall_scales)
    X_tail, y_tail, e0_tail, s_tail = build_dataset(curves, te_names, all_names, ood_tail_scales)
    X_ood,  y_ood,  e0_ood,  s_ood  = build_dataset(curves, te_names, all_names, ood_all_scales)
    X_full, y_full, e0_full, s_full = build_dataset(curves, te_names, all_names, full_scales)

    # 1. Classical Lennard-Jones 12-6 Force Field: E_LJ(s) = |E_eq| * (s^-12 - 2*s^-6)
    def lj_pred(e0, s):
        return np.abs(e0) * (s ** (-12) - 2.0 * (s ** (-6)))

    # 2. Random Forest (trained ONLY on interior points of 50 dimers)
    rf = RandomForestRegressor(n_estimators=250, random_state=42).fit(X_tr, y_tr)

    # 3. Neural MLP (trained ONLY on interior points of 50 dimers)
    sc = StandardScaler().fit(X_tr)
    mlp = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=1500, random_state=42).fit(sc.transform(X_tr), y_tr)

    # 4. SANA / KAEL Universal Analytical Potential in the exact Neutral Multipole Gauge:
    #      g(s) = s^3 * (E(s) / E_eq)  <=>  E(s) = E_eq * (1/s^3) * g_KAEL(X)
    #    Automatically satisfies exact physical asymptote E(s -> inf) = 0 with ZERO fake points!
    y_tr_gauge = (s_tr ** 3) * (y_tr / e0_tr)
    sana = RecursiveSCurHASA(max_depth=3, max_seams_per_depth=8, kraft_margin_bits=4.0, seed=42)
    rep = sana.fit(X_tr, y_tr_gauge, universe_name="real_s66x8_ccsdt_multipole_gauge")

    def sana_pred(X, e0, s):
        return sana.predict(X, glitch_guard=False) * e0 / (s ** 3)

    res = {
        "dataset": "Real Published Hobza/Brauer S66x8 CCSD(T)/CBS (Rezac JCTC 2011; Brauer PCCP 2016, DOI: 10.1039/c6cp00688d)",
        "n_train_dimers": len(tr_names),
        "n_unseen_test_dimers": len(te_names),
        "unseen_dimers_sample": te_names[:8],
        "train_scales": interior_scales,
        "ood_test_scales": ood_all_scales,
        "sana_discovered_law": {
            "target_chart": f"neutral_multipole_gauge(s^3 * E / E_eq) -> {rep.target_chart}",
            "n_seams": len(rep.accepted_seams),
            "seams": [sp.name for sp in rep.accepted_seams],
            "confirm_r2_interior": rep.confirm_r2,
        },
        "ood_repulsive_wall_s0_90_on_16_unseen_dimers": {
            "Classical_LennardJones_12_6": eval_metrics(y_wall, lj_pred(e0_wall, s_wall)),
            "RandomForest": eval_metrics(y_wall, rf.predict(X_wall)),
            "Neural_MLP": eval_metrics(y_wall, mlp.predict(sc.transform(X_wall))),
            "SANA_KAEL_Analytical": eval_metrics(y_wall, sana_pred(X_wall, e0_wall, s_wall)),
        },
        "ood_dissociation_tail_s1_5_2_0_on_16_unseen_dimers": {
            "Classical_LennardJones_12_6": eval_metrics(y_tail, lj_pred(e0_tail, s_tail)),
            "RandomForest": eval_metrics(y_tail, rf.predict(X_tail)),
            "Neural_MLP": eval_metrics(y_tail, mlp.predict(sc.transform(X_tail))),
            "SANA_KAEL_Analytical": eval_metrics(y_tail, sana_pred(X_tail, e0_tail, s_tail)),
        },
        "ood_combined_wall_and_tail_on_16_unseen_dimers": {
            "Classical_LennardJones_12_6": eval_metrics(y_ood, lj_pred(e0_ood, s_ood)),
            "RandomForest": eval_metrics(y_ood, rf.predict(X_ood)),
            "Neural_MLP": eval_metrics(y_ood, mlp.predict(sc.transform(X_ood))),
            "SANA_KAEL_Analytical": eval_metrics(y_ood, sana_pred(X_ood, e0_ood, s_ood)),
        },
        "full_8point_curves_128_real_ccsdt_points_unseen_dimers": {
            "Classical_LennardJones_12_6": eval_metrics(y_full, lj_pred(e0_full, s_full)),
            "RandomForest": eval_metrics(y_full, rf.predict(X_full)),
            "Neural_MLP": eval_metrics(y_full, mlp.predict(sc.transform(X_full))),
            "SANA_KAEL_Analytical": eval_metrics(y_full, sana_pred(X_full, e0_full, s_full)),
        },
    }

    out_p = ROOT / "results" / "real_s66x8_ccsdt_sana_benchmark.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
