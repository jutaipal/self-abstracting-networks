#!/usr/bin/env python3
"""
Cross-Universe Stress Benchmark for `RecursiveSCurHASA` (branch `recursive-sc-urhasa`).

Feeds ONE single unmodified `RecursiveSCurHASA` instance sequentially across
5 distinct universes (physics, dual-wave, biological sign-flip, REAL Tsuboyama
MegaScale protein folding stability, and a pure shuffled-null control), then
runs `meta_sleep()` (SAN on SAN!) to compress its own cross-universe rule log.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from san.recursive_universal import RecursiveSCurHASA

OUT_PATH = Path(__file__).resolve().parent / "recursive_universal_benchmark_results.json"


def load_real_megascale_sample(n_max: int = 8000) -> tuple[np.ndarray, np.ndarray]:
    """Load real Tsuboyama MegaScale variants with minimal biophysical descriptors."""
    data_dir = Path("/home/agy/.gemini/antigravity-cli/scratch/protein_stability_data")
    df = pd.read_parquet(data_dir / "megascale_test0.parquet")
    pdb_dir = data_dir / "megascale_pdbs"
    pdb_files = {p.name: p for p in pdb_dir.rglob("*.pdb")}
    pdb_files.update({p.stem: p for p in pdb_dir.rglob("*.pdb")})

    kd = {
        "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
        "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
        "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
    }
    vol = {
        "G": 60, "A": 88, "S": 89, "C": 108, "D": 111, "P": 112, "N": 114,
        "T": 116, "E": 138, "V": 140, "Q": 143, "H": 153, "M": 162, "I": 166,
        "L": 166, "K": 168, "R": 173, "F": 189, "Y": 193, "W": 227,
    }

    # Parse 8A C-alpha contacts for first 15 domains
    X_rows, y_rows = [], []
    for wt_name, sub in list(df.groupby("WT_name"))[:15]:
        p = pdb_files.get(wt_name) or pdb_files.get(wt_name.replace(".pdb", ""))
        if p is None:
            continue
        coords, seen = [], set()
        with open(p) as f:
            for ln in f:
                if ln.startswith("ATOM  ") and ln[12:16].strip() == "CA":
                    rs = int(ln[22:26].strip())
                    if rs in seen:
                        continue
                    seen.add(rs)
                    coords.append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
        if not coords:
            continue
        arr = np.array(coords)
        dmat = np.linalg.norm(arr[:, None, :] - arr[None, :, :], axis=-1)
        c8 = np.sum((dmat <= 8.0) & (dmat > 0.1), axis=1)
        for rec in sub[["mut_type", "ddG_ML"]].itertuples(index=False):
            m = str(rec.mut_type)
            if len(m) < 3 or ":" in m or not np.isfinite(rec.ddG_ML):
                continue
            try:
                pos = int(m[1:-1])
            except ValueError:
                continue
            if not (1 <= pos <= len(c8)):
                continue
            w_aa, m_aa = m[0], m[-1]
            # 6 compact physical axes: wt_hydro, d_hydro, wt_vol, d_vol, burial_8A, is_pro_gly
            X_rows.append([
                kd.get(w_aa, 0.0),
                kd.get(m_aa, 0.0) - kd.get(w_aa, 0.0),
                vol.get(w_aa, 130) / 100.0,
                (vol.get(m_aa, 130) - vol.get(w_aa, 130)) / 100.0,
                float(c8[pos - 1]),
                1.0 if (m_aa in ("P", "G") or w_aa in ("P", "G")) else 0.0,
            ])
            y_rows.append(float(rec.ddG_ML))
            if len(X_rows) >= n_max:
                break
        if len(X_rows) >= n_max:
            break
    return np.array(X_rows, dtype=np.float64), np.array(y_rows, dtype=np.float64)


def main() -> None:
    solver = RecursiveSCurHASA(seed=42)
    rng = np.random.default_rng(42)
    reports = []

    # Universe 1: Physics Depth-3 Nested Hierarchy
    X1 = rng.choice([-1.0, 1.0], size=(1200, 6))
    z0, z1 = X1[:, 0] * X1[:, 1], X1[:, 2] * X1[:, 3]
    y1 = 0.8 * z0 + 0.7 * z1 + 1.3 * (z0 * z1) + rng.normal(0, 0.25, 1200)
    reports.append(solver.fit(X1, y1, "U1_physics_depth3_nested"))

    # Universe 2: Dual-Basis Kaleidoscope Wave (F57)
    X2 = rng.normal(0, 1, size=(800, 5))
    y2 = 1.8 * np.cos(2.0 * np.pi * 1.15 * X2[:, 0]) + 0.7 * X2[:, 1] + rng.normal(0, 0.2, 800)
    reports.append(solver.fit(X2, y2, "U2_dual_kaleidoscope_wave"))

    # Universe 3: Biological Downward Context Sign-Flip (F58c)
    X3 = rng.normal(0, 1, size=(800, 5))
    y3 = 1.7 * X3[:, 2] * np.where(X3[:, 0] >= 0, 1.0, -1.0) + rng.normal(0, 0.25, 800)
    reports.append(solver.fit(X3, y3, "U3_bio_context_sign_flip"))

    # Universe 4: REAL Tsuboyama MegaScale Protein Folding Stability (8,000 real variants!)
    X_bio, y_bio = load_real_megascale_sample(8000)
    rep_bio = solver.fit(X_bio, y_bio, "U4_real_megascale_proteins")
    reports.append(rep_bio)

    # Universe 5: Matched Shuffled-Null Control on REAL MegaScale (must accept 0 seams!)
    y_bio_shuf = rng.permutation(y_bio)
    rep_null = solver.fit(X_bio, y_bio_shuf, "U5_real_megascale_shuffled_null")
    reports.append(rep_null)

    # Primitive 5: Recursive Meta-Sleep (SAN on SAN!)
    sleep_rep = solver.meta_sleep()

    print("=== RECURSIVE SC + urH-ASA + H-ASA CROSS-UNIVERSE BENCHMARK ===")
    for r in reports:
        seams = [s.name for s in r.accepted_seams]
        print(
            f"  [{r.universe_name:32s}] depth={r.detected_depth} | R2={r.confirm_r2:+.4f} | "
            f"gain={r.mdl_gain_bits:+8.1f}b | dual={str(r.dual_basis_triggered):5s} | "
            f"pruned={r.braess_pruned_count} | seams={seams[:5]}"
        )

    print(
        f"\n=== PRIMITIVE 5: RECURSIVE META-SLEEP (SAN ON SAN) ===\n"
        f"  Passes={sleep_rep.passes_run} | Library MDL: {sleep_rep.before_library_bits:.1f}b -> "
        f"{sleep_rep.after_library_bits:.1f}b (collapsed {sleep_rep.bits_collapsed:+.1f}b) | "
        f"fixed_point={sleep_rep.fixed_point_reached}"
    )
    for inv in sleep_rep.unified_invariants:
        print(f"    Unified invariant: {inv}")

    with open(OUT_PATH, "w") as f:
        json.dump(
            {
                "universes": [
                    {
                        "name": r.universe_name,
                        "detected_depth": r.detected_depth,
                        "confirm_r2": r.confirm_r2,
                        "mdl_gain_bits": r.mdl_gain_bits,
                        "dual_basis_triggered": r.dual_basis_triggered,
                        "braess_pruned_count": r.braess_pruned_count,
                        "accepted_seams": [s.name for s in r.accepted_seams],
                    }
                    for r in reports
                ],
                "meta_sleep": {
                    "passes_run": sleep_rep.passes_run,
                    "before_library_bits": sleep_rep.before_library_bits,
                    "after_library_bits": sleep_rep.after_library_bits,
                    "bits_collapsed": sleep_rep.bits_collapsed,
                    "unified_invariants": sleep_rep.unified_invariants,
                },
            },
            f,
            indent=2,
        )
    print(f"\nSaved JSON -> {OUT_PATH}")


if __name__ == "__main__":
    main()
