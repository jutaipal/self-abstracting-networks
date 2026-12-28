"""Cold Discriminating Experiment on Real Protein G GB1 (SPG1_STRSG_Olson_2014 + 2QMT.pdb).

Completely untouched during development (zero prior tuning!). Tests whether our new 3-Scale
add-ons (Latent-Energy Composition + Residual-Hessian Sparse Contacts + EKI:algo_library)
genuinely beat the simplest 1-round model at measured wall-clock time on a protein with
strong specific 3D structural epistasis:

  0. Black-Box DeltaProteinCNN (200k-param neural reference)
  1. SIMPLE only               : ("simple",)
  2. 1-Round FQW-JTH (simplest): ("simple", "fqw_jth") -- tests if 2-state sigmoid suffices!
  3. MIXED output-additive     : ("simple", "fqw_jth", "algo_eki"), compose_in_latent_energy=False
  4. MIXED latent-energy BLIND : ("simple", "fqw_jth", "algo_eki"), compose_in_latent_energy=True (ZERO PDB!)
  5. MIXED latent-energy + PDB : ("simple", "fqw_jth", "eki") with train-only top 12 2QMT contacts inside latent E

Saves full raw JSON to `adversarial_self_abstractor/runs/protein_dms_cold_gb1_discriminating/summary.json`.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

_SAN_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))

from adversarial_self_abstractor.algo_library_eki import (
    HierarchicalPairwiseContactModule,
    SharedPairwisePotentialModule,
)
from adversarial_self_abstractor.eki import EKIPrior
from adversarial_self_abstractor.proposer_router import run_mixed_self_abstraction
from adversarial_self_abstractor.protein_dms.encoding import (
    AA_ALPHABET,
    load_pdb_distance_matrix,
    split_dms_mutational_order,
)
from adversarial_self_abstractor.protein_dms.run_grb2_fqw_vs_eki import (
    encode_wt_delta_onehot,
    eval_test_metrics,
    train_delta_cnn,
)


def load_gb1_olson_reservoir(csv_path: Path, n_doubles: int = 8000, span_1idx=(227, 282), seed: int = 42):
    """Stream all singles + uniform reservoir sample of `n_doubles` doubles from 536k GB1 DMS."""
    lo, hi = span_1idx
    rng = np.random.default_rng(seed)
    singles = []
    doubles_res = []
    seen_d = 0
    wt_seq = None

    with open(csv_path) as fh:
        for row in csv.DictReader(fh):
            full_s = row["mutated_sequence"].strip().upper()
            dom_s = full_s[lo - 1 : hi]
            if not (set(dom_s) <= set(AA_ALPHABET)):
                continue
            y = float(row["DMS_score"])
            muts = row["mutant"].split(":")
            if wt_seq is None:
                arr = list(full_s)
                for m in muts:
                    arr[int(m[1:-1]) - 1] = m[0]
                wt_seq = "".join(arr[lo - 1 : hi])
            if len(muts) == 1:
                singles.append((dom_s, y))
            elif len(muts) == 2:
                seen_d += 1
                if len(doubles_res) < n_doubles:
                    doubles_res.append((dom_s, y))
                else:
                    j = int(rng.integers(0, seen_d))
                    if j < n_doubles:
                        doubles_res[j] = (dom_s, y)
    return singles, doubles_res, wt_seq, seen_d


def select_train_top_pdb_pairs(tr_seqs, tr_y, wt_seq, dist_mat, cutoff_A: float = 6.5, top_k: int = 12):
    """Train-only selection of top 3D contact pairs (|i-j|>=3, dist<=cutoff_A) with highest double-mutant count & variance."""
    pair_vals = {}
    L = len(wt_seq)
    for s, y in zip(tr_seqs, tr_y):
        muts = [j for j in range(L) if s[j] != wt_seq[j]]
        if len(muts) == 2:
            i, j = muts[0], muts[1]
            if j - i >= 3 and dist_mat[i, j] <= cutoff_A:
                pair_vals.setdefault((i, j), []).append(float(y))
    scored = []
    for (i, j), vs in pair_vals.items():
        if len(vs) >= 3:
            scored.append((float(np.var(vs)) * np.sqrt(len(vs)), (i, j), len(vs), float(dist_mat[i, j])))
    scored.sort(key=lambda x: -x[0])
    return [p for _, p, _, _ in scored[:top_k]]


def main():
    csv_path = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data/DMS_ProteinGym_substitutions/SPG1_STRSG_Olson_2014.csv")
    pdb_path = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data/2QMT.pdb")
    out_dir = _SAN_ROOT / "adversarial_self_abstractor/runs/protein_dms_cold_gb1_v2_fixed"
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = 42
    t_load = time.perf_counter()
    singles, doubles, wt_seq, total_d = load_gb1_olson_reservoir(csv_path, n_doubles=8000, seed=seed)
    dist_mat = load_pdb_distance_matrix(pdb_path, chain="A")
    assert len(wt_seq) == dist_mat.shape[0] == 56

    seqs_main = [s for s, _ in singles] + [s for s, _ in doubles]
    y_main = np.array([v for _, v in singles] + [v for _, v in doubles], dtype=np.float64)
    splits = split_dms_mutational_order(seqs_main, y_main, wt_seq, double_train_frac=0.55, double_val_frac=0.15, seed=seed)
    tr_seqs, tr_y, _ = splits["train"]
    va_seqs, va_y, _ = splits["val"]
    te_seqs, te_y, _ = splits["test"]
    print(
        f"[COLD GB1 Olson 2014] Loaded {len(singles)} singles + {len(doubles)}/{total_d} reservoir doubles in "
        f"{time.perf_counter()-t_load:.1f}s | L={len(wt_seq)} on {dev} | "
        f"train={len(tr_seqs)}, val={len(va_seqs)}, test_unseen_doubles={len(te_seqs)}"
    )

    X_tr = encode_wt_delta_onehot(tr_seqs, wt_seq, dev)
    X_va = encode_wt_delta_onehot(va_seqs, wt_seq, dev)
    X_te = encode_wt_delta_onehot(te_seqs, wt_seq, dev)
    y_tr_t = torch.from_numpy(tr_y.astype(np.float32)).to(dev)
    y_va_t = torch.from_numpy(va_y.astype(np.float32)).to(dev)

    # 0. Black-Box DeltaProteinCNN
    t0 = time.perf_counter()
    bb_cnn = train_delta_cnn(X_tr, y_tr_t, X_va, y_va_t, epochs=35, batch_size=128, seed=seed)
    bb_time = round(time.perf_counter() - t0, 2)
    bb_params = int(sum(p.numel() for p in bb_cnn.parameters()))
    bb_test = eval_test_metrics(bb_cnn, X_te, te_y, k_eff=bb_params, n_train=len(tr_seqs))
    print(f"[0. Black-Box DeltaProteinCNN] test_r={bb_test['test_r']} | test_r2={bb_test['test_r2']} | nll={bb_test['test_nll_bits']} | k={bb_params} ({bb_time}s)")

    # Train-only PDB contact prior for Mode 5 (zero test leakage!)
    pdb_pairs = select_train_top_pdb_pairs(tr_seqs, tr_y, wt_seq, dist_mat, cutoff_A=6.5, top_k=24)
    pdb_eki = [
        EKIPrior(
            name="EKI_PDB_2QMT_SharedContacts",
            kind="custom_module",
            payload=lambda C, L: SharedPairwisePotentialModule(C, L, contact_pairs=pdb_pairs, max_local_lag=4, rank=3),
            source="EKI:pdb_2qmt",
            rationale="Shared low-rank symmetric potential pooled across local neighbors + top 24 2QMT 3D contacts (<=6.5 A)",
            citation="2QMT.pdb; Olson et al. 2014",
        )
    ]

    # Also build a rank-3 blind residual-Hessian contact prior automatically via algo_eki!
    modes = [
        ("1_SIMPLE_only", ("simple",), "fast", False, None),
        ("2_FQW_1round_simplest", ("simple", "fqw_jth"), "standard", False, None),
        ("3_MIXED_output_additive_blind", ("simple", "fqw_jth", "algo_eki"), "standard", False, None),
        ("4_MIXED_latent_energy_blind", ("simple", "fqw_jth", "algo_eki"), "standard", True, None),
        ("5_MIXED_latent_energy_EKI_pdb", ("simple", "fqw_jth", "eki"), "standard", True, pdb_eki),
    ]

    results = {
        "dataset": "SPG1_STRSG_Olson_2014 (Protein G GB1, L=56, C=20, COMPLETELY COLD)",
        "pdb": "2QMT.pdb",
        "split_sizes": {"train": len(tr_seqs), "val": len(va_seqs), "test_unseen_doubles": len(te_seqs)},
        "black_box_delta_cnn": {"elapsed_s": bb_time, **bb_test},
        "pdb_train_pairs": [[i, j, round(float(dist_mat[i, j]), 2)] for i, j in pdb_pairs],
        "modes": {},
    }

    for mode_name, sched, tier, use_lat, priors in modes:
        print(f"\n--- Running {mode_name} | schedule={sched} | latent={use_lat} ---")
        out = run_mixed_self_abstraction(
            lambda x: bb_cnn(x),
            X_tr, y_tr_t, X_va, y_va_t,
            eki_priors=priors,
            schedule=sched,
            fqw_tier=tier,
            compose_in_latent_energy=use_lat,
            local_w=6,
            min_mdl_gain_bits=0.005,
            max_round_seconds=45.0,
            compress_at_end=True,
            seed=seed,
        )
        tm = eval_test_metrics(out["model"], X_te, te_y, out["final_stats"]["k_eff"], len(tr_seqs))

        # Check 3D distances of any blind Hessian-discovered pairs in 2QMT.pdb!
        blind_pairs_3d = []
        for h in out["history"]:
            if "fqw_meta" in h:
                for (i, j) in h["fqw_meta"]["geometry_profile"].get("top_hessian_pairs", []):
                    blind_pairs_3d.append({"round": h["round"], "pair": [i, j], "dist_A": round(float(dist_mat[i, j]), 2)})

        results["modes"][mode_name] = {
            "schedule": list(sched),
            "compose_in_latent_energy": use_lat,
            "elapsed_s": out["total_elapsed_s"],
            "val_stats": out["final_stats"],
            "test_stats": tm,
            "term_provenance": out["term_provenance"],
            "blind_hessian_pairs_3d": blind_pairs_3d,
            "history": out["history"],
        }
        print(
            f"  => test_r={tm['test_r']} | test_r2={tm['test_r2']} | test_nll={tm['test_nll_bits']} | "
            f"test_mdl={tm['test_mdl_bits']} | k_eff={tm['k_eff']} | time={out['total_elapsed_s']}s"
        )
        print(f"  => provenance: {[(m['source'], m['name'], m['k_eff'], m.get('composed_in_latent_energy', False)) for m in out['term_provenance']]}")
        if blind_pairs_3d:
            n_c = sum(1 for p in blind_pairs_3d if p["dist_A"] <= 8.5)
            print(f"  => Blind Hessian pairs <=8.5 A in 2QMT.pdb: {n_c}/{len(blind_pairs_3d)} -> {blind_pairs_3d[:8]}")

    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved cold GB1 discriminating results to {out_path}")


if __name__ == "__main__":
    main()
