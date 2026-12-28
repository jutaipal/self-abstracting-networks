"""Track 2A Real Combinatorial Protein Domain DMS: Human GRB2 C-SH3 (Faure et al. / ProteinGym + 2VWF.pdb).

Runs the full Portfolio -> Falsify -> Compose -> Whiten loop + 100% REAL-DATA Active DMS Design Cycle
(querying real experimental outcomes from held-out double mutants!) on the 56-aa human GRB2 C-SH3 domain.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

_SAN_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))

from adversarial_self_abstractor.models_e2e import pearson_r
from adversarial_self_abstractor.protein_dms.encoding import (
    AA_ALPHABET,
    load_pdb_distance_matrix,
    split_dms_mutational_order,
)
from adversarial_self_abstractor.protein_dms.loop import (
    advise_protein_dms_experiments,
    run_portfolio_and_whitening,
)
from adversarial_self_abstractor.protein_dms.models_e2e import predict_protein_nn


def load_grb2_sh3_domain(csv_path: Path, span_1idx=(159, 214)):
    """Extract exact 56-aa GRB2 C-SH3 domain sequences, scores, and WT sequence."""
    lo, hi = span_1idx
    singles, doubles = [], []
    wt_chars = None
    with open(csv_path) as fh:
        for row in csv.DictReader(fh):
            full_s = row["mutated_sequence"].strip().upper()
            dom_s = full_s[lo - 1 : hi]
            if not (set(dom_s) <= set(AA_ALPHABET)):
                continue
            y = float(row["DMS_score"])
            muts = row["mutant"].split(":")
            if wt_chars is None:
                arr = list(full_s)
                for m in muts:
                    arr[int(m[1:-1]) - 1] = m[0]
                wt_chars = "".join(arr[lo - 1 : hi])
            if len(muts) == 1:
                singles.append((dom_s, y))
            elif len(muts) == 2:
                doubles.append((dom_s, y))
    return singles, doubles, wt_chars


def _ligand_min_distances(pdb_path: Path, prot_chain: str = "A", lig_chain: str = "B") -> np.ndarray:
    """Compute per-residue minimum heavy-atom distance (A) from SH3 (chain A) to bound Gab2 peptide (chain B)."""
    prot_res = {}
    lig_xyz = []
    with open(pdb_path) as fh:
        for ln in fh:
            if not ln.startswith("ATOM  "):
                continue
            ch = ln[21].strip()
            atom = ln[12:16].strip()
            if atom.startswith("H"):
                continue
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
            if ch == prot_chain:
                prot_res.setdefault(ln[22:27].strip(), []).append(xyz)
            elif ch == lig_chain:
                lig_xyz.append(xyz)
    lig_arr = np.stack(lig_xyz, axis=0)
    dists = []
    for k in prot_res:
        p_arr = np.stack(prot_res[k], axis=0)
        d = np.sqrt(np.sum((p_arr[:, None, :] - lig_arr[None, :, :]) ** 2, axis=-1))
        dists.append(float(d.min()))
    return np.array(dists, dtype=np.float64)


def run_grb2_sh3_campaign(csv_path: Path, pdb_path: Path, out_dir: Path, n_doubles_main: int = 8000, seed: int = 42):
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()[:16]
    print(f"[Track 2A Real Protein DMS] GRB2-SH3 ({csv_path.name}, sha256={sha}) + {pdb_path.name} on {dev}")

    singles, doubles, wt_seq = load_grb2_sh3_domain(csv_path)
    dist_mat = load_pdb_distance_matrix(pdb_path, chain="A")
    assert len(wt_seq) == dist_mat.shape[0] == 56, f"Length mismatch: {len(wt_seq)} vs {dist_mat.shape}"
    print(f"Loaded GRB2-SH3 (L={len(wt_seq)}): {len(singles)} singles, {len(doubles)} doubles | WT={wt_seq}")

    # Uniformly subsample doubles for main benchmark; reserve a completely disjoint real experimental pool for Active Design!
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(doubles))
    main_d = [doubles[int(i)] for i in perm[:n_doubles_main]]
    pool_d = [doubles[int(i)] for i in perm[n_doubles_main : n_doubles_main + 6000]]

    seqs_main = [s for s, _ in singles] + [s for s, _ in main_d]
    y_main = np.array([v for _, v in singles] + [v for _, v in main_d], dtype=np.float64)
    splits = split_dms_mutational_order(seqs_main, y_main, wt_seq, double_train_frac=0.55, double_val_frac=0.15, seed=seed)
    print(
        f"Locked mutational-order splits: train={len(splits['train'][0])} "
        f"(singles={int((splits['train'][2]==1).sum())}, doubles={int((splits['train'][2]==2).sum())}), "
        f"val={len(splits['val'][0])}, test={len(splits['test'][0])} unseen doubles"
    )

    # 1. Full Portfolio -> Falsify -> Compose -> Whiten Loop
    res = run_portfolio_and_whitening(
        splits, wt_seq, dist_matrix=dist_mat,
        contact_cutoff_A=8.0, max_compose_rounds=3, pairs_per_round=8, seed=seed, device=dev,
    )
    top_couplings = [
        {
            "pair_0idx": list(p),
            "pair_grb2_1idx": [p[0] + 159, p[1] + 159],
            "norm": round(v, 3),
            "cb_dist_A": round(float(dist_mat[p[0], p[1]]), 2),
        }
        for (p, v) in res["top_learned_couplings"]
    ]
    print("\nTop learned 3D-contact pairwise couplings on real GRB2-SH3:")
    for c in top_couplings[:8]:
        print(f"  {c['pair_grb2_1idx']} (0-idx {c['pair_0idx']}): norm={c['norm']:.2f}, Cbeta_dist={c['cb_dist_A']} A")

    # Independent structural check (model NEVER saw chain B ligand!): compare learned |ddG_bind| vs 2VWF chain-B distance
    lig_dists = _ligand_min_distances(pdb_path, "A", "B")
    bind_sens_model = res["final_model"] if getattr(res["final_model"], "ddg_b", None) is not None else res["fitted_portfolio"]["H3_three_state_fold_bind"]
    bind_sens = bind_sens_model.site_binding_sensitivity()
    interface_mask = lig_dists <= 5.0
    bind_validation = {
        "model_source": bind_sens_model.name,
        "n_interface_residues_le5A": int(interface_mask.sum()),
        "mean_ddg_bind_interface": round(float(bind_sens[interface_mask].mean()), 4),
        "mean_ddg_bind_non_interface": round(float(bind_sens[~interface_mask].mean()), 4),
        "fold_enrichment_at_interface": round(float(bind_sens[interface_mask].mean() / max(bind_sens[~interface_mask].mean(), 1e-6)), 2),
        "corr_with_neg_ligand_dist": round(pearson_r(-lig_dists, bind_sens), 4),
        "top8_binding_sites_grb2_1idx": [
            {"pos_1idx": int(i + 159), "aa": wt_seq[int(i)], "ddg_bind_rms": round(float(bind_sens[i]), 3), "lig_dist_A": round(float(lig_dists[i]), 2)}
            for i in np.argsort(-bind_sens)[:8]
        ],
    }
    print(
        f"\n[Independent 2VWF Chain-B Ligand Validation ({bind_sens_model.name})] "
        f"interface (<=5A, n={bind_validation['n_interface_residues_le5A']}) mean |ddG_bind|={bind_validation['mean_ddg_bind_interface']:.3f} "
        f"vs non-interface {bind_validation['mean_ddg_bind_non_interface']:.3f} "
        f"({bind_validation['fold_enrichment_at_interface']}x enrichment, r={bind_validation['corr_with_neg_ligand_dist']:.3f})"
    )

    # 2. 100% REAL-DATA Active Protein DMS Design Cycle (singles + 400 doubles -> +600 real experimental doubles)
    print("\n[Real-Data Active DMS Design Cycle] Undersampled (singles + 400 doubles) -> +600 real measured doubles...")
    tr_s, tr_y, tr_ord = splits["train"]
    va_s, va_y, _ = splits["val"]
    te_s, te_y, _ = splits["test"]
    s1_idx = np.flatnonzero(tr_ord <= 1)
    d2_idx = np.flatnonzero(tr_ord == 2)[:400]
    u_idx = np.concatenate([s1_idx, d2_idx])
    u_tr_s = [tr_s[i] for i in u_idx]
    u_tr_y = tr_y[u_idx]
    u_splits = {"train": (u_tr_s, u_tr_y, tr_ord[u_idx]), "val": splits["val"], "test": splits["test"]}

    u_res = run_portfolio_and_whitening(
        u_splits, wt_seq, dist_matrix=dist_mat,
        contact_cutoff_A=8.0, max_compose_rounds=1, pairs_per_round=6, seed=seed + 50, device=dev,
    )
    base_bio_r = pearson_r(te_y, u_res["final_model"].predict(te_s))
    base_bb1_r = pearson_r(te_y, predict_protein_nn(u_res["f_bb1"], te_s, device=dev))
    base_bb2_r = pearson_r(te_y, predict_protein_nn(u_res["f_bb2"], te_s, device=dev))

    # Map pool sequences -> true experimental DMS_score
    pool_map = {s: v for s, v in pool_d}
    existing_all = set(u_tr_s) | set(va_s) | set(te_s)
    pool_seqs = [s for s in pool_map if s not in existing_all]
    advice = advise_protein_dms_experiments(
        u_res["final_model"], u_res["fitted_portfolio"], u_res["f_bb1"], u_res["f_bb2"],
        wt_seq, existing_all, dist_matrix=dist_mat, candidate_pool=pool_seqs, seed=17, device=dev,
    )
    designed_600 = advice["designed_sequences"][:600]
    rng_r = np.random.default_rng(777)
    random_600 = [pool_seqs[int(i)] for i in rng_r.choice(len(pool_seqs), size=600, replace=False)]

    active_summary = {
        "base_undersampled": {
            "bio_test_r": round(base_bio_r, 4),
            "bb1_cnn_test_r": round(base_bb1_r, 4),
            "bb2_attn_test_r": round(base_bb2_r, 4),
        }
    }
    for tag, add_s in (("plus600_random_real", random_600), ("plus600_designed_real", designed_600)):
        add_y = np.array([pool_map[s] for s in add_s], dtype=np.float64)
        cs = u_tr_s + add_s
        cy = np.concatenate([u_tr_y, add_y])
        c_ord = np.concatenate([tr_ord[u_idx], np.full(len(add_s), 2, dtype=np.int32)])
        c_res = run_portfolio_and_whitening(
            {"train": (cs, cy, c_ord), "val": splits["val"], "test": splits["test"]},
            wt_seq, dist_matrix=dist_mat, contact_cutoff_A=8.0, max_compose_rounds=2, pairs_per_round=6, seed=seed + 50, device=dev,
        )
        br = pearson_r(te_y, c_res["final_model"].predict(te_s))
        c1r = pearson_r(te_y, predict_protein_nn(c_res["f_bb1"], te_s, device=dev))
        c2r = pearson_r(te_y, predict_protein_nn(c_res["f_bb2"], te_s, device=dev))
        active_summary[tag] = {
            "bio_test_r": round(br, 4),
            "bio_delta": round(br - base_bio_r, 4),
            "bb1_cnn_test_r": round(c1r, 4),
            "bb1_delta": round(c1r - base_bb1_r, 4),
            "bb2_attn_test_r": round(c2r, 4),
            "bb2_delta": round(c2r - base_bb2_r, 4),
        }
        print(
            f"  {tag:<22}: bio_r={br:.4f} ({br-base_bio_r:+.4f}) | "
            f"bb1_cnn={c1r:.4f} ({c1r-base_bb1_r:+.4f}) | bb2_attn={c2r:.4f} ({c2r-base_bb2_r:+.4f})"
        )

    summary = {
        "dataset": "GRB2_HUMAN_Faure_2021 (ProteinGym v1.3, human GRB2 C-SH3 L=56)",
        "sha256_prefix": sha,
        "pdb": pdb_path.name,
        "wt_seq": wt_seq,
        "split_sizes": {"train": len(tr_s), "val": len(va_s), "test_unseen_doubles": len(te_s)},
        "black_box_baselines": res["black_box_baselines"],
        "portfolio": res["portfolio"],
        "compose_history": res["compose_history"],
        "top_learned_couplings": top_couplings,
        "independent_ligand_interface_validation": bind_validation,
        "top_experiment_recommendations": advice["top_recommendations"][:10],
        "active_design_cycle": active_summary,
    }
    (out_dir / "grb2_sh3_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {out_dir / 'grb2_sh3_summary.json'}")
    return summary


if __name__ == "__main__":
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data")
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("adversarial_self_abstractor/runs/protein_dms_grb2_sh3")
    run_grb2_sh3_campaign(
        data_dir / "DMS_ProteinGym_substitutions/GRB2_HUMAN_Faure_2021.csv",
        data_dir / "2VWF.pdb",
        out_dir,
    )
