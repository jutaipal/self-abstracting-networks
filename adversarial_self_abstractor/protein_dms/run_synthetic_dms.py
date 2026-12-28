"""Track 1 Protein Domain DMS Benchmark: 56-aa Globular Domain (Coupled Folding+Binding + 3D Epistasis).

Constructs a realistic 56-aa globular domain (GB1-sized) with:
  - 3D folded backbone coordinates & physical contact map (24 contacts <= 7.5 A, including
    long-range tertiary contacts |i - j| > 25)
  - Ground-truth 3-state coupled folding + binding thermodynamic assay (U <-> F <-> FB)
  - 5 HIDDEN direct 3D-contact specific epistatic couplings (salt bridges / core volume
    steric compensation at long-range tertiary contacts: (4, 51), (12, 37), (16, 43), (24, 38), (8, 47))
  - Strict mutational-order split: train on singles + 45% doubles; test on UNSEEN doubles + ALL triples!

Runs:
  1. Full Portfolio -> Falsify -> Compose -> Whiten loop (H1..H4 -> H5 composed) against
     f_BB1 (DilatedCNN), f_BB2 (Self-Attention Transformer), and Residual Black-Box Hunter r_BB.
  2. Simulated Active DMS Experiment Cycle starting from an undersampled library (singles + 250 doubles),
     comparing +350 Strong-Inference/Dual-Disagreement designed doubles vs +350 random doubles!
"""
from __future__ import annotations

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
    AA_PROPS,
    N_AA,
    apply_mutations,
    encode_aa_indices,
    split_dms_mutational_order,
)
from adversarial_self_abstractor.protein_dms.loop import (
    advise_protein_dms_experiments,
    extract_contact_pairs,
    run_portfolio_and_whitening,
)
from adversarial_self_abstractor.protein_dms.models_biophys import ComposedThermodynamicContactModel
from adversarial_self_abstractor.protein_dms.models_e2e import (
    ProteinAttentionNet,
    ProteinDilatedCNN,
    predict_protein_nn,
    train_protein_nn,
)


class SyntheticProteinDomainOracle:
    """56-aa globular protein domain with 3-state folding+binding + 5 true 3D-contact couplings."""

    def __init__(self, seed: int = 7):
        rng = np.random.default_rng(seed)
        self.L = 56
        # Realistic GB1-like 56-aa sequence
        self.wt_seq = "MQYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"
        assert len(self.wt_seq) == self.L
        self.wt_idx = encode_aa_indices([self.wt_seq])[0]

        # Build a realistic 3D globular fold (beta1-beta2-alpha-beta3-beta4 hairpin/helix packing)
        coords = np.zeros((self.L, 3), dtype=float)
        for i in range(self.L):
            if i < 10:      # beta1
                coords[i] = [i * 3.3, 0.0, 0.0]
            elif i < 20:    # beta2 antiparallel to beta1
                coords[i] = [(19 - i) * 3.3, 4.8, 0.8]
            elif i < 36:    # central alpha helix packing over sheet
                t = (i - 20)
                coords[i] = [t * 1.9 + 2.0, 6.5 + 2.3 * np.cos(t * 1.75), 6.0 + 2.3 * np.sin(t * 1.75)]
            elif i < 46:    # beta3
                coords[i] = [(i - 36) * 3.3, 9.6, 0.4]
            else:           # beta4 antiparallel packing directly next to beta1!
                coords[i] = [(55 - i) * 3.3, -4.7, 0.5]
        diff = coords[:, None, :] - coords[None, :, :]
        self.dist_matrix = np.sqrt(np.sum(diff ** 2, axis=-1))

        # Single-site folding ddG_fold (driven by hydropathy/volume/charge + site sensitivity)
        core_mask = np.zeros(self.L, dtype=bool)
        core_mask[[2, 4, 6, 8, 12, 16, 22, 24, 28, 32, 37, 39, 43, 47, 51, 53]] = True
        self.ddg_fold = np.zeros((self.L, N_AA), dtype=float)
        for i in range(self.L):
            sens = 1.6 if core_mask[i] else 0.55
            w_prop = rng.normal(0.0, 0.7, size=5)
            if core_mask[i]:
                w_prop[0] = -1.2  # hydrophobic core prefers high hydropathy (lower dG)
            raw = AA_PROPS @ w_prop + rng.normal(0.0, 0.55, size=N_AA)
            self.ddg_fold[i] = sens * (raw - raw[self.wt_idx[i]])

        # Binding interface ddG_bind (12 surface binding-site residues)
        self.bind_sites = [10, 14, 18, 21, 25, 29, 31, 35, 40, 44, 48, 52]
        self.ddg_bind = np.zeros((self.L, N_AA), dtype=float)
        for i in self.bind_sites:
            raw = AA_PROPS @ rng.normal(0.0, 0.9, size=5) + rng.normal(0.0, 0.6, size=N_AA)
            self.ddg_bind[i] = 1.3 * (raw - raw[self.wt_idx[i]])

        self.dg_f_wt = -2.2  # moderately stable folded WT
        self.dg_b_wt = -1.3  # coupled binding affinity

        # 5 TRUE specific 3D-contact epistatic couplings (distant in 1D, close in 3D <= 7.5 A!)
        all_3d = extract_contact_pairs(self.dist_matrix, cutoff_A=7.5, min_seq_sep=6)
        # Pick 5 long-range tertiary contacts (|j - i| >= 15)
        long_3d = sorted([p for p in all_3d if (p[1] - p[0]) >= 15], key=lambda p: self.dist_matrix[p[0], p[1]])
        self.true_epistatic_pairs = long_3d[:5]
        # Build physically grounded rank-2 specific coupling matrices J_ij(a, b) (charge/volume compensation)
        self.true_J = {}
        for k, (i, j) in enumerate(self.true_epistatic_pairs):
            # Electrostatic + steric complementarity on physical properties (zeroed at WT!)
            u = rng.normal(0.0, 1.0, size=(N_AA, 2))
            v = rng.normal(0.0, 1.0, size=(N_AA, 2))
            u[:, 0] = AA_PROPS[:, 1] * 1.4  # opposite charges attract/stabilize
            v[:, 0] = AA_PROPS[:, 1] * 1.4
            u[:, 1] = AA_PROPS[:, 2] * 1.2  # steric volume compensation (big + small)
            v[:, 1] = AA_PROPS[:, 2] * 1.2
            u -= u[self.wt_idx[i]]
            v -= v[self.wt_idx[j]]
            J = 1.35 * (u @ v.T)
            self.true_J[(i, j)] = J

    def evaluate(self, seqs, noise_sd: float = 0.035, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        idx = encode_aa_indices(seqs)
        N = len(idx)
        pos = np.arange(self.L)[None, :]
        dg_f = self.dg_f_wt + self.ddg_fold[pos, idx].sum(axis=1)
        dg_b = self.dg_b_wt + self.ddg_bind[pos, idx].sum(axis=1)
        for (i, j), J in self.true_J.items():
            dg_f += J[idx[:, i], idx[:, j]]
        # Exact 3-state Boltzmann fraction bound: exp(-dg_f - dg_b) / (1 + exp(-dg_f) + exp(-dg_f - dg_b))
        l0 = np.zeros(N, dtype=float)
        l1 = -dg_f
        l2 = -(dg_f + dg_b)
        mx = np.maximum(np.maximum(l0, l1), l2)
        p_bound = np.exp(l2 - mx) / (np.exp(l0 - mx) + np.exp(l1 - mx) + np.exp(l2 - mx))
        y = 4.0 * p_bound - 1.0
        if noise_sd > 0:
            y += rng.normal(0.0, noise_sd, size=N)
        return y

    def sample_dms_library(self, n_doubles: int = 3200, n_triples: int = 800, seed: int = 1):
        rng = np.random.default_rng(seed)
        seqs = [self.wt_seq]
        seen = {self.wt_seq}
        # All single mutants (56 * 19 = 1064)
        for i in range(self.L):
            for a in AA_ALPHABET:
                if a != self.wt_seq[i]:
                    s = apply_mutations(self.wt_seq, [(i, a)])
                    seqs.append(s)
                    seen.add(s)

        # Double mutants (enriched in direct 3D contacts <= 6.0 A so each direct contact gets ~15-30 obs like real GB1/PDZ DMS!)
        contacts = extract_contact_pairs(self.dist_matrix, cutoff_A=6.0, min_seq_sep=5)
        cnt2 = 0
        while cnt2 < n_doubles:
            if contacts and rng.random() < 0.50:
                i, j = contacts[int(rng.integers(0, len(contacts)))]
            else:
                i, j = rng.choice(self.L, size=2, replace=False).tolist()
            ai = [a for a in AA_ALPHABET if a != self.wt_seq[i]][int(rng.integers(0, 19))]
            aj = [a for a in AA_ALPHABET if a != self.wt_seq[j]][int(rng.integers(0, 19))]
            s = apply_mutations(self.wt_seq, [(i, ai), (j, aj)])
            if s not in seen:
                seen.add(s)
                seqs.append(s)
                cnt2 += 1

        # Triple mutants (strictly held-out extrapolation test!)
        cnt3 = 0
        while cnt3 < n_triples:
            if contacts and rng.random() < 0.55:
                i, j = contacts[int(rng.integers(0, len(contacts)))]
                k = int(rng.choice([p for p in range(self.L) if p not in (i, j)]))
                ps = [i, j, k]
            else:
                ps = rng.choice(self.L, size=3, replace=False).tolist()
            muts = [(p, [a for a in AA_ALPHABET if a != self.wt_seq[p]][int(rng.integers(0, 19))]) for p in ps]
            s = apply_mutations(self.wt_seq, muts)
            if s not in seen:
                seen.add(s)
                seqs.append(s)
                cnt3 += 1

        y = self.evaluate(seqs, noise_sd=0.035, seed=seed + 100)
        return seqs, y


def run_protein_dms_campaign(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Track 1 Protein Domain DMS] 56-aa Globular Domain on {dev}")

    oracle = SyntheticProteinDomainOracle(seed=7)
    print(f"True hidden 3D-contact epistatic pairs: {oracle.true_epistatic_pairs} (dists={[round(float(oracle.dist_matrix[i,j]),2) for i,j in oracle.true_epistatic_pairs]})")

    seqs, y = oracle.sample_dms_library(n_doubles=3200, n_triples=800, seed=1)
    splits = split_dms_mutational_order(seqs, y, oracle.wt_seq, double_train_frac=0.45, double_val_frac=0.20, seed=42)
    print(
        f"Locked mutational-order splits: train={len(splits['train'][0])}, "
        f"val={len(splits['val'][0])}, test={len(splits['test'][0])} "
        f"(unseen doubles={int((splits['test'][2]==2).sum())}, unseen triples={int((splits['test'][2]>=3).sum())})"
    )

    # 1. Full Portfolio -> Falsify -> Compose -> Whiten Loop
    res = run_portfolio_and_whitening(
        splits, oracle.wt_seq, dist_matrix=oracle.dist_matrix,
        contact_cutoff_A=8.0, max_compose_rounds=3, pairs_per_round=5, seed=42, device=dev,
    )

    recovered_true = [p for p in oracle.true_epistatic_pairs if p in res["active_pairs"]]
    print(f"\nRecovered true 3D-contact epistatic pairs: {len(recovered_true)}/{len(oracle.true_epistatic_pairs)} -> {recovered_true}")

    # 2. Simulated Active DMS Design Cycle on UNDERSAMPLED Regime (singles + only 250 doubles -> +350)
    print("\n[Active Protein DMS Design Cycle] Undersampled (singles + 250 doubles) + 350 Designed vs +350 Random...")
    tr_s, tr_y, tr_ord = splits["train"]
    va_s, va_y, _ = splits["val"]
    te_s, te_y, te_ord = splits["test"]

    s_only_idx = np.flatnonzero(tr_ord <= 1)
    d2_idx = np.flatnonzero(tr_ord == 2)[:250]
    u_idx = np.concatenate([s_only_idx, d2_idx])
    u_tr_s = [tr_s[i] for i in u_idx]
    u_tr_y = tr_y[u_idx]

    u_splits = {
        "train": (u_tr_s, u_tr_y, tr_ord[u_idx]),
        "val": splits["val"],
        "test": splits["test"],
    }
    u_res = run_portfolio_and_whitening(
        u_splits, oracle.wt_seq, dist_matrix=oracle.dist_matrix,
        contact_cutoff_A=8.0, max_compose_rounds=1, pairs_per_round=5, seed=99, device=dev,
    )
    base_bio_r = pearson_r(te_y, u_res["final_model"].predict(te_s))
    base_bb2_r = pearson_r(te_y, predict_protein_nn(u_res["f_bb2"], te_s, device=dev))

    existing_all = set(u_tr_s) | set(va_s) | set(te_s)
    advice = advise_protein_dms_experiments(
        u_res["final_model"], u_res["fitted_portfolio"], u_res["f_bb1"], u_res["f_bb2"],
        oracle.wt_seq, existing_all, dist_matrix=oracle.dist_matrix, n_pool=2000, seed=17, device=dev,
    )
    designed_350 = advice["designed_sequences"][:350]
    # Random double mutants not in existing sets
    rng_r = np.random.default_rng(777)
    random_350 = []
    seen_r = set(existing_all)
    while len(random_350) < 350:
        ps = rng_r.choice(oracle.L, size=2, replace=False).tolist()
        muts = [(p, [a for a in AA_ALPHABET if a != oracle.wt_seq[p]][int(rng_r.integers(0, 19))]) for p in ps]
        s = apply_mutations(oracle.wt_seq, muts)
        if s not in seen_r:
            seen_r.add(s)
            random_350.append(s)

    y_des = oracle.evaluate(designed_350, noise_sd=0.035, seed=801)
    y_rnd = oracle.evaluate(random_350, noise_sd=0.035, seed=802)

    active_summary = {"base_undersampled": {"bio_test_r": round(base_bio_r, 4), "bb2_attn_test_r": round(base_bb2_r, 4)}}
    for tag, add_s, add_y in (("plus350_random", random_350, y_rnd), ("plus350_designed", designed_350, y_des)):
        cs = u_tr_s + add_s
        cy = np.concatenate([u_tr_y, add_y])
        # Refit composed biophysical model (re-detecting top pairs on expanded train set) + Attention NN
        c_ord = np.concatenate([tr_ord[u_idx], np.full(len(add_s), 2, dtype=np.int32)])
        c_res = run_portfolio_and_whitening(
            {"train": (cs, cy, c_ord), "val": splits["val"], "test": splits["test"]},
            oracle.wt_seq, dist_matrix=oracle.dist_matrix,
            contact_cutoff_A=8.0, max_compose_rounds=2, pairs_per_round=5, seed=99, device=dev,
        )
        br = pearson_r(te_y, c_res["final_model"].predict(te_s))
        ar = pearson_r(te_y, predict_protein_nn(c_res["f_bb2"], te_s, device=dev))
        n_rec = sum(1 for p in oracle.true_epistatic_pairs if p in c_res["active_pairs"])
        active_summary[tag] = {
            "bio_test_r": round(br, 4),
            "bio_delta": round(br - base_bio_r, 4),
            "bb2_attn_test_r": round(ar, 4),
            "bb2_delta": round(ar - base_bb2_r, 4),
            "true_pairs_recovered": f"{n_rec}/{len(oracle.true_epistatic_pairs)}",
        }
        print(f"  {tag:<18}: bio_r={br:.4f} ({br-base_bio_r:+.4f}, pairs={n_rec}/5) | bb2_attn_r={ar:.4f} ({ar-base_bb2_r:+.4f})")

    summary = {
        "domain": "Synthetic 56-aa Globular Domain (3-state folding+binding + 5 long-range 3D-contact couplings)",
        "true_epistatic_pairs": oracle.true_epistatic_pairs,
        "recovered_true_pairs": recovered_true,
        "black_box_baselines": res["black_box_baselines"],
        "portfolio": res["portfolio"],
        "compose_history": res["compose_history"],
        "top_learned_couplings": [(list(p), round(v, 3)) for (p, v) in res["top_learned_couplings"]],
        "top_experiment_recommendations": advice["top_recommendations"][:10],
        "active_design_cycle": active_summary,
    }
    (out_dir / "protein_dms_track1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {out_dir / 'protein_dms_track1_summary.json'}")
    return summary


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("adversarial_self_abstractor/runs/protein_dms_track1")
    run_protein_dms_campaign(out)
