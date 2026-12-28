"""Round 3 Empirical Test of GENERAL_LEARNING_PRINCIPLE.md Expansions on Real Protein DMS Data.

Tests all four concrete expansions from GENERAL_LEARNING_PRINCIPLE.md directly on real data:
  - Exp 3A (Real Human GRB2-SH3 + 2VWF.pdb):
      1. Expand (12 r_BB-extracted pairs) -> Mandatory Downward Compression/Refactoring under explicit
         Two-Part MDL bits L(M) + L(D | M) and Heteroscedastic Strictly Proper NLL (§2.1, §2.3, §2.5).
      2. Escalated Feature-Conditioned Adversary r_BB_esc audit (§2.2).
      3. 100% Real-Data Exact Submodular Batch EIG (+600 real unqueried doubles) vs Random (§2.7).
  - Exp 3B (Real Domainome 1.0 PF00046 — 29 Human Homeodomains, 6 completely unseen test proteins):
      1. Exact Replicate Noise-Floor Calibration (normalized_fitness_sigma -> Bayes R^2 ceiling)
         exposing the Adversary Blindness Wall where sequence-only r_BB read 0.0000 (§2.2).
      2. Escalated Feature-Conditioned Adversary r_BB_esc (conditioning on f_bio + 1ENH.pdb 3D burial
         + WT/mut AA physics + homolog background similarity) to test breaking the blindness wall!
      3. Direct Data-Residual Structural Upgrade (H6: WT-context & 3D-burial-modulated folding stability)
         + Downward MDL Compression + Heteroscedastic NLL evaluation on the 6 unseen human proteins!
"""
from __future__ import annotations

import collections
import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_SAN_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))

from adversarial_self_abstractor.models_e2e import pearson_r
from adversarial_self_abstractor.protein_dms.compression import (
    HeteroscedasticCalibrator,
    compress_and_refactor_dms_model,
    count_model_mdl_bits,
    estimate_p_hat,
    evaluate_probabilistic_nll,
    select_batch_eig_dms,
    total_mdl_score,
    train_escalated_residual_adversary,
)
from adversarial_self_abstractor.protein_dms.encoding import (
    AA_ALPHABET,
    AA_PROPS,
    N_AA,
    encode_aa_delta_indices,
    encode_aa_indices,
    load_pdb_distance_matrix,
    split_dms_mutational_order,
)
from adversarial_self_abstractor.protein_dms.loop import run_portfolio_and_whitening
from adversarial_self_abstractor.protein_dms.models_biophys import ComposedThermodynamicContactModel
from adversarial_self_abstractor.protein_dms.models_e2e import predict_protein_nn
from adversarial_self_abstractor.protein_dms.run_real_domainome import (
    CrossHomologBiophysModel,
    fit_homolog_biophys,
    load_homeodomain_dist_56,
    pred_homolog_biophys,
)
from adversarial_self_abstractor.protein_dms.run_real_grb2_sh3 import load_grb2_sh3_domain


def _grb2_escalated_features(model, seqs, wt_seq: str, dist_mat: np.ndarray) -> np.ndarray:
    """Biophysical latents + 3D structural features of mutated sites for r_BB_esc (§2.2)."""
    mu = model.predict(seqs)
    p_hat = estimate_p_hat(model, mu)
    idx, is_mut = encode_aa_delta_indices(seqs, wt_seq)
    wt_idx = encode_aa_indices([wt_seq])[0]
    contact_num = (dist_mat <= 8.0).sum(axis=1).astype(np.float64)  # 3D burial proxy per site!
    N, L = idx.shape

    feats = np.zeros((N, 19), dtype=np.float64)
    for r in range(N):
        mpos = np.flatnonzero(is_mut[r])
        dphi_sum = np.zeros(5)
        dphi_abs = np.zeros(5)
        burials = []
        min_d = 30.0
        for p in mpos:
            dp = AA_PROPS[idx[r, p]] - AA_PROPS[wt_idx[p]]
            dphi_sum += dp
            dphi_abs += np.abs(dp)
            burials.append(contact_num[p])
        if len(mpos) >= 2:
            for a in range(len(mpos)):
                for b in range(a + 1, len(mpos)):
                    min_d = min(min_d, float(dist_mat[mpos[a], mpos[b]]))
        feats[r, 0] = mu[r]
        feats[r, 1] = p_hat[r]
        feats[r, 2] = 4.0 * p_hat[r] * (1.0 - p_hat[r])
        feats[r, 3] = len(mpos)
        feats[r, 4] = float(np.mean(burials)) if burials else 0.0
        feats[r, 5] = float(np.max(burials)) if burials else 0.0
        feats[r, 6] = min_d
        feats[r, 7] = 1.0 if min_d <= 8.0 else 0.0
        feats[r, 8] = float(mpos.max() - mpos.min()) if len(mpos) >= 2 else 0.0
        feats[r, 9:14] = dphi_sum
        feats[r, 14:19] = dphi_abs
    return feats


def run_exp3a_grb2_mdl_and_eig(data_dir: Path, out_dir: Path, seed: int = 42):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    csv_path = data_dir / "DMS_ProteinGym_substitutions/GRB2_HUMAN_Faure_2021.csv"
    pdb_path = data_dir / "2VWF.pdb"
    print(f"\n[Exp 3A — Real GRB2-SH3] Testing MDL Expand->Compress, Heteroscedastic NLL, r_BB_esc, & Batch EIG on {dev}")

    singles, doubles, wt_seq = load_grb2_sh3_domain(csv_path)
    dist_mat = load_pdb_distance_matrix(pdb_path, chain="A")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(doubles))
    main_d = [doubles[int(i)] for i in perm[:8000]]
    pool_d = [doubles[int(i)] for i in perm[8000:14000]]

    seqs_main = [s for s, _ in singles] + [s for s, _ in main_d]
    y_main = np.array([v for _, v in singles] + [v for _, v in main_d], dtype=np.float64)
    splits = split_dms_mutational_order(seqs_main, y_main, wt_seq, double_train_frac=0.55, double_val_frac=0.15, seed=seed)
    tr_s, tr_y, tr_ord = splits["train"]
    va_s, va_y, _ = splits["val"]
    te_s, te_y, _ = splits["test"]

    # 1. Expand Pass (allow up to 12 r_BB-extracted pairs, then run Downward Compression/Refactoring!)
    res = run_portfolio_and_whitening(
        splits, wt_seq, dist_matrix=dist_mat, contact_cutoff_A=8.0,
        max_compose_rounds=2, pairs_per_round=12, seed=seed, device=dev,
    )
    expanded_model = res["final_model"]
    exp_te = expanded_model.predict(te_s)
    exp_info = total_mdl_score(expanded_model, tr_s, tr_y, va_s, va_y)
    exp_te_prob = evaluate_probabilistic_nll(
        te_y, exp_te, exp_info["calibrator"].predict_var(estimate_p_hat(expanded_model, exp_te), expanded_model.sequence_uncertainty(te_s))
    )
    print(
        f"[Expanded H5]   k_eff={exp_info['k_eff']} (pairs={exp_info['n_active_pairs']}) | "
        f"L(M)={exp_info['model_bits']}b, L(D|M)={exp_info['train_data_bits']}b -> MDL={exp_info['total_mdl_bits']}b | "
        f"test_r={pearson_r(te_y, exp_te):.4f}, test_NLL={exp_te_prob['nll_bits_per_sample']:.4f} b/samp (Z1={exp_te_prob['z_within_1sd']:.3f})"
    )

    # 2. Mandatory Downward Compression / Refactoring Pass (§2.1 & §2.5)
    comp_model, comp_report, comp_cal = compress_and_refactor_dms_model(
        expanded_model, tr_s, tr_y, va_s, va_y, fine_tune_epochs=140, lr=0.015, seed=seed,
    )
    comp_te = comp_model.predict(te_s)
    comp_te_prob = evaluate_probabilistic_nll(
        te_y, comp_te, comp_cal.predict_var(estimate_p_hat(comp_model, comp_te), comp_model.sequence_uncertainty(te_s))
    )
    print(
        f"[Compressed H5] k_eff={comp_report['after_compression']['k_eff']} "
        f"({comp_report['param_compression_ratio']}x compression, phys_only_pairs={comp_report['after_compression']['n_phys_only_pairs']}/{comp_report['after_compression']['n_active_pairs']}) | "
        f"MDL={comp_report['after_compression']['total_mdl_bits']}b (saved {comp_report['bits_saved']:+.1f} bits!) | "
        f"test_r={pearson_r(te_y, comp_te):.4f}, test_NLL={comp_te_prob['nll_bits_per_sample']:.4f} b/samp (Z1={comp_te_prob['z_within_1sd']:.3f})"
    )

    # Compare also H1 & H2 NLL + MDL for complete progression table!
    prog = {}
    for name, mod in [
        ("H1_additive", res["fitted_portfolio"]["H1_additive"]),
        ("H2_two_state_boltzmann", res["fitted_portfolio"]["H2_two_state_boltzmann"]),
        ("H3_three_state_fold_bind", res["fitted_portfolio"]["H3_three_state_fold_bind"]),
        ("H5_expanded", expanded_model),
        ("H5_mdl_compressed", comp_model),
    ]:
        mi = total_mdl_score(mod, tr_s, tr_y, va_s, va_y)
        pt = mod.predict(te_s)
        tp = evaluate_probabilistic_nll(te_y, pt, mi["calibrator"].predict_var(estimate_p_hat(mod, pt), mod.sequence_uncertainty(te_s)))
        prog[name] = {
            "k_eff": mi["k_eff"],
            "model_bits": mi["model_bits"],
            "train_data_bits": mi["train_data_bits"],
            "total_mdl_bits": mi["total_mdl_bits"],
            "test_r": round(pearson_r(te_y, pt), 4),
            "test_nll_bits": tp["nll_bits_per_sample"],
            "test_homo_nll_bits": tp["homo_nll_bits_per_sample"],
            "z_within_1sd": tp["z_within_1sd"],
            "val_mse": mi["val_mse"],
        }

    # 3. Escalated Feature-Conditioned Residual Adversary r_BB_esc (§2.2)
    f_tr = _grb2_escalated_features(comp_model, tr_s, wt_seq, dist_mat)
    f_va = _grb2_escalated_features(comp_model, va_s, wt_seq, dist_mat)
    f_te = _grb2_escalated_features(comp_model, te_s, wt_seq, dist_mat)
    esc_audit = train_escalated_residual_adversary(
        f_tr, tr_y - comp_model.predict(tr_s),
        f_va, va_y - comp_model.predict(va_s),
        f_te, te_y - comp_te, te_y, seed=seed, device=dev,
    )
    print(f"[Escalated r_BB_esc on Compressed H5] {esc_audit}")

    # 4. 100% Real-Data Exact Submodular Batch EIG (+600 real unqueried doubles vs Random, §2.7)
    print("\n[Exp 3A Batch EIG] Undersampled GRB2-SH3 (singles + 400 doubles) -> +600 real doubles via Exact Batch EIG vs Random...")
    s1_idx = np.flatnonzero(tr_ord <= 1)
    d2_idx = np.flatnonzero(tr_ord == 2)[:400]
    u_idx = np.concatenate([s1_idx, d2_idx])
    u_tr_s = [tr_s[i] for i in u_idx]
    u_tr_y = tr_y[u_idx]
    u_splits = {"train": (u_tr_s, u_tr_y, tr_ord[u_idx]), "val": splits["val"], "test": splits["test"]}

    u_res = run_portfolio_and_whitening(
        u_splits, wt_seq, dist_matrix=dist_mat, contact_cutoff_A=8.0,
        max_compose_rounds=1, pairs_per_round=6, seed=seed + 50, device=dev,
    )
    base_bio_r = pearson_r(te_y, u_res["final_model"].predict(te_s))
    base_bb1_r = pearson_r(te_y, predict_protein_nn(u_res["f_bb1"], te_s, device=dev))
    base_bb2_r = pearson_r(te_y, predict_protein_nn(u_res["f_bb2"], te_s, device=dev))

    pool_map = {s: v for s, v in pool_d}
    existing_all = set(u_tr_s) | set(va_s) | set(te_s)
    pool_seqs = [s for s in pool_map if s not in existing_all]
    base_va_mse = float(np.mean((va_y - u_res["final_model"].predict(va_s)) ** 2))
    eig_res = select_batch_eig_dms(
        u_res["final_model"], u_res["fitted_portfolio"], u_res["f_bb1"], u_res["f_bb2"],
        wt_seq, u_tr_s, pool_seqs, n_select=600, dist_matrix=dist_mat,
        noise_var=max(base_va_mse, 0.03), prior_lambda=1.5, device=dev,
    )
    print(
        f"  Batch EIG score: {eig_res['batch_param_eig_bits']} bits vs Random {eig_res['random_batch_param_eig_bits']} bits "
        f"({eig_res['eig_gain_ratio_vs_random']}x higher theoretical parameter EIG!)"
    )

    rng_r = np.random.default_rng(777)
    random_600 = [pool_seqs[int(i)] for i in rng_r.choice(len(pool_seqs), size=600, replace=False)]
    eig_600 = eig_res["selected_sequences"]

    active_cmp = {
        "base_undersampled": {"bio_test_r": round(base_bio_r, 4), "bb1_cnn_r": round(base_bb1_r, 4), "bb2_attn_r": round(base_bb2_r, 4)},
        "eig_bits_audit": {k: v for k, v in eig_res.items() if k not in ("selected_sequences", "selected_indices")},
    }
    for tag, add_s in (("plus600_random_real", random_600), ("plus600_batch_eig_real", eig_600)):
        add_y = np.array([pool_map[s] for s in add_s], dtype=np.float64)
        cs = u_tr_s + add_s
        cy = np.concatenate([u_tr_y, add_y])
        c_ord = np.concatenate([tr_ord[u_idx], np.full(len(add_s), 2, dtype=np.int32)])
        c_res = run_portfolio_and_whitening(
            {"train": (cs, cy, c_ord), "val": splits["val"], "test": splits["test"]},
            wt_seq, dist_matrix=dist_mat, contact_cutoff_A=8.0, max_compose_rounds=2, pairs_per_round=6, seed=seed + 50, device=dev,
        )
        # Also evaluate test NLL!
        c_info = total_mdl_score(c_res["final_model"], cs, cy, va_s, va_y)
        c_te = c_res["final_model"].predict(te_s)
        c_nll = evaluate_probabilistic_nll(te_y, c_te, c_info["calibrator"].predict_var(estimate_p_hat(c_res["final_model"], c_te), c_res["final_model"].sequence_uncertainty(te_s)))
        br = pearson_r(te_y, c_te)
        c1r = pearson_r(te_y, predict_protein_nn(c_res["f_bb1"], te_s, device=dev))
        c2r = pearson_r(te_y, predict_protein_nn(c_res["f_bb2"], te_s, device=dev))
        active_cmp[tag] = {
            "bio_test_r": round(br, 4),
            "bio_delta": round(br - base_bio_r, 4),
            "bio_test_nll_bits": c_nll["nll_bits_per_sample"],
            "bb1_cnn_r": round(c1r, 4),
            "bb1_delta": round(c1r - base_bb1_r, 4),
            "bb2_attn_r": round(c2r, 4),
            "bb2_delta": round(c2r - base_bb2_r, 4),
        }
        print(
            f"  {tag:<23}: bio_r={br:.4f} ({br-base_bio_r:+.4f}, NLL={c_nll['nll_bits_per_sample']:.3f}) | "
            f"bb1_cnn={c1r:.4f} ({c1r-base_bb1_r:+.4f}) | bb2_attn={c2r:.4f} ({c2r-base_bb2_r:+.4f})"
        )

    return {
        "mdl_and_nll_progression": prog,
        "compression_report": comp_report,
        "compressed_test_prob": comp_te_prob,
        "escalated_rbb_audit": esc_audit,
        "batch_eig_active_cycle": active_cmp,
    }


# --------------------------------------------------------------------------- Exp 3B: Domainome 1.0 Noise Floor + Escalated Adversary + H6

class HomologCalibratedBiophysModel(nn.Module):
    """H6 (Data-Residual Upgrade on Domainome 1.0 PF00046):
    Universal AA-physics + site ddG_i(x_i) - ddG_i(wt_i) modulated by a compact, interpretable
    1-parameter-per-homolog-property evolutionary stability sensitivity (predicted purely from
    the unseen homolog's WT sequence hydropathy/burial/conservation — ZERO domain-ID cheat!)
    plus a smooth global monotonic link (2-param asymmetric saturation floor/ceiling for STOP=-1, WT=0).
    """
    def __init__(self, L: int, contact_num: np.ndarray, l2_single: float = 2e-3):
        super().__init__()
        self.L = L
        self.l2_single = l2_single
        self.register_buffer("aa_props", torch.from_numpy(AA_PROPS))
        burial = (contact_num - contact_num.mean()) / max(contact_num.std(), 1e-6)
        self.register_buffer("burial", torch.from_numpy(burial.astype(np.float32)))  # (L,)

        self.w_phys = nn.Parameter(torch.zeros(L, 5))
        self.delta = nn.Parameter(torch.zeros(L, N_AA))
        # Global biophysical context modulation: how a homolog's core hydrophobic packing shifts sensitivity
        self.w_bg = nn.Parameter(torch.zeros(5))
        # Asymmetric smooth saturation link matching Domainome assay dynamic range (STOP=-1 .. WT=0 .. +0.3)
        self.y_lo = nn.Parameter(torch.tensor(-1.05))
        self.y_hi = nn.Parameter(torch.tensor(0.25))
        self.dg_wt0 = nn.Parameter(torch.tensor(-1.4))
        self.log_beta = nn.Parameter(torch.tensor(0.0))

    def _site_tbl(self):
        raw = self.w_phys @ self.aa_props.T + self.delta
        return raw - raw.mean(dim=1, keepdim=True)

    def forward(self, mut_idx: torch.Tensor, wt_idx: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(self.L, device=mut_idx.device).unsqueeze(0)
        tbl = self._site_tbl()
        ddg = tbl[pos, mut_idx].sum(dim=1) - tbl[pos, wt_idx].sum(dim=1)  # exact single-mut ddG

        # Predict unseen homolog's baseline stability shift ONLY from its buried-core physical properties (5 floats!)
        wt_props = self.aa_props[wt_idx]  # (B, L, 5)
        core_w = torch.sigmoid(self.burial).view(1, self.L, 1)
        core_summary = (wt_props * core_w).mean(dim=1)  # (B, 5)
        dg_wt = (self.dg_wt0 + core_summary @ self.w_bg).clamp(-4.0, 1.0)

        beta = torch.exp(self.log_beta.clamp(-1.0, 1.5))
        # Smooth WT-referenced Boltzmann folding shift (WT = exact 0; deep destabilization saturates smoothly at y_lo!)
        p_mut = torch.sigmoid(-beta * (dg_wt + ddg))
        p_wt = torch.sigmoid(-beta * dg_wt)
        amp = (self.y_hi - self.y_lo).clamp(0.4, 3.0)
        return amp * (p_mut - p_wt)

    def reg_loss(self) -> torch.Tensor:
        return self.l2_single * (0.25 * (self.w_phys ** 2).mean() + 2.0 * (self.delta ** 2).mean()) + 1e-3 * (self.w_bg ** 2).mean()


def run_exp3b_domainome_blindspot(data_dir: Path, seed: int = 42):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tsv_path = data_dir / "Extended_data_Table_2_fitness_scores_normalized_domainranks.txt"
    pdb_path = data_dir / "1ENH.pdb"
    print(f"\n[Exp 3B — Real Domainome 1.0 PF00046] Noise-Floor Calibration + Escalated Adversary r_BB_esc + H6 + MDL on {dev}")

    # Load variants WITH exact replicate measurement sigma!
    by_dom = collections.defaultdict(list)
    with open(tsv_path) as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if "_PF00046_" not in row["domain_ID"] or row["STOP"] == "TRUE":
                continue
            seq = row["aa_seq"].strip().upper()
            if len(seq) != 56 or not (set(seq) <= set(AA_ALPHABET)):
                continue
            try:
                inp = float(row["mean_input_count"])
                fit = float(row["normalized_fitness"])
                sig = float(row["normalized_fitness_sigma"])
            except ValueError:
                continue
            if inp < 10.0 or not (np.isfinite(fit) and np.isfinite(sig)):
                continue
            by_dom[row["domain_ID"]].append((seq, fit, sig))

    records, dom_wts = [], {}
    for did, items in sorted(by_dom.items()):
        if len(items) < 200:
            continue
        seqs = [s for s, _, _ in items]
        wt = "".join(collections.Counter(s[i] for s in seqs).most_common(1)[0][0] for i in range(56))
        dom_wts[did] = wt
        for s, y, sg in items:
            if s != wt:
                records.append((did, s, wt, y, sg))

    dist_mat = load_homeodomain_dist_56(pdb_path)
    contact_num = (dist_mat <= 8.0).sum(axis=1).astype(np.float64)
    all_doms = sorted(dom_wts.keys())
    rng = np.random.default_rng(seed)
    perm_d = rng.permutation(len(all_doms))
    tr_doms = set(all_doms[i] for i in perm_d[:19])
    va_doms = set(all_doms[i] for i in perm_d[19:23])
    te_doms = set(all_doms[i] for i in perm_d[23:])

    def _pack(dset):
        sub = [r for r in records if r[0] in dset]
        dids = [r[0] for r in sub]
        ms = [r[1] for r in sub]
        ws = [r[2] for r in sub]
        ys = np.array([r[3] for r in sub], dtype=np.float64)
        sgs = np.array([r[4] for r in sub], dtype=np.float64)
        return dids, ms, ws, ys, sgs, encode_aa_indices(ms), encode_aa_indices(ws)

    tr_d, tr_m, tr_w, tr_y, tr_sg, tr_mi, tr_wi = _pack(tr_doms)
    va_d, va_m, va_w, va_y, va_sg, va_mi, va_wi = _pack(va_doms)
    te_d, te_m, te_w, te_y, te_sg, te_mi, te_wi = _pack(te_doms)

    te_noise_mse = float(np.mean(te_sg ** 2))
    te_var = float(np.var(te_y))
    print(f"Exact held-out Domainome test noise floor: mean(sigma^2)={te_noise_mse:.5f} vs var(y)={te_var:.5f} -> Bayes R2 ceiling={1 - te_noise_mse/te_var:.4f}")

    # 1. Fit baseline H1_additive (same winner from Round 2)
    h1, h1_vmse = fit_homolog_biophys(CrossHomologBiophysModel(56, mode="H1_additive"), tr_mi, tr_wi, tr_y, va_mi, va_wi, va_y, epochs=480, lr=0.015, seed=seed, dev=dev)
    h1_tr = pred_homolog_biophys(h1, tr_mi, tr_wi, dev=dev)
    h1_va = pred_homolog_biophys(h1, va_mi, va_wi, dev=dev)
    h1_te = pred_homolog_biophys(h1, te_mi, te_wi, dev=dev)

    # Compute training-family consensus AA frequency (for evolutionary conservation feature — strictly train-only!)
    cons_freq = np.zeros((56, N_AA), dtype=np.float64)
    for d in tr_doms:
        wi = encode_aa_indices([dom_wts[d]])[0]
        for p in range(56):
            cons_freq[p, wi[p]] += 1.0 / len(tr_doms)

    def _dom_esc_feats(pred_bio, mi, wi):
        is_mut = mi != wi
        mpos = is_mut.argmax(axis=1)
        N = len(mi)
        wt_aa = wi[np.arange(N), mpos]
        mt_aa = mi[np.arange(N), mpos]
        dphi = AA_PROPS[mt_aa] - AA_PROPS[wt_aa]
        wt_p = AA_PROPS[wt_aa]
        mt_p = AA_PROPS[mt_aa]
        bur = contact_num[mpos]
        wt_cons = cons_freq[mpos, wt_aa]
        mt_cons = cons_freq[mpos, mt_aa]
        # Homolog core hydropathy & distance to training consensus
        core_mask = contact_num >= np.median(contact_num)
        hom_core_hyd = AA_PROPS[wi[:, core_mask], 0].mean(axis=1)
        hom_cons_sim = cons_freq[np.arange(56)[None, :], wi].mean(axis=1)
        return np.column_stack([
            pred_bio, pred_bio ** 2, bur, wt_cons, mt_cons, hom_core_hyd, hom_cons_sim,
            wt_p, mt_p, dphi,
        ])

    # 2. Run Escalated Feature-Conditioned Adversary r_BB_esc on H1!
    esc_h1 = train_escalated_residual_adversary(
        _dom_esc_feats(h1_tr, tr_mi, tr_wi), tr_y - h1_tr,
        _dom_esc_feats(h1_va, va_mi, va_wi), va_y - h1_va,
        _dom_esc_feats(h1_te, te_mi, te_wi), te_y - h1_te,
        te_y, noise_floor_mse=te_noise_mse, seed=seed, device=dev,
    )
    print(f"[Escalated r_BB_esc on Domainome H1] {esc_h1}")

    # 3. Fit H6_homolog_calibrated (smooth Boltzmann saturation + 5-param core-background stability shift!)
    h6, h6_vmse = fit_homolog_biophys(
        HomologCalibratedBiophysModel(56, contact_num, l2_single=2e-3),
        tr_mi, tr_wi, tr_y, va_mi, va_wi, va_y, epochs=520, lr=0.015, seed=seed + 7, dev=dev,
    )
    h6_tr = pred_homolog_biophys(h6, tr_mi, tr_wi, dev=dev)
    h6_va = pred_homolog_biophys(h6, va_mi, va_wi, dev=dev)
    h6_te = pred_homolog_biophys(h6, te_mi, te_wi, dev=dev)

    esc_h6 = train_escalated_residual_adversary(
        _dom_esc_feats(h6_tr, tr_mi, tr_wi), tr_y - h6_tr,
        _dom_esc_feats(h6_va, va_mi, va_wi), va_y - h6_va,
        _dom_esc_feats(h6_te, te_mi, te_wi), te_y - h6_te,
        te_y, noise_floor_mse=te_noise_mse, seed=seed + 1, device=dev,
    )

    # 4. Also run Downward MDL Compression (sparse delta pruning) on H6!
    h6_comp = HomologCalibratedBiophysModel(56, contact_num, l2_single=2e-3).to(dev)
    h6_comp.load_state_dict(h6.state_dict())
    best_tau = 0.0
    best_h6c_mdl = float("inf")
    h6_base_k = count_model_mdl_bits(h6, len(tr_y))
    h6_base_tr_bits = evaluate_probabilistic_nll(tr_y, h6_tr, np.full_like(tr_y, np.mean((tr_y - h6_tr) ** 2)))["total_data_bits"]
    best_h6c_mdl = h6_base_k["model_bits"] + h6_base_tr_bits
    best_state = {k: v.detach().cpu().clone() for k, v in h6.state_dict().items()}
    for tau in (0.06, 0.12, 0.20, 0.30, 0.45):
        cand = HomologCalibratedBiophysModel(56, contact_num, l2_single=2e-3).to(dev)
        cand.load_state_dict(h6.state_dict())
        with torch.no_grad():
            cand.delta.mul_((cand.delta.abs() >= tau).float())
        c_va = pred_homolog_biophys(cand, va_mi, va_wi, dev=dev)
        c_tr = pred_homolog_biophys(cand, tr_mi, tr_wi, dev=dev)
        c_vmse = float(np.mean((va_y - c_va) ** 2))
        c_k = count_model_mdl_bits(cand, len(tr_y))
        c_tr_bits = evaluate_probabilistic_nll(tr_y, c_tr, np.full_like(tr_y, np.mean((tr_y - c_tr) ** 2)))["total_data_bits"]
        c_mdl = c_k["model_bits"] + c_tr_bits
        if c_mdl < best_h6c_mdl and c_vmse <= h6_vmse + 0.0008:
            best_h6c_mdl = c_mdl
            best_tau = tau
            best_state = {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()}
    h6_comp.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    h6c_te = pred_homolog_biophys(h6_comp, te_mi, te_wi, dev=dev)
    h6c_va = pred_homolog_biophys(h6_comp, va_mi, va_wi, dev=dev)

    def _dom_eval(name, mod, p_tr, p_va, p_te):
        cal = HeteroscedasticCalibrator().fit(va_y, p_va, estimate_p_hat(mod, p_va), None)
        tp = evaluate_probabilistic_nll(te_y, p_te, cal.predict_var(estimate_p_hat(mod, p_te), None))
        trp = evaluate_probabilistic_nll(tr_y, p_tr, cal.predict_var(estimate_p_hat(mod, p_tr), None))
        mk = count_model_mdl_bits(mod, len(tr_y))
        per_dom = {}
        for did in sorted(te_doms):
            m = np.array([d == did for d in te_d])
            per_dom[did] = round(pearson_r(te_y[m], p_te[m]), 4)
        r_all = pearson_r(te_y, p_te)
        r2_all = 1.0 - float(np.mean((te_y - p_te) ** 2)) / te_var
        return {
            "k_eff": mk["k_eff"],
            "model_bits": mk["model_bits"],
            "total_mdl_bits": round(mk["model_bits"] + trp["total_data_bits"], 1),
            "val_mse": round(float(np.mean((va_y - p_va) ** 2)), 5),
            "test_r": round(r_all, 4),
            "test_r2": round(r2_all, 4),
            "mean_unseen_domain_r": round(float(np.mean(list(per_dom.values()))), 4),
            "test_nll_bits": tp["nll_bits_per_sample"],
            "z_within_1sd": tp["z_within_1sd"],
            "per_domain_r": per_dom,
        }

    h1_ev = _dom_eval("H1_additive", h1, h1_tr, h1_va, h1_te)
    h6_ev = _dom_eval("H6_homolog_calibrated", h6, h6_tr, h6_va, h6_te)
    h6c_ev = _dom_eval("H6_mdl_compressed", h6_comp, pred_homolog_biophys(h6_comp, tr_mi, tr_wi, dev=dev), h6c_va, h6c_te)
    print(f"[Domainome H1_additive]     k_eff={h1_ev['k_eff']} | MDL={h1_ev['total_mdl_bits']}b | test_r={h1_ev['test_r']} (mean_dom={h1_ev['mean_unseen_domain_r']}) | NLL={h1_ev['test_nll_bits']}")
    print(f"[Domainome H6_homolog_cal]  k_eff={h6_ev['k_eff']} | MDL={h6_ev['total_mdl_bits']}b | test_r={h6_ev['test_r']} (mean_dom={h6_ev['mean_unseen_domain_r']}) | NLL={h6_ev['test_nll_bits']}")
    print(f"[Domainome H6_compressed]   k_eff={h6c_ev['k_eff']} (tau={best_tau}) | MDL={h6c_ev['total_mdl_bits']}b | test_r={h6c_ev['test_r']} (mean_dom={h6c_ev['mean_unseen_domain_r']}) | NLL={h6c_ev['test_nll_bits']}")
    print(f"[Escalated r_BB_esc on H6]  {esc_h6}")

    return {
        "test_noise_floor_mse": round(te_noise_mse, 5),
        "test_var": round(te_var, 5),
        "bayes_r2_ceiling": round(1.0 - te_noise_mse / te_var, 4),
        "H1_additive": h1_ev,
        "H6_homolog_calibrated": h6_ev,
        "H6_mdl_compressed": {**h6c_ev, "prune_tau": best_tau},
        "escalated_rbb_on_H1": esc_h1,
        "escalated_rbb_on_H6": esc_h6,
    }


def main():
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data")
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("adversarial_self_abstractor/runs/protein_dms_round3_general_principle")
    out_dir.mkdir(parents=True, exist_ok=True)

    res_3b = run_exp3b_domainome_blindspot(data_dir, seed=42)
    res_3a = run_exp3a_grb2_mdl_and_eig(data_dir, out_dir, seed=42)
    summary = {
        "exp3a_grb2_sh3_mdl_nll_eig": res_3a,
        "exp3b_domainome_pf00046_blindspot_h6": res_3b,
    }
    (out_dir / "round3_general_principle_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {out_dir / 'round3_general_principle_summary.json'}")


if __name__ == "__main__":
    main()
