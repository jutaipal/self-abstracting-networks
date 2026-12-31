#!/usr/bin/env python3
"""Step 5b: Clean Protease-Only Nuisance Factorization Audit on Domainome 1.0 (ZERO Domainome Labels).

Diagnoses and tests the exact collinearity failure discovered in Step 5:
  - Broad `X_nuis` (12 cols incl. `surf_d_hydro`, `surf_d_cys`, `surf_d_charge`) stole 29.5% of
    universal hydrophobic folding physics into `g_nuis` (collapsing transfer to rho=0.313).
  - Restricts `X_nuis` strictly to the 6 assay-specific protease cleavage indicators
    (`surf_trypsin_KR`, `surf_chymo_FWYL`, `lowplddt_trypsin_KR`, `lowplddt_chymo_FWYL`,
    `term_trypsin_KR`, `term_chymo_FWYL`), verified via MegaScale's training-only
    `deltaG_t - deltaG_c` contrast, and evaluates head-to-head on Domainome 1.0 (zero labels!).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from san.hasa import (
    NeuralStatePotential,
    NuisanceFactorizedModel,
    SymbolicStatePotential,
    fit_kantorovich_continuous_mixer,
)
from step5_domainome_transfer import AA20, AA_TO_IDX, DATA_DIR, DOM_FILE, OUT_DIR, SEED, evaluate_domainome_transfer


def main() -> None:
    t0 = time.perf_counter()
    with open(OUT_DIR / "split_manifest.json") as f:
        manifest = json.load(f)
    with open(OUT_DIR / "step5_domainome_transfer.json") as f:
        s5 = json.load(f)

    ms_df = pd.read_parquet(OUT_DIR / "megascale_strict_splits.parquet")
    feats = np.load(OUT_DIR / "megascale_features.npz", allow_pickle=True)
    dd = np.load(OUT_DIR / "domainome_esm2_features.npz", allow_pickle=True)

    # Reconstruct identical Domainome evaluation arrays (exact same filter as Step 5)
    dom = pd.read_csv(DOM_FILE, sep="\t")
    dom = dom[
        (~dom["STOP"].astype(bool))
        & dom["wt_aa"].isin(list(AA20))
        & dom["mut_aa"].isin(list(AA20))
        & (dom["wt_aa"] != dom["mut_aa"])
        & dom["normalized_fitness"].notna()
        & np.isfinite(dom["normalized_fitness"])
        & dom["aa_seq"].notna()
    ].reset_index(drop=True)

    dom_wt_seqs = {}
    valid_doms = []
    pos_offsets = {}
    for did, g in dom.groupby("domain_ID", sort=True):
        if len(g) < 30:
            continue
        r0 = g.iloc[0]
        seq = list(str(r0["aa_seq"]))
        L = len(seq)
        if not all(c in AA_TO_IDX for c in seq):
            continue
        p0, m0 = int(r0["position"]), str(r0["mut_aa"])
        offset = None
        for cand_off in (1, int(g["position"].min()), int(g["position"].min()) - 1):
            idx = p0 - cand_off
            if 0 <= idx < L and seq[idx] == m0:
                ok = True
                for _, rr in g.head(5).iterrows():
                    ii = int(rr["position"]) - cand_off
                    ss = str(rr["aa_seq"])
                    if not (0 <= ii < len(ss) and len(ss) == L and ss[ii] == str(rr["mut_aa"])):
                        ok = False
                        break
                if ok:
                    offset = cand_off
                    break
        if offset is None:
            continue
        wt_list = list(seq)
        for _, rr in g.iterrows():
            ii = int(rr["position"]) - offset
            if 0 <= ii < L:
                wt_list[ii] = str(rr["wt_aa"])
        wt_str = "".join(wt_list)
        if not all(c in AA_TO_IDX for c in wt_str):
            continue
        dom_wt_seqs[str(did)] = wt_str
        pos_offsets[str(did)] = offset
        valid_doms.append(str(did))

    dom = dom[dom["domain_ID"].isin(valid_doms)].reset_index(drop=True)
    dom["pos_0idx"] = [int(p) - pos_offsets[str(d)] for p, d in zip(dom["position"].values, dom["domain_ID"].values)]
    dom_len = dom["domain_ID"].map(lambda d: len(dom_wt_seqs[str(d)]))
    dom = dom[(dom["pos_0idx"] >= 0) & (dom["pos_0idx"] < dom_len)].reset_index(drop=True)
    assert len(dom) == len(dd["esm2_llr"])

    ms_tr_8mers = set()
    for w, info in manifest["wt_metadata"].items():
        if info["strict_split"] == "train":
            s = str(info["wt_seq"])
            for k in range(len(s) - 7):
                ms_tr_8mers.add(s[k : k + 8])
    hom_doms = {d for d, s in dom_wt_seqs.items() if any(s[k : k + 8] in ms_tr_8mers for k in range(len(s) - 7))}

    y_dom = dom["normalized_fitness"].values.astype(np.float64)
    dom_ids = dom["domain_ID"].values.astype(str)
    unseen_mask = ~dom["domain_ID"].isin(hom_doms).values
    top200_mask = (dom["quality_rank"].values <= 200)

    dom_ctx_seq = dd["ctx_seq"].astype(np.float64)
    dom_sa_seq = dd["sa_seq"].astype(np.float64)
    dom_sb_seq = dd["sb_seq"].astype(np.float64)
    dom_esm2_llr = dd["esm2_llr"].astype(np.float64)
    dom_surf_kr = dd["surf_kr"].astype(np.float64)
    dom_surf_fwyl = dd["surf_fwyl"].astype(np.float64)

    # Strictly protease-only nuisance columns (first 6 cols of X_nuis: K/R trypsin & F/W/Y/L chymotrypsin ONLY!)
    m_tr = (ms_df["strict_split"] == "train").values
    m_sc = (ms_df["strict_split"] == "val_screen").values
    y_ms_tr = ms_df["ddG_ML"].values[m_tr].astype(np.float64)
    y_ms_sc = ms_df["ddG_ML"].values[m_sc].astype(np.float64)
    sf_ms_sc = ms_df["superfamily_id"].values[m_sc]
    site_ms_tr = (ms_df["WT_name"].astype(str) + "_" + ms_df["pos_1idx"].astype(str)).values[m_tr]
    assay_contrast_tr = (ms_df["deltaG_t"].values - ms_df["deltaG_c"].values)[m_tr].astype(np.float64)

    ctx_ms_tr = feats["ctx_seq"][m_tr].astype(np.float64)
    sa_ms_tr = feats["state_a_seq"][m_tr].astype(np.float64)
    sb_ms_tr = feats["state_b_seq"][m_tr].astype(np.float64)
    ctx_ms_sc = feats["ctx_seq"][m_sc].astype(np.float64)
    sa_ms_sc = feats["state_a_seq"][m_sc].astype(np.float64)
    sb_ms_sc = feats["state_b_seq"][m_sc].astype(np.float64)
    esm_ms_sc = feats["esm2_llr"][m_sc].astype(np.float64)

    X_nuis_prot_tr = feats["X_nuis"][m_tr, :6].astype(np.float64)
    prot_nuis_names = [str(x) for x in feats["nuis_names"][:6]]

    print("=== Step 5b: Protease-Only (Non-Collinear) Nuisance Factorization on Domainome 1.0 ===")
    # 1. Protease-Only Nuisance-Factorized SymbolicStatePotential
    sp_prot = SymbolicStatePotential(
        ridge_alpha=100.0, include_interactions=True, include_quadratic=True,
        max_ctx_for_interactions=18, tobit_bounds=(-4.5, 2.2), all_pairs=True,
        max_mutant_pairs_per_site=10, mutant_pair_weight=0.5, seed=SEED + 2,
    )
    nf_prot_sp = NuisanceFactorizedModel(nuis_ridge_alpha=25.0, sphere_gamma=2.0, n_alt_iters=3)
    nf_prot_sp.fit_with_state_potential(
        sp_prot, ctx_ms_tr, sa_ms_tr, sb_ms_tr, X_nuis_prot_tr, y_ms_tr,
        site_ids=site_ms_tr, nuis_names=prot_nuis_names,
    )
    p_nf_prot_sp_dom = nf_prot_sp.predict_universal(ctx=dom_ctx_seq, state_a=dom_sa_seq, state_b=dom_sb_seq)
    res_sp = evaluate_domainome_transfer(
        "ProteaseOnly_NF_SymbolicSP",
        y_dom, p_nf_prot_sp_dom, dom_ids, unseen_mask, top200_mask, dom_surf_kr, dom_surf_fwyl,
        nf_prot_sp.predict_universal(ctx=dom_ctx_seq, state_a=dom_sa_seq, state_b=dom_sa_seq),
        nf_prot_sp.predict_universal(ctx=dom_ctx_seq, state_a=dom_sb_seq, state_b=dom_sa_seq),
    )

    # 2. Protease-Only Dual-Protease Contrast Linear Nuisance Factorization -> NeuralStatePotential
    D_tr = sp_prot.delta_phi(ctx_ms_tr, sa_ms_tr, sb_ms_tr)
    nf_prot_lin = NuisanceFactorizedModel(univ_ridge_alpha=100.0, nuis_ridge_alpha=25.0, sphere_gamma=2.0, fit_intercept=False)
    nf_prot_lin.fit(D_tr, X_nuis_prot_tr, y_ms_tr, nuis_names=prot_nuis_names, assay_contrast_target=assay_contrast_tr)
    g_prot_tr = nf_prot_lin.predict_nuisance(X_nuis_prot_tr)
    print("Protease-only artifact report:", json.dumps(nf_prot_lin.artifact_report_.to_dict(), indent=2))

    nsp_prot_nf = NeuralStatePotential(
        hidden_dim=128, n_seeds=3, epochs=20, batch_size=4096, lr=2e-3, weight_decay=2e-3,
        dropout=0.12, tobit_bounds=(-4.5, 2.2), all_pairs=True, max_mutant_pairs_per_site=10,
        device="cuda", seed=SEED + 11,
    )
    nsp_prot_nf.fit(ctx_ms_tr, sa_ms_tr, sb_ms_tr, y_ms_tr - g_prot_tr, site_ids=site_ms_tr, val_screen=(ctx_ms_sc, sa_ms_sc, sb_ms_sc, y_ms_sc))
    p_nsp_prot_dom = nsp_prot_nf.predict(dom_ctx_seq, dom_sa_seq, dom_sb_seq)
    res_nsp = evaluate_domainome_transfer(
        "ProteaseOnly_NF_NeuralSP",
        y_dom, p_nsp_prot_dom, dom_ids, unseen_mask, top200_mask, dom_surf_kr, dom_surf_fwyl,
        nsp_prot_nf.predict(dom_ctx_seq, dom_sa_seq, dom_sa_seq),
        nsp_prot_nf.predict(dom_ctx_seq, dom_sb_seq, dom_sa_seq),
    )

    # 3. Also test pure zero-shot orthogonal combination: 50/50 standardized rank-fusion of
    #    ESM-2 650M Zero-Shot LLR + ProteaseOnly_NF_NeuralSP (zero Domainome labels, equal weight prior!)
    #    to check whether MegaScale folding physics adds ORTHOGONAL signal on top of ESM-2 650M on Domainome!
    z_esm_sc = float(np.std(esm_ms_sc))
    z_nsp_sc = float(np.std(nsp_prot_nf.predict(ctx_ms_sc, sa_ms_sc, sb_ms_sc)))
    p_ortho_dom = 0.5 * (dom_esm2_llr / max(z_esm_sc, 1e-6)) + 0.5 * (p_nsp_prot_dom / max(z_nsp_sc, 1e-6))
    res_ortho = evaluate_domainome_transfer(
        "EqualPrior_ESM2_plus_ProtNF_NeuralSP",
        y_dom, p_ortho_dom, dom_ids, unseen_mask, top200_mask, dom_surf_kr, dom_surf_fwyl,
        np.zeros(len(y_dom)), -p_ortho_dom,
    )

    # Update step5_domainome_transfer.json cleanly preserving ALL prior Step 5 results + adding Step 5b!
    s5["protease_only_artifact_report"] = nf_prot_lin.artifact_report_.to_dict()
    s5["scoreboard_domainome"]["ProteaseOnly_NF_SymbolicSP"] = res_sp
    s5["scoreboard_domainome"]["ProteaseOnly_NF_NeuralSP"] = res_nsp
    s5["scoreboard_domainome"]["EqualPrior_ESM2_plus_ProtNF_NeuralSP"] = res_ortho
    s5["step5b_wall_seconds"] = round(time.perf_counter() - t0, 2)
    with open(OUT_DIR / "step5_domainome_transfer.json", "w") as f:
        json.dump(s5, f, indent=2)
    print(f"Updated step5_domainome_transfer.json in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
