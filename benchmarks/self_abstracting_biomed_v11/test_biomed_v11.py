"""Verification & Invariant Test Suite for Self-Abstracting Biomedical Graph Language v11
(`test_biomed_v11.py`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from exp1_full_goa_and_quadripartite_v11 import _load_ebi_goa_for_uniprots
from exp2_qm9_134k_scaling_uncertainty_v11 import (
    _extract_physical_uncertainty_cues,
    fit_physical_variance_law_mdl,
    load_reg_dataset_with_ecfp4,
)
from exp3_tdc_admet_motifs_pcba_v11 import eval_local_motif_primitives_gpu, load_bin_dataset_with_ecfp4


def test_ebi_goa_full_ontology_coverage() -> None:
    """Official EBI Human GOA must match >95% of DrugBank proteins and yield >5,000 shared GO terms."""
    v9_dti = _THIS_DIR.parent / "self_abstracting_biomed_v9" / "data" / "biosnap_dti_chg.tsv"
    prots = set()
    with open(v9_dti, "rt") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                prots.add(parts[1].strip())
    unip_map = {p: i for i, p in enumerate(sorted(prots))}
    go_info = _load_ebi_goa_for_uniprots(unip_map)
    assert go_info["n_matched_proteins"] / len(prots) > 0.95
    assert go_info["n_shared_go_all"] > 5000
    assert go_info["n_shared_go_F"] > 1000
    assert go_info["n_shared_go_P"] > 3000


def test_local_motif_primitives_finite_and_pure_graph() -> None:
    """All 48 pure graph-algebraic LOCAL_MOTIF primitives must be finite and non-trivial on TDC_dili."""
    dev = torch.device("cpu")
    col, yd, xfp = load_bin_dataset_with_ecfp4(
        "TDC_dili_test", _THIS_DIR / "data" / "tdc_admet" / "tdc_dili.csv", "SMILES", ["Y"], dev,
    )
    names, F_loc = eval_local_motif_primitives_gpu(col)
    assert len(names) == 48
    assert F_loc.shape == (48, col.n_graphs)
    assert torch.isfinite(F_loc).all()
    assert xfp.shape == (col.n_graphs, 2048)
    # At least 8 of the 12 motif families should be actively triggered across DILI drugs
    nonzero_families = sum(1 for i in range(0, 48, 4) if float(F_loc[i].sum().item()) > 0.0)
    assert nonzero_families >= 8


def test_physical_uncertainty_law_nonnegative_and_compact() -> None:
    """Physical variance law sigma_phys must be finite, strictly positive, and <=6 parameters."""
    dev = torch.device("cpu")
    col, yd, _ = load_reg_dataset_with_ecfp4(
        "TDC_ppbr_test", _THIS_DIR / "data" / "tdc_admet" / "tdc_ppbr_az.csv", "SMILES", ["Y"], dev,
    )
    cues, U = _extract_physical_uncertainty_cues(col)
    assert len(cues) == 9 and U.shape == (col.n_graphs, 9)
    assert np.isfinite(U).all()
    rng = np.random.default_rng(42)
    idx = rng.permutation(col.n_graphs)
    n_tr, n_cf = int(0.7 * col.n_graphs), int(0.15 * col.n_graphs)
    itr, icf, ite = idx[:n_tr], idx[n_tr:n_tr + n_cf], idx[n_tr + n_cf:]
    y = yd["Y"].astype(np.float64)
    err2_tr = (y[itr] - y[itr].mean()) ** 2
    err2_cf = (y[icf] - y[itr].mean()) ** 2
    pv = fit_physical_variance_law_mdl(cues, U, err2_tr, err2_cf, itr, icf, ite, max_terms=5)
    assert 1 <= pv["n_params"] <= 6
    assert np.all(pv["sigma_te"] > 0.0) and np.all(np.isfinite(pv["sigma_te"]))


def test_master_v11_results_invariants_and_zero_null_fd() -> None:
    """Consolidated biomed_v11_results.json must report 0.0% Null FD across all 34 audited regimes
    and confirm key empirical findings across all 4 experiments."""
    res_p = _THIS_DIR / "results" / "biomed_v11_results.json"
    assert res_p.exists(), f"Missing master results JSON: {res_p}"
    data = json.loads(res_p.read_text())

    audit = data["global_null_fd_audit"]
    assert audit["n_regimes_audited"] >= 30
    assert audit["n_zero_fd"] == audit["n_regimes_audited"]
    assert audit["max_fd_rate"] == 0.0

    # Exp 1: Wall 2 shattered on full EBI GOA (>0.90 cold-start unseen-protein DTI!)
    cs_ebi = data["exp1_full_ebi_goa_4scale"]["task1a_full_ebi_goa_dti"]["inductive_cold_start_protein"]["summary"]
    assert cs_ebi["Full_EBI_GOA_All3_Crystal"]["auroc_mean"] > 0.90
    assert cs_ebi["Full_EBI_GOA_All3_Crystal"]["auroc_mean"] - cs_ebi["BioSNAP_GF_Miner_1RowGO"]["auroc_mean"] > 0.25

    # Exp 2: QM9 134k scaling + sigma_phys OOD NLL win over constant & neural MLP
    qm_full = data["exp2_qm9_134k_admet_reg_uncertainty"]["part2a_qm9_134k_scaling_uncertainty"]["scales"]["N_FULL"]["summary"]
    assert qm_full["BiomedLangV11_Hybrid"]["r2_mean"] > 0.925
    qm_unc = data["exp2_qm9_134k_admet_reg_uncertainty"]["part2a_qm9_134k_scaling_uncertainty"]["uncertainty_transfer"]
    assert qm_unc["SAN_phys_sigma"]["nll_bits_per_mol"] < qm_unc["SAN_const"]["nll_bits_per_mol"]
    assert qm_unc["SAN_phys_sigma"]["nll_bits_per_mol"] < qm_unc["SAN_neural_mlp_sigma"]["nll_bits_per_mol"]
    assert qm_unc["SAN_phys_sigma"]["det_auc"] > 0.85

    # Exp 3: PCBA & TDC ADMET orthogonal blend beats ECFP4 across multiple endpoints
    pcba = data["exp3_tdc_admet_motifs_pcba"]["part3c_pcba_hts"]["assays"]
    for assay in ("PCBA-588342", "PCBA-504339", "PCBA-485364", "PCBA-652104"):
        sm = pcba[assay]["summary"]
        assert sm["Orthogonal_Blend_ECFP4_V11"]["auroc_mean"] > sm["Morgan_ECFP4_Logistic"]["auroc_mean"]

    # Exp 4: P-gp & hERG warm dialect wins, DILI negative transfer preserved honestly
    e4 = data["exp4_clinical_dialect_transfer"]["endpoints"]
    assert e4["TDC_pgp_broccatelli"]["delta_auroc"] > 0.01
    assert e4["TDC_dili"]["delta_auroc"] < 0.0
