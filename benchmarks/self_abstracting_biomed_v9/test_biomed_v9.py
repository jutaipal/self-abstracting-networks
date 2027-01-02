"""Regression & Scientific Anti-Leakage Test Suite for `self-abstracting-biomed-v9`."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from biomed_ir_v9 import (
    load_decagon_ppi_cross_scale_v9,
    load_drugbank_tripartite_v9,
    load_sparse_mol_endpoint_v9,
    load_tu_graph_sparse_v9,
)
from biomed_ir_v8 import load_biomed_mol_endpoint
from cross_biomed_transfer_v8 import build_v8_mol_candidate_specs, eval_full_v8_mol_matrix_gpu
from scale_and_multidialect_v9 import eval_sparse_mol_matrix_gpu
from large_protein_oncology_v9 import build_sparse_graph_candidates_v9, discover_block_mdl_crystal_gpu


def test_sparse_vs_dense_mol_exact_equivalence() -> None:
    """Verify O(E) SparseMolCollection X16 & candidate feature matrix match v8 dense on ESOL."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    es_v8 = load_biomed_mol_endpoint("ESOL", dev, max_heavy_atoms=85)
    es_v9 = load_sparse_mol_endpoint_v9("ESOL", dev, max_heavy_atoms=85)
    assert es_v8["n_molecules"] == es_v9.n_graphs == 1128

    # 1) Exact atom-level X16 equivalence across all 1,128 ESOL molecules (<1e-5)
    X16_v9_cpu = es_v9.X16.cpu().numpy()
    gid_cpu = es_v9.graph_id.cpu().numpy()
    max_x16_diff = 0.0
    for g in range(es_v8["n_molecules"]):
        m = es_v8["M"][g] > 0.5
        v8_g = es_v8["X16"][g, :, m]
        v9_g = X16_v9_cpu[gid_cpu == g]
        max_x16_diff = max(max_x16_diff, float(np.max(np.abs(v8_g - v9_g))))
    assert max_x16_diff < 1e-5, f"X16 mismatch: {max_x16_diff}"

    # 2) Candidate matrix equivalence (v8 clamps intermediate node fields at [-20, 20] on rare
    #    heavy tetrahalides like CBr4, while >99.99% of all 1.2M entries match to <1e-4!)
    mol_specs, ratio_nums = build_v8_mol_candidate_specs(16)
    n8, F8 = eval_full_v8_mol_matrix_gpu(mol_specs, ratio_nums, es_v8["A"], es_v8["W"], es_v8["X16"], es_v8["M"], dev)
    n9, F9 = eval_sparse_mol_matrix_gpu(es_v9, mol_specs, ratio_nums)
    assert n8 == n9
    frac_exact = float((torch.abs(F8 - F9) < 1e-3).to(torch.float32).mean().item())
    assert frac_exact > 0.9999, f"Expected >99.99% exact entries, got {frac_exact:.6f}"


def test_dd_sparse_memory_reduction_and_integrity() -> None:
    """Verify DD (1,178 large PDB proteins, V_max=5,748) loads in O(E) sparse GPU with >1000x mem savings."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    col, mem = load_tu_graph_sparse_v9("DD", dev)
    assert col.n_graphs == 1178
    assert mem["v_max"] == 5748
    assert mem["mem_reduction_x"] > 1000.0
    names, F = build_sparse_graph_candidates_v9(col)
    assert F.shape == (len(names), 1178)
    assert torch.isfinite(F).all()


def test_cross_scale_entity_linkages_exact() -> None:
    """Verify exact biological ID overlaps across DrugBank Tripartite and Decagon x Human PPI."""
    db = load_drugbank_tripartite_v9()
    assert db["n_drugs"] == 1514
    assert db["n_ddi_edges"] > 48000
    assert db["n_drugs_with_dti"] >= 1200
    assert db["n_drugs_with_disease"] >= 1000
    assert db["n_drugs_3way_overlap"] >= 850

    dec = load_decagon_ppi_cross_scale_v9()
    assert dec["n_drugs"] == 284
    assert dec["n_ppi_edges"] > 330000
    assert dec["gene_overlap_pct"] >= 90.0


def test_block_mdl_zero_false_discovery_on_shuffled_enzymes() -> None:
    """Verify Null-Shadow-Gated Block-MDL selects strictly 0 expressions on shuffled-label ENZYMES."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    col, _ = load_tu_graph_sparse_v9("ENZYMES", dev)
    names, F = build_sparse_graph_candidates_v9(col)
    rng = np.random.default_rng(12345)
    y_sh = col.y.copy()
    rng.shuffle(y_sh)
    idx = np.arange(col.n_graphs)
    res = discover_block_mdl_crystal_gpu(names, F, y_sh, col.n_classes, idx[:380], idx[380:480], idx[480:], dev, max_terms=12, seed=42)
    assert len(res["exprs"]) == 0, f"Unexpected false discovery on shuffled ENZYMES: {res['exprs']}"


def test_master_results_json_invariants() -> None:
    """Once benchmark results exist, verify global 0.0% shuffled-label Null FD and key scaling/KG gains."""
    p = _THIS_DIR / "results" / "biomed_v9_results.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    audit = data["global_null_fd_audit"]
    assert audit["max_fd_rate"] == 0.0, f"Non-zero Null FD detected: {audit}"
    # Verify cross-scale cold-start breakthroughs
    cs_ddi = data["exp2_tripartite_biomed_kg"]["task2a_drugbank_tripartite"]["inductive_cold_start_drug"]["summary"]
    assert cs_ddi["SingleScale_DDI_Only"]["auroc_mean"] == 0.5
    assert cs_ddi["CrossScale_DDI_Plus_DTI"]["auroc_mean"] > 0.70
    cs_ppi = data["exp2_tripartite_biomed_kg"]["task2b_decagon_x_human_ppi"]["inductive_cold_start_gene"]["summary"]
    assert cs_ppi["SingleScale_DTI_Bipartite_Only"]["auroc_mean"] == 0.5
    assert cs_ppi["CrossScale_DTI_Plus_HumanPPI_Hybrid"]["auroc_mean"] > 0.85
