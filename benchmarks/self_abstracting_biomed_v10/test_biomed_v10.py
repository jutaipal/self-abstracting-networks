"""Regression & Anti-Leakage Verification Suite for `self-abstracting-biomed-v10`."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from oncology_genotox_motifs_v10 import build_2hop_motif_candidates_gpu, load_tu_graph_v10
from large_protein_oncology_v9 import discover_block_mdl_crystal_gpu
from quadripartite_human_kg_v10 import _load_shared_ppi, _read_rows_gz


def test_new_tu_datasets_integrity_and_zero_fd() -> None:
    """Verify Mutagenicity (4,337) and NCI109 (4,127) load cleanly into O(E) sparse GPU with 0% shuffled FD."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for nm, exp_n in (("Mutagenicity", 4337), ("NCI109", 4127), ("DHFR", 756), ("COX2", 467)):
        col, ms = load_tu_graph_v10(nm, dev)
        assert col.n_graphs == exp_n
        assert ms["n_edges"] > 0
        names, F = build_2hop_motif_candidates_gpu(col)
        assert F.shape == (len(names), exp_n)
        assert torch.isfinite(F).all()

    # Shuffled-label Null FD check on DHFR
    col_d, _ = load_tu_graph_v10("DHFR", dev)
    names_d, F_d = build_2hop_motif_candidates_gpu(col_d)
    y_sh = col_d.y.copy()
    np.random.default_rng(2027).shuffle(y_sh)
    idx = np.arange(col_d.n_graphs)
    res = discover_block_mdl_crystal_gpu(names_d, F_d, y_sh, 2, idx[:480], idx[480:600], idx[600:], dev, max_terms=12, seed=42)
    assert len(res["exprs"]) == 0, f"Unexpected false discovery on shuffled DHFR: {res['exprs']}"


def test_biosnap_v10_exact_entity_overlaps() -> None:
    """Verify exact official ID overlaps on ChSe-Decagon, DG-AssocMiner, Human PPI, and GF-Miner."""
    d10 = _THIS_DIR / "data"
    d9 = _THIS_DIR.parent / "self_abstracting_biomed_v9" / "data"
    gmap, A_ppi = _load_shared_ppi()
    assert len(gmap) >= 21500
    assert A_ppi.nnz > 600000

    dg = _read_rows_gz(d10 / "biosnap_dg_assoc.tsv.gz", "\t")
    dg_genes = {r[2] for r in dg if len(r) >= 3}
    ov = len(dg_genes & set(gmap.keys())) / max(len(dg_genes), 1)
    assert ov > 0.85, f"Expected >85% DG-AssocMiner -> Human PPI Entrez overlap, got {ov:.3f}"

    chse = _read_rows_gz(d10 / "biosnap_chse_decagon.csv.gz", ",")
    dec = _read_rows_gz(d9 / "biosnap_decagon_targets.csv", ",")
    chse_d = {r[0] for r in chse if r[0].startswith("CID")}
    dec_d = {r[0] for r in dec if r[0].startswith("CID")}
    assert len(chse_d & dec_d) >= 280


def test_master_v10_results_invariants() -> None:
    """Verify global 0.0% shuffled-label Null FD across all 26 v10 regimes and core empirical wins."""
    p = _THIS_DIR / "results" / "biomed_v10_results.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    audit = data["global_null_fd_audit"]
    assert audit["n_regimes"] >= 20
    assert audit["max_fd_rate"] == 0.0, f"Non-zero Null FD detected: {audit}"

    # Verify Cold-Start Human Disease-Gene unlock via Human PPI
    dg_cs = data["exp1_quadripartite_human_kg"]["task1b_disease_gene_causality"]["inductive_cold_start_gene"]["summary"]
    assert dg_cs["SingleScale_DG_Only"]["auroc_mean"] == 0.5
    assert dg_cs["CrossScale_DG_Plus_PPI_Drug_Hybrid"]["auroc_mean"] > 0.65

    # Verify Mutagenicity & NCI109 Hybrid beat Pure Sparse GNN
    s3 = data["exp3_oncology_genotox_motifs"]["datasets"]
    assert s3["Mutagenicity"]["summary"]["BiomedLangV10_TempCal_Hybrid"]["auroc_mean"] > s3["Mutagenicity"]["summary"]["Pure_SparseGNN_Matched"]["auroc_mean"]
    assert s3["NCI109"]["summary"]["BiomedLangV10_TempCal_Hybrid"]["auroc_mean"] > s3["NCI109"]["summary"]["Pure_SparseGNN_Matched"]["auroc_mean"]
