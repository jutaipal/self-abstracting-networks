"""Comprehensive pytest suite for `benchmarks/self_abstracting_biomed_v8/`."""
from __future__ import annotations

import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_V7_DIR = _THIS_DIR.parent / "self_abstracting_lang_v7"
_V6_DIR = _THIS_DIR.parent / "self_abstracting_lang_v6"
_V5_DIR = _THIS_DIR.parent / "self_abstracting_lang_v5"
_V4_DIR = _THIS_DIR.parent / "self_abstracting_lang_v4"
_V3_DIR = _THIS_DIR.parent / "self_abstracting_lang_v3"
_V2_DIR = _THIS_DIR.parent / "self_abstracting_lang_v2"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
for _p in (str(_THIS_DIR), str(_V7_DIR), str(_V6_DIR), str(_V5_DIR), str(_V4_DIR), str(_V3_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_executor import resolve_device
from cross_biomed_transfer_v8 import run_exp_a_cross_biomed_transfer
from multiscale_bio_graphs_v8 import run_scale3_proteins_and_enzymes, run_scale4_human_ppi_interactome


def test_scale1_to_scale2_physchem_macro_transfer_and_zero_null_fd() -> None:
    device = resolve_device(prefer_cuda=True)
    res = run_exp_a_cross_biomed_transfer(device, endpoints=("BBBP", "ClinTox_CT_TOX"), seeds=(42, 43))
    assert res["physchem_macro_library"]["n_macros"] >= 10
    for ep in ("BBBP", "ClinTox_CT_TOX"):
        d = res["endpoints"][ep]
        assert d["shuffled_real_mol_null_fd_rate"] == 0.0
        assert d["summary"]["BiomedLangV8_Integrated_Hybrid"]["auroc_mean"] > 0.75


def test_scale3_real_pdb_3d_proteins_and_enzymes_zero_null_fd() -> None:
    device = resolve_device(prefer_cuda=True)
    res = run_scale3_proteins_and_enzymes(device)
    assert res["datasets"]["PROTEINS"]["shuffled_null_fd_rate"] == 0.0
    assert res["datasets"]["PROTEINS"]["summary"]["BiomedLangV8_3Way_MDL_Hybrid"]["auroc_mean"] > 0.75
    assert res["datasets"]["ENZYMES"]["shuffled_null_fd_rate"] == 0.0
    assert res["datasets"]["ENZYMES"]["summary"]["BiomedLangV8_Crystal_Only"]["auroc_mean"] > 0.58


def test_scale4_human_ppi_interactome_21557_genes_zero_null_fd() -> None:
    device = resolve_device(prefer_cuda=True)
    res = run_scale4_human_ppi_interactome(device, seeds=(42,))
    assert res["n_genes"] > 20000
    assert res["n_edges"] > 300000
    assert res["shuffled_null_fd_rate"] == 0.0
    assert res["summary"]["BiomedLangV8_PPI_Crystal_Only"]["auroc_mean"] > 0.90
