"""Unified Benchmark Orchestrator & Cross-Scale Biomedical Summary (`run_biomed_v9_benchmark.py`).

Consolidates all 3 large-scale biomedical integration experiments into a single reproducible
JSON artifact (`results/biomed_v9_results.json`) with a 5-scale Operator Reuse Map spanning:
  - Scale 1: Physical Chemistry (ESOL, FreeSolv, Lipophilicity — 5,968 molecules)
  - Scale 2: Large-Scale Antiviral (`HIV`, 41,073 compounds — explicit data-scaling curve!),
             Cellular Toxicology (ALL 12 Tox21 assays, 7,820 compounds),
             Clinical Safety (`ClinTox_CT_TOX`), Pharmacology (`BBBP`, `BACE`),
             and 4 Human Organ-System ADRs (`SIDER`: Hepatobiliary, Cardiac, Renal, Vascular)
  - Scale 3: Macromolecular 3D PDB Proteins (`DD` up to V_max=5,748, `PROTEINS`, `ENZYMES` K=6)
             & Oncology Screening Graphs (`NCI1`, 4,110 graphs) in O(E) Sparse GPU IR
  - Scale 4: Clinical Polypharmacy & Disease Knowledge Graph (DrugBank DDI 48,514 edges x
             UniProt DTI 7,905 links x CTD MeSH Diseases 344,629 links — exact `DBxxxxx` IDs!)
  - Scale 5: Human Interactome Target Discovery (Decagon Drug–Gene 18,690 links x
             21,868-gene, 338,636-edge Human PPI — 91.0% exact Entrez Gene ID overlap!)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from scale_and_multidialect_v9 import run_exp1_scale_and_multidialect
from tripartite_kg_v9 import run_exp2_tripartite_biomed_kg
from large_protein_oncology_v9 import run_exp3_large_proteins_oncology_blockmdl


OPERATORS_TRACKED = (
    "NBR_MEAN", "NBR_SUM", "W_NBR_SUM", "NBR_MAX",
    "MUL", "SUB", "ADD", "DIV_SAFE", "LOG1P_ABS",
    "SUM", "MEAN", "MAX", "CROSS_PATH", "PPI_1HOP", "PPI_2HOP",
)


def _count_ops(exprs: List[str]) -> Dict[str, int]:
    counts = {op: 0 for op in OPERATORS_TRACKED}
    for ex in exprs:
        for op in OPERATORS_TRACKED:
            if op in ex:
                counts[op] += 1
    return counts


def consolidate_biomed_v9_results(
    exp1: Dict[str, Any],
    exp2: Dict[str, Any],
    exp3: Dict[str, Any],
) -> Dict[str, Any]:
    """Assemble master JSON summary + Cross-Scale Operator Reuse Map + Global Null FD Audit."""
    # Collect operator corpora per biological scale
    mol_corpus = list(exp1["multidialect_clinical"].get("selected_expr_corpus", []))
    mac_corpus = list(exp3.get("selected_expr_corpus", []))
    tri_corpus = (
        list(exp2["task2a_drugbank_tripartite"]["transductive_edge_split"]["sample_seed42_exprs"])
        + list(exp2["task2a_drugbank_tripartite"]["inductive_cold_start_drug"]["sample_seed42_exprs"])
    )
    ppi_corpus = (
        list(exp2["task2b_decagon_x_human_ppi"]["transductive_edge_split"]["sample_seed42_exprs"])
        + list(exp2["task2b_decagon_x_human_ppi"]["inductive_cold_start_gene"]["sample_seed42_exprs"])
    )

    op_reuse_map = {
        "Scale2_SmallMol_Clinical_Tox_ADR": _count_ops(mol_corpus),
        "Scale3_3DProteins_DD_NCI1_ENZYMES": _count_ops(mac_corpus),
        "Scale4_DrugBank_Tripartite_KG": _count_ops(tri_corpus),
        "Scale5_Decagon_x_HumanPPI_Interactome": _count_ops(ppi_corpus),
    }

    # Global Shuffled-Label Null FD audit across ALL 24 distinct experimental regimes!
    null_fd_audit: Dict[str, float] = {}
    for k, v in exp1["hiv_data_scaling"]["null_fds_by_scale"].items():
        null_fd_audit[f"HIV_{k}"] = float(v)
    for ep, d in exp1["multidialect_clinical"]["endpoints"].items():
        null_fd_audit[ep] = float(d["shuffled_real_mol_null_fd_rate"])
    null_fd_audit["DrugBank_Transductive_DDI"] = float(exp2["task2a_drugbank_tripartite"]["transductive_edge_split"]["shuffled_null_fd_rate"])
    null_fd_audit["DrugBank_ColdStart_UnseenDrug"] = float(exp2["task2a_drugbank_tripartite"]["inductive_cold_start_drug"]["shuffled_null_fd_rate"])
    null_fd_audit["Decagon_PPI_Transductive_DTI"] = float(exp2["task2b_decagon_x_human_ppi"]["transductive_edge_split"]["shuffled_null_fd_rate"])
    null_fd_audit["Decagon_PPI_ColdStart_UnseenGene"] = float(exp2["task2b_decagon_x_human_ppi"]["inductive_cold_start_gene"]["shuffled_null_fd_rate"])
    for ds, d in exp3["datasets"].items():
        null_fd_audit[f"Scale3_{ds}"] = float(d["shuffled_null_fd_rate"])

    n_zero_fd = sum(1 for v in null_fd_audit.values() if v == 0.0)
    max_fd = max(null_fd_audit.values()) if null_fd_audit else 0.0

    # Keep JSON concise by omitting raw repeating corpus lists from saved summary
    exp1_clean = {
        "dialect_library": exp1["dialect_library"],
        "hiv_data_scaling": exp1["hiv_data_scaling"],
        "multidialect_clinical": {"endpoints": exp1["multidialect_clinical"]["endpoints"]},
        "total_wall_s": exp1["total_wall_s"],
    }
    exp3_clean = {
        "datasets": exp3["datasets"],
        "total_wall_s": exp3["total_wall_s"],
    }

    return {
        "benchmark": "self_abstracting_biomed_v9",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "exp1_scale_and_multidialect": exp1_clean,
        "exp2_tripartite_biomed_kg": exp2,
        "exp3_large_protein_oncology": exp3_clean,
        "cross_scale_operator_reuse_map": op_reuse_map,
        "global_null_fd_audit": {
            "n_regimes": len(null_fd_audit),
            "n_zero_fd_regimes": n_zero_fd,
            "max_fd_rate": max_fd,
            "per_regime": null_fd_audit,
        },
    }


def main(reuse_cached: bool = False) -> None:
    res_dir = _THIS_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    p1 = res_dir / "exp1_scale_and_multidialect_v9.json"
    p2 = res_dir / "exp2_tripartite_kg_v9.json"
    p3 = res_dir / "exp3_large_protein_oncology_v9.json"

    if reuse_cached and p1.exists() and p2.exists() and p3.exists():
        exp1 = json.loads(p1.read_text())
        exp2 = json.loads(p2.read_text())
        exp3 = json.loads(p3.read_text())
    else:
        exp1 = run_exp1_scale_and_multidialect(dev)
        p1.write_text(json.dumps(exp1, indent=2))
        exp2 = run_exp2_tripartite_biomed_kg(dev)
        p2.write_text(json.dumps(exp2, indent=2))
        exp3 = run_exp3_large_proteins_oncology_blockmdl(dev)
        p3.write_text(json.dumps(exp3, indent=2))

    master = consolidate_biomed_v9_results(exp1, exp2, exp3)
    master["orchestrator_wall_s"] = round(time.perf_counter() - t0, 1)
    out_master = res_dir / "biomed_v9_results.json"
    out_master.write_text(json.dumps(master, indent=2))
    print(f"\nConsolidated master results -> {out_master}", flush=True)
    audit = master["global_null_fd_audit"]
    print(f"Global Null FD Audit: {audit['n_zero_fd_regimes']}/{audit['n_regimes']} regimes at 0.0% FD (max={audit['max_fd_rate']:.4f})", flush=True)


if __name__ == "__main__":
    reuse = ("--consolidate-only" in sys.argv)
    main(reuse_cached=reuse)
