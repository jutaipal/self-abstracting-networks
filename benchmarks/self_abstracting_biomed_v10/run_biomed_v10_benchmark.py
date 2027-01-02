"""Unified Benchmark Orchestrator & 6-Scale Biomedical Summary (`run_biomed_v10_benchmark.py`).

Consolidates all 3 `self-abstracting-biomed-v10` experiments (integrating 11 brand-new published
biomedical datasets across 6 biological/clinical scales — from Scale 0 Quantum Chemistry `QM8`
through `ToxCast-617`, `MUV-93k`, `Mutagenicity`, `NCI109`, `DHFR`, `COX2`, `DD`, to Human
Clinical Side Effects `ChSe-Decagon`, Human Disease Genomics `DG-AssocMiner`, and Gene Ontology
`GF-Miner`) into a single reproducible master JSON (`results/biomed_v10_results.json`) with a
global shuffled-label Null FD audit across ALL experimental regimes!"""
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

from quadripartite_human_kg_v10 import run_exp1_quadripartite_human_kg
from quantum_toxcast_muv_v10 import run_exp2_quantum_toxcast_muv
from oncology_genotox_motifs_v10 import run_exp3_oncology_genotox_motifs


def consolidate_biomed_v10_results(
    exp1: Dict[str, Any],
    exp2: Dict[str, Any],
    exp3: Dict[str, Any],
) -> Dict[str, Any]:
    """Assemble master JSON summary + Global Shuffled-Label Null FD Audit across all regimes."""
    null_fd: Dict[str, float] = {}

    # Exp 1: 6 Human Clinical / Genomics KG regimes
    for k, sub_keys in (
        ("task1a_clinical_side_effects", ("transductive_edge_split", "inductive_cold_start_drug")),
        ("task1b_disease_gene_causality", ("transductive_edge_split", "inductive_cold_start_gene")),
        ("task1c_drugbank_dti_gene_ontology", ("transductive_edge_split", "inductive_cold_start_protein")),
    ):
        for sk in sub_keys:
            null_fd[f"KG_{k}_{sk}"] = float(exp1[k][sk]["shuffled_null_fd_rate"])

    # Exp 2A: QM8 Quantum Chemistry (2 endpoints)
    for k, d in exp2["part2a_qm8_quantum"]["endpoints"].items():
        null_fd[k] = float(d["shuffled_null_fd_rate"])

    # Exp 2B: ToxCast-617 (6 biological families)
    for k, d in exp2["part2bc_toxcast_and_wall_bd"]["toxcast_6_families"].items():
        null_fd[f"ToxCast_{k}"] = float(d["shuffled_null_fd_rate"])

    # Exp 2C: Wall B/D (BACE, BBBP, ClinTox)
    for k, d in exp2["part2bc_toxcast_and_wall_bd"]["wall_bd_oof_and_5dialect"].items():
        null_fd[f"WallBD_{k}"] = float(d["shuffled_null_fd_rate"])

    # Exp 2D: MUV-93k Virtual Screening (4 assays)
    for k, d in exp2["part2d_muv_93k_screening"]["assays"].items():
        null_fd[f"MUV_{k}"] = float(d["shuffled_null_fd_rate"])

    # Exp 3: 5 Biomedical Graph Benchmarks (Mutagenicity, NCI109, DHFR, COX2, DD)
    for k, d in exp3["datasets"].items():
        null_fd[f"Graph_{k}"] = float(d["shuffled_null_fd_rate"])

    n_zero = sum(1 for v in null_fd.values() if v == 0.0)
    max_fd = max(null_fd.values()) if null_fd else 0.0

    exp2_clean = {k: v for k, v in exp2.items() if k != "selected_expr_corpus"}
    exp3_clean = {k: v for k, v in exp3.items() if k != "selected_expr_corpus"}

    return {
        "benchmark": "self_abstracting_biomed_v10",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "exp1_quadripartite_human_kg": exp1,
        "exp2_quantum_toxcast_muv": exp2_clean,
        "exp3_oncology_genotox_motifs": exp3_clean,
        "global_null_fd_audit": {
            "n_regimes": len(null_fd),
            "n_zero_fd_regimes": n_zero,
            "max_fd_rate": max_fd,
            "per_regime": null_fd,
        },
    }


def main(reuse_cached: bool = False) -> None:
    res_dir = _THIS_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    p1 = res_dir / "exp1_quadripartite_kg_v10.json"
    p2 = res_dir / "exp2_quantum_toxcast_muv_v10.json"
    p3 = res_dir / "exp3_oncology_genotox_motifs_v10.json"

    if reuse_cached and p1.exists() and p2.exists() and p3.exists():
        exp1 = json.loads(p1.read_text())
        exp2 = json.loads(p2.read_text())
        exp3 = json.loads(p3.read_text())
    else:
        exp1 = run_exp1_quadripartite_human_kg(dev)
        p1.write_text(json.dumps(exp1, indent=2))
        exp2 = run_exp2_quantum_toxcast_muv(dev)
        p2.write_text(json.dumps(exp2, indent=2))
        exp3 = run_exp3_oncology_genotox_motifs(dev)
        p3.write_text(json.dumps(exp3, indent=2))

    master = consolidate_biomed_v10_results(exp1, exp2, exp3)
    master["orchestrator_wall_s"] = round(time.perf_counter() - t0, 1)
    out_p = res_dir / "biomed_v10_results.json"
    out_p.write_text(json.dumps(master, indent=2))
    audit = master["global_null_fd_audit"]
    print(f"Consolidated master v10 results -> {out_p}", flush=True)
    print(f"Global Null FD Audit: {audit['n_zero_fd_regimes']}/{audit['n_regimes']} regimes at 0.0% FD (max={audit['max_fd_rate']:.4f})", flush=True)


if __name__ == "__main__":
    main(reuse_cached=("--consolidate-only" in sys.argv))
