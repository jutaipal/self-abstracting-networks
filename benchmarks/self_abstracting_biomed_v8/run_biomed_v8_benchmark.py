"""Unified Cross-Biomedicine Integration Benchmark Runner (`run_biomed_v8_benchmark.py`).

Integrates 10 real published biomedical datasets spanning 4 biological scales under ONE
Self-Abstracting Graph Language (`BiomedLangV8`):
  - Experiment A (Scales 1 → 2): Distill Shared PhysChem Macro-Vocabulary strictly on ESOL,
    FreeSolv & Lipophilicity (5,968 mols, zero tox/clinical labels) and evaluate Zero-Shot Macro
    Transfer + Integrated Hybrid across 6 downstream clinical/toxicology endpoints (BBBP, BACE,
    Tox21_SR-MMP, Tox21_NR-AhR, ClinTox_CT_TOX, SIDER_Hepatobiliary) under 5 Murcko splits each!
  - Experiment B (Scales 3 & 4): Apply the EXACT SAME O(E) sparse graph-language operators to
    real PDB 3D proteins (`PROTEINS` 1,113 + `ENZYMES` 600) and the 21,557-gene BioSNAP Human
    PPI Interactome (342,353 physical interactions), plus compute the Cross-Scale Operator Reuse Map!
"""
from __future__ import annotations

import json
import sys
import time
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
from multiscale_bio_graphs_v8 import (
    compute_cross_scale_operator_reuse,
    run_scale3_proteins_and_enzymes,
    run_scale4_human_ppi_interactome,
)


def main() -> None:
    t0 = time.perf_counter()
    device = resolve_device(prefer_cuda=True)

    print(f"=== EXP A (Scales 1 -> 2): Cross-Dataset PhysChem Macro Distillation & Clinical/Tox Transfer ({device}) ===", flush=True)
    exp_a = run_exp_a_cross_biomed_transfer(device, seeds=(42, 43, 44, 45, 46))
    print(f"  Distilled {exp_a['physchem_macro_library']['n_macros']} shared PhysChem macros in {exp_a['physchem_macro_library']['distill_wall_s']}s", flush=True)
    print(f"  Top Shared PhysChem Macros: {exp_a['physchem_macro_library']['macros'][:6]}", flush=True)

    print("\n=== EXP B1 (Scale 3): Real PDB 3D Protein Folds & Enzymes (O(E) Sparse GPU IR, 5-Fold CV) ===", flush=True)
    exp_b1 = run_scale3_proteins_and_enzymes(device)

    print("\n=== EXP B2 (Scale 4): 21,557-Gene Human PPI Interactome Link Discovery (BioSNAP, 3 Seeds) ===", flush=True)
    exp_b2 = run_scale4_human_ppi_interactome(device, seeds=(42, 43, 44))

    op_reuse = compute_cross_scale_operator_reuse(
        exp_a["selected_expr_corpus"],
        exp_b1["selected_expr_corpus"],
        exp_b2["selected_expr_corpus"],
    )
    print("\n=== Cross-Scale Biomedical Operator Reuse Map ===", flush=True)
    for op, cnts in op_reuse.items():
        if sum(cnts.values()) > 0:
            print(f"  {op:12s} | Mol/ClinTox={cnts['small_mol_clinical_tox']:3d} | 3D_Proteins={cnts['protein_3d_folds']:3d} | Human_PPI={cnts['human_ppi_interactome']:3d}", flush=True)

    out_dir = _THIS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "device": str(device),
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "exp_a_clinical_tox_transfer": {
            "physchem_macro_library": exp_a["physchem_macro_library"],
            "endpoints": exp_a["endpoints"],
        },
        "exp_b1_3d_proteins": exp_b1["datasets"],
        "exp_b2_human_ppi": {k: v for k, v in exp_b2.items() if k != "selected_expr_corpus"},
        "cross_scale_operator_reuse": op_reuse,
    }
    with open(out_dir / "biomed_v8_benchmark.json", "w") as f:
        json.dump(payload, f, indent=2)

    lines = ["Scale\tDataset\tArm\tAUROC\tMetric2\tNullFD\tNotes"]
    for ep_nm, ep_d in exp_a["endpoints"].items():
        for arm, s in ep_d["summary"].items():
            lines.append(f"Scale2_ClinTox\t{ep_nm}\t{arm}\t{s['auroc_mean']:.4f}\tAUPRC={s['auprc_mean']:.4f}\t{ep_d['shuffled_real_mol_null_fd_rate']:.4f}\tBrier={s['brier_mean']:.4f};ms={s['wall_ms_mean']:.1f}")
    for ds_nm, ds_d in exp_b1["datasets"].items():
        for arm, s in ds_d["summary"].items():
            lines.append(f"Scale3_3DProtein\t{ds_nm}\t{arm}\t{s['auroc_mean']:.4f}\tAcc={s['acc_mean']:.4f}\t{ds_d['shuffled_null_fd_rate']:.4f}\tms={s['wall_ms_mean']:.1f}")
    for arm, s in exp_b2["summary"].items():
        lines.append(f"Scale4_HumanPPI\tBioSNAP_21557g\t{arm}\t{s['auroc_mean']:.4f}\tAUPRC={s['auprc_mean']:.4f}\t{exp_b2['shuffled_null_fd_rate']:.4f}\tBrier={s['brier_mean']:.4f}")
    with open(out_dir / "LEADERBOARD.tsv", "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nDone in {payload['total_wall_s']:.1f}s -> Saved results/biomed_v8_benchmark.json & LEADERBOARD.tsv", flush=True)


if __name__ == "__main__":
    main()
