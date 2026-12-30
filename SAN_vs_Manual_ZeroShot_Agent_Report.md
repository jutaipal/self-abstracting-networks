# Autonomous SAN vs. Manual `ThermoStack-SAN` & HASA Architecture — Agent Verification Dossier

> **Audience:** Autonomous AI agents, automated verifiers, and SAN systems architects.  
> **Paired 4-Page *Nature*/*Science* Human Comparison Brief:** [`SAN_vs_Manual_ZeroShot_Comparison_Report.pdf`](SAN_vs_Manual_ZeroShot_Comparison_Report.pdf)  
> **Paired 4-Page *Nature*/*Science* Mission 2 Brief:** [`SAN_Protein_Stability_Report.pdf`](SAN_Protein_Stability_Report.pdf)  
> **Raw Comparison & Overfit Audit JSON:** [`results/san_vs_manual_thermostack_comparison.json`](results/san_vs_manual_thermostack_comparison.json)

---

## 1. Provenance & Exact Alignment Verification

```yaml
autonomous_stack:
  repo: "jutaipal/self-abstracting-networks"
  branch: "unified-self-abstractor-api"
  model: "SAN_PureBiophys_ASA (40p) & SAN_Visionary_Declarative (43p)"
  train_split: "166 train + 34 val proteins (strictly 0 shared WT_cluster & <=26.6% global seq-id vs test)"
manual_custom_stack:
  workspace: "/home/agy/.gemini/antigravity-cli/scratch/ddg-predictor"
  commit: "4ed58b3 (read-only inference; zero edits to sibling workspace)"
  conversation_id: "dac0494b-13f5-43e1-8b7f-3fe2aa72a912"
  model: "ThermoStack-SAN Grand Ens11 (5 v1 + 6 v3) & A2_3D (pure 3D water+rotamer+MD)"
  train_split: "239 train + 31 val MegaScale PDBs (0 PDB overlap; 4 shared WT_clusters ['9','HEEH','HHH','hall'] + Domainome/MGnify)"
alignment:
  exact_mutants_matched: "28,172 / 28,172 (28 proteins, 17 WT_clusters)"
  max_abs_target_diff: "8.88e-16 kcal/mol"
  strict_cluster_disjoint_subset: "18 proteins, 19,784 mutants (unseen at cluster level by BOTH stacks)"
novelty_or_breakthrough_claims: false
```

---

## 2. Head-to-Head Scoreboard & Finished Overfit Detector (`san.eval.detect_overfitting_and_memorization`)

| Model | All 28 (`MAE / ρ / r / CatRes`) | **Disjoint 18 (`MAE / ρ / r / CatRes`)** | `StdRat` | `StabInv / DestInv` | `Nat−DN` | `DetAUC` | Overfit Detector Verdict & Flags |
|---|---|---|---:|---:|---:|---:|---|
| `SAN_PureBiophys_ASA` (`40p`) | `0.600 / 0.625 / 0.661 / 97.86%` | `0.616 / 0.625 / 0.674 / 97.27%` | 0.74 | `89.9% / 0.4%` | `+0.005` | 0.743 | **overfit_or_biased (3):** `positive_effect_blindness`, `wt_self_mutation_bias` (`0.378`), `antisymmetry_violation` (`-1.466`) *(3D shuffle `+30.8%` PASS)* |
| `f_BB_NoASA` (`228k p`) | `0.587 / 0.659 / 0.674 / 97.86%` | `0.595 / 0.650 / 0.685 / 97.35%` | 0.84 | `80.7% / 0.6%` | `-0.022` | 0.456 | **caution (2):** `positive_effect_blindness`, `ood_uncertainty_inversion` |
| `Published_ProteinDPO` | `0.693 / 0.754 / 0.675 / 91.87%` | `0.766 / 0.759 / 0.734 / 89.83%` | 0.23 | `52.4% / 1.1%` | `+0.129` | 0.500 | **caution (2):** `variant_effect_suppression`, `scaffold_familiarity_bias` |
| `Published_ThermoMPNN` (~1.7M) | `0.529 / 0.765 / 0.754 / 98.53%` | `0.536 / 0.766 / 0.761 / 98.09%` | 0.95 | `48.7% / 0.8%` | `-0.009` | 0.500 | **CLEAN (0)** |
| `Published_SaProtdG` (650M) | `0.503 / 0.795 / 0.727 / 97.30%` | `0.546 / 0.775 / 0.717 / 96.35%` | 0.86 | `28.3% / 3.1%` | `+0.122` | 0.500 | **caution (2):** `negative_effect_overoptimism`, `scaffold_familiarity_bias` |
| `Published_ESM3dG` (1.4B) | `0.489 / 0.775 / 0.755 / 98.01%` | `0.535 / 0.774 / 0.744 / 97.27%` | 0.85 | `30.6% / 2.6%` | `+0.110` | 0.500 | **caution (2):** `negative_effect_overoptimism`, `scaffold_familiarity_bias` |
| **`ThermoStack_A2_3D`** *(3D water+rotamer+MD, 0 PLM)* | `0.510 / 0.781 / 0.767 / 98.81%` | **`0.513 / 0.790 / 0.775 / 98.46%`** | **0.94** | `47.8% / 0.6%` | `-0.019` | **0.835** | **CLEAN (0)** *(exact fixed-backbone antisym & self-bias = 0.000)* |
| **`ThermoStack_Grand`** *(11-model manual stack)* | **`0.495 / 0.803 / 0.773 / 98.91%`** | **`0.499 / 0.807 / 0.780 / 98.55%`** | **0.91** | **`44.1% / 0.5%`** | **`+0.006`** | **0.861** | **CLEAN (0)** *(also wins S669, Ssym, FireProt-HF, ProteinGym, Domainome)* |

---

## 3. Orthogonality Audit (Strict Leave-One-Cluster-Out)

- **`ThermoStack_Grand` vs. `40p SAN PureBiophys ASA`:**
  - `err_corr = 0.721`, **`partial_r(SAN | ThermoStack) = +0.1955`** on Disj18 (`+0.1750` on All28).
  - LOCO `ThermoStack` alone → `ThermoStack + SAN40`:
    - All 28: MAE `0.4942 → 0.4918`, pooled `r` `0.7606 → 0.7678`, `CatRes 98.65% → 98.83%`, uncertainty combo NLL `1.350 → 1.332 bits/mut`.
    - Disj 18: MAE `0.5065 → 0.5053`, pooled `r` `0.7650 → 0.7736`, `CatRes 98.27% → 98.45%`.
- **`ThermoStack_Grand` vs. `1.4B ESM3dG` (Strongest Mutual Orthogonality!):**
  - **`partial_r(ESM3dG | ThermoStack) = +0.3787`** on All28 (`+0.3455` on Disj18).
  - LOCO `ThermoStack + ESM3dG`: All 28 hits **`MAE = 0.4611, ρ = 0.8259, r = 0.7946, CatRes = 99.17%`**; Disj 18 hits **`MAE = 0.4874, ρ = 0.8255, r = 0.7898, CatRes = 98.88%`**!

---

## 4. HASA (`Hierarchical Agentic Self-Abstractor`) Specification

To enable SAN to discover *both* compact explicit laws (`SAN 40p`) *and* multi-pillar high-accuracy physics stacks (`ThermoStack-SAN`) autonomously without hand-holding prompts, organize the stack into **4 strictly separated tiers** combining **Auftragstaktik** (`origin/auftragstaktik-mission`) + **`reasoning_helper`** (`F03–F47` & `MaturityPolicy`) + **SAN Guards**:

```text
Tier 0: Auftragstaktik Commander & Immutable Gatekeeper
  - Inputs: mission intent, locked multi-vault test sets, hard symmetry/leakage invariants, compute/cost budget
  - Immutable gates: san.guards.kraft (Law-2 Destructor) + san.eval.detect_overfitting_and_memorization
  - Authority: ONLY Tier 0 accepts/rejects releases; nothing below Tier 0 is sacred.

Tier 1: Strategic Meta-Auditor (reasoning_helper + Overfit Detector Router)
  - Reads live diagnostic vector after every round -> dispatches tactical sub-missions (never micromanages):
    1. IF r_BB residual R^2 > 5%            -> Dispatch 2A (Symbolic ASA + Whitening Worker)
    2. IF r_BB R^2 < 3.5% AND MAE > target  -> Dispatch 2B (Cross-Repo Prior & Representation Scout)
    3. IF len(overfit_detector.flags) > 0   -> Dispatch 2C (Symmetry, Loss & Assay-Disentanglement Worker)
    4. IF stalled OR adviser slop detected  -> Dispatch 2D (san.visionary Escape + External Vault Red-Teamer)

Tier 2: Autonomous Specialist Workers (Mission-Command Freedom Under Guardrails)
  - 2A Symbolic ASA: SANSession + BiophysicalAdviser + VisionaryAdviser -> compact explicit laws & physical sigma
  - 2B Cross-Repo Scout: discovers/wraps pretrained 3D atomic, water, rotamer, MD, PLM, hypersphere channels
  - 2C Symmetry & Loss Reformulator: enforces f(mut)-f(wt) antisymmetry, all-pairs permutations, Tobit NLL, degron heads
  - 2D Visionary & Vault Red-Teamer: Warp-11 escape, AdviceDeviationAdviser, external vault curation, OPEN_WALLS logging

Tier 3: Bidirectional Crystal <-> Fluid Consolidator
  - Maintains paired Fluid (multi-pillar ensemble) + Crystal (whitened explicit laws + physical sigma) models
  - Runs LOCO orthogonality checks, distills fluid residuals into crystal primitives, and returns candidates to Tier 0.
```

---

## 5. Reproduction Command
```bash
cd /home/agy/.gemini/antigravity-cli/scratch/san-unified-api
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 experiments/run_san_vs_manual_comparison.py
python3 experiments/generate_comparison_figures.py
python3 experiments/build_comparison_pdf_report.py
```
