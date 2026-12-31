"""Semantic versioning and provenance metadata for H-ASA (`san.hasa.version`)."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Dict, Tuple

HASA_VERSION: str = "1.0.0-rc1"
HASA_VERSION_INFO: Tuple[int, int, int] = (1, 0, 0)

HASA_CHANGELOG: Dict[str, str] = {
    "0.1.0": (
        "Initial external H-ASA architecture (Tier 0/1/2/3 outside inner SANSession) + "
        "ParallelEKITheory.lean (10 Lean 4 theorems)."
    ),
    "0.2.0": (
        "Recursive SelfAbstractingDirector + DirectorCritic + MatchedDecoyRepresentationSpecialist + "
        "FormulationSpecialist + ParetoParentConsolidator + HASADirectingTheory.lean (8 Lean 4 theorems)."
    ),
    "0.3.0": (
        "Goal-oriented oblique ExperimentalDirectionHead (exact 0.5-bit real-Gaussian scale, "
        "Attia et al. Thm 3.3 target operators, exact finite-menu solver 0/400 audit regret, "
        "cross-fitted null-calibrated empirical projection, Weitzman Pandora's Box horizon ranking, "
        "Pareto prior-vs-uncertainty diagnosis), AdaptiveExplorationController (probe-confirm-reconsider), "
        "HorizonExplorationTheory.lean (10 Lean 4 theorems), and FirstPrinciplesLayer1Theory.lean (7 Lean 4 theorems)."
    ),
    "0.3.1": (
        "Direct opt-in `future_direction_head` hook on `HASAOrchestrator` populating `HASARunReport.future_directions` "
        "from live post-run champion diagnostics, plus mandatory Future Directions guidance in `REPORT_STYLE_GUIDE.md`."
    ),
    "0.3.2": (
        "Opt-in GIGO & false-theorem skepticism guards across H-ASA: `eki_resistance_bits`, "
        "`maintain_prior_independent_shadow`, `enable_active_doubt` (worst-subgroup veto + leave-one-out EKI eviction) "
        "on `MissionSpec`/`Tier0Gatekeeper`, `prior_resistance`/`enable_active_doubt` on `AdaptiveExplorationController`, "
        "and `assumed_prior_resistance`/`update_source_trust` on `ExperimentalDirectionHead`."
    ),
    "0.3.3": (
        "Promoted Tier-0 GIGO & false-theorem guards to standard defaults on `MissionSpec` "
        "(`eki_resistance_bits=2.0`, `maintain_prior_independent_shadow=True`, `enable_active_doubt=True`, "
        "`max_worst_group_regret_vs_shadow=0.20`; measured +2.6 ms/cycle at N=10,000, zero extra model fits)."
    ),
    "0.4.0": (
        "Resolved all four H-ASA abstraction failures exposed by blind biophysics audits: "
        "(1) Crystal cold-start starvation fixed via permutation-equivariant, Kraft-gated "
        "`SANSession.warm_start_physical_basis()` + James-Stein damped Tier 3 `CrystalFluidConsolidator` "
        "(Crystal earns 15% weight on locked MegaScale test0, beating ParallelEKI_Only_NoASA with p=0.982); "
        "(2) WT-identity-free State-Function abstraction (`SymbolicStatePotential`, `NeuralStatePotential`, "
        "`build_all_pairs_site_dataset`, exact `tobit_nll_and_grad`, mutant-pair 2*sigma^2 variance, and "
        "zero-intercept symmetry-preserving `ParallelEKIScoutWorker`/`CrystalFluidConsolidator`) achieving exact "
        "0.000 selfBias and 0.000 antisym while strictly beating asymmetric flat MLP MAE; "
        "(3) Residual hypersphere artifact discovery (`discover_residual_artifacts_hypersphere`) + training-only "
        "assay/surface nuisance factorization (`NuisanceFactorizedModel`) dropped cleanly at inference, reversing "
        "MegaScale->Domainome negative transfer (+0.130 Spearman rho) to beat zero-shot ESM-2 650M across all 522 domains; "
        "(4) Exact Law-of-Total-Variance ensemble uncertainty (`law_of_total_variance_sigma`) replacing epistemic-only "
        "spread in `ParallelEKIScoutWorker` and `CrystalFluidConsolidator` (slashing NLL from 18.10 to 1.34 bits and "
        "raising DetAUROC from 0.655 to 0.835 on locked test0)."
    ),
    "0.5.0": (
        "Unified H-ASA v0.4.0 with the Red Plenty / Kantorovich-Novozhilov / Reversible Abstractor / "
        "Pioneer-Frontier / DeepLIFT+Confounder stack and SANSession BUG-001..004 fixes (binary logistic/BCE, "
        "autonomous square/abs/abs_diff/marginality-guarded hinge_pos, feature_units guard). Added continuous-regression "
        "group-robust Kantorovich mixing (`fit_kantorovich_continuous_mixer`) wired into Tier 3 "
        "`CrystalFluidConsolidator(groups_screen=...)` and made torch/scipy imports strictly lazy inside "
        "`san.hasa.state_potential` so `import san.hasa` remains zero-torch and zero-scipy (95/95 tests green)."
    ),
    "0.5.1": (
        "Addressed three real-world gaps exposed by the blind Mission 2 v0.5.0 protein stability audit: "
        "(1) Added native `StatePotentialASAWorker` (Tier 2A Crystal backed by `SymbolicStatePotential`) so "
        "exact 0.000-symmetry Crystal pillars pass Tier 0 natively on Cycle 1 and anchor the zero-EKI shadow; "
        "(2) Fixed homoscedastic fallback dilution in `law_of_total_variance_sigma` via sign-symmetric "
        "heteroscedastic sibling-informed variance proxies for pillars with `sigma_fn=None` (cutting blind "
        "test_locked NLL by -0.072 bits from 1.448 to 1.375b and restoring Cov90 from 0.873 to 0.900); "
        "(3) Added collinearity / universal-signal-theft guard (`orthogonalize_collinear_nuisance=True`, "
        "`max_collinearity_r2=0.75`, `collinearity_report_`) to `NuisanceFactorizedModel` (99/99 tests green)."
    ),
    "1.0.0-rc1": (
        "Unified Release Candidate 1 consolidating `unified-self-abstractor-api` + `san-primitives-lens-compose` "
        "(BUG-007..017: 2D spatial primitives, implicit laws, Log/Reciprocal lenses, multiclass session, robust "
        "Huber/Winsorized screening, NaN-safe medians) + `h-asa-recursive-director` (H-ASA v0.5.1: StatePotentialASAWorker, "
        "sibling-informed LTV proxy, collinearity-guarded NuisanceFactorizedModel) with zero-torch/zero-scipy "
        "top-level imports. Added Tier-0 radial-stretch out-of-support extreme-tail blowup guard "
        "(`enable_oos_tail_guard=True`, `oos_stretch_factor=2.5`, `max_oos_amplification=10.0`) catching unclipped "
        "super-quadratic/exponential/pole blowups outside `val_confirm` while preserving linear, clipped, quadratic, "
        "logarithmic, and inverse-square laws."
    ),
}


def hasa_version_banner() -> Dict[str, Any]:
    """Return machine-readable H-ASA version and git provenance for experiment JSON logs."""
    git_sha = None
    try:
        repo_root = Path(__file__).resolve().parents[2]
        git_sha = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        git_sha = None
    return {
        "hasa_version": HASA_VERSION,
        "hasa_version_info": list(HASA_VERSION_INFO),
        "git_commit": git_sha,
    }
