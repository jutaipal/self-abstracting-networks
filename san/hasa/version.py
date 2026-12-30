"""Semantic versioning and provenance metadata for H-ASA (`san.hasa.version`)."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Dict, Tuple

HASA_VERSION: str = "0.3.3"
HASA_VERSION_INFO: Tuple[int, int, int] = (0, 3, 3)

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
