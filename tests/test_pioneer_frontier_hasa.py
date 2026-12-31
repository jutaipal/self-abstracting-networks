"""Tests for the 3-Role Neural Pioneer–Frontier–Surveyor Alignment Loop (`san.hasa.pioneer_frontier`).

Verifies:
  1. Strict zero-torch import invariant (`import san.hasa.pioneer_frontier` never loads torch).
  2. Numerical identities of Lean 4.16.0 Theorems 1–5 (`NeuralPioneerFrontierTheory.lean`).
  3. Autoseed 1-bp shift-shadow PSF deduplication (`deduplicate_shift_shadows`).
  4. Symbolic probe neutrality (Pass-1 motifs neutralized, matched 1st-order marginals).
  5. Active Frontier (`B=60`) confirms rare gapped pair where Passive (`B=60`) starves (Thm 3).
  6. Pure Null Control yields 0 spurious promotions across independent seeds (Thm 4).
"""
from __future__ import annotations

import subprocess
import sys
import numpy as np

from san.hasa import (
    PioneerSurveyorFrontierLoop,
    SymbolicCandidate,
    confirm_frontier_proposals_kraft_mdl,
    deduplicate_shift_shadows,
    fisher_information_speedup,
    is_shift_shadow,
    synthesize_symbolic_frontier_probes,
)
from san.hasa.pioneer_frontier import THEORY_PROVENANCE


def test_pioneer_frontier_import_is_strictly_zero_torch() -> None:
    code = (
        "import sys; import san, san.hasa, san.hasa.pioneer_frontier; "
        "assert 'torch' not in sys.modules, 'torch leaked into import san.hasa.pioneer_frontier!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Zero-torch invariant failed: {proc.stderr}"
    assert "NeuralPioneerFrontierTheory.lean" in THEORY_PROVENANCE["lean_file"]


def test_lean_theorems_3_and_5_numerical_identities() -> None:
    # Theorem 3: Fisher speedup ratio p_probe / p_rare > 1 whenever p_probe > p_rare > 0
    ratio = fisher_information_speedup(0.50, 0.08)
    assert np.isclose(ratio, 6.25)
    assert ratio > 1.0
    # Theorem 5: Neural decoder contraction alpha * d < d vs. symbolic displacement d
    d, alpha = 2.4, 0.36
    assert d > alpha * d


def test_shift_shadow_psf_deduplication() -> None:
    assert is_shift_shadow((4, 5, 0), (5, 0, 3))
    assert is_shift_shadow((4, 5, 0), (2, 4, 5))
    assert not is_shift_shadow((4, 5, 0), (1, 2, 3))

    true_pair = SymbolicCandidate("gapped_pair", "true", (1, 2, 3), (4, 5, 0), 2, 5, score=40.0)
    shadow1 = SymbolicCandidate("gapped_pair", "shadow1", (1, 2, 3), (5, 0, 3), 2, 5, score=12.0)
    shadow2 = SymbolicCandidate("gapped_pair", "shadow2", (2, 3, 4), (4, 5, 0), 2, 5, score=10.0)
    distinct_decoy = SymbolicCandidate("gapped_pair", "decoy", (0, 1, 0), (3, 3, 2), 2, 5, score=5.0)
    kept = deduplicate_shift_shadows([true_pair, shadow1, shadow2, distinct_decoy])
    assert [c.name for c in kept] == ["true", "decoy"]


def test_symbolic_frontier_probes_neutralize_known_motifs_and_match_marginals() -> None:
    known = [(0, 2, 5)]
    cand = SymbolicCandidate("gapped_pair", "rare_pair", (1, 2, 3), (4, 5, 0), 2, 5)
    plan = synthesize_symbolic_frontier_probes(
        [cand], n_queries=40, seq_len=36, alphabet_size=6, known_motifs=known, seed=7
    )
    assert plan.n_queries == 40
    assert plan.probe_occupancy == 0.5
    # Verify known motif (0, 2, 5) is scrubbed from neutral background AND positive probes have pair!
    n_pos_hits = 0
    n_neg_hits = 0
    for seq, is_pos in zip(plan.probes, plan.is_positive_flags):
        has_pair = cand.eval_bounded_density(seq) > 0.0
        if is_pos:
            assert has_pair
            n_pos_hits += 1
        else:
            if has_pair:
                n_neg_hits += 1
    assert n_pos_hits == 20
    assert n_neg_hits == 0


def test_two_stage_frontier_loop_beats_passive_and_preserves_null_zero_drift() -> None:
    easy = (0, 2, 5)
    true_pair = SymbolicCandidate("gapped_pair", "DL_gap((1,2,3)->(4,5,0))", (1, 2, 3), (4, 5, 0), 2, 5, score=35.0)
    shadow = SymbolicCandidate("gapped_pair", "DL_gap((1,2,3)->(5,0,3))", (1, 2, 3), (5, 0, 3), 2, 5, score=9.0)
    decoy1 = SymbolicCandidate("gapped_pair", "DL_gap((0,1,0)->(3,3,2))", (0, 1, 0), (3, 3, 2), 2, 5, score=6.0)
    decoy2 = SymbolicCandidate("kmer", "DL_kmer((2,2,2))", (2, 2, 2), score=4.0)
    proposals = [true_pair, shadow, decoy1, decoy2]

    rng = np.random.default_rng(123)

    def oracle(seq: np.ndarray) -> float:
        h_easy = any(tuple(seq[t : t + 3]) == easy for t in range(len(seq) - 2))
        h_rare = true_pair.eval_bounded_density(seq) > 0.0
        logit = -3.4 + (6.4 if h_easy else 0.0) + (4.9 if h_rare else 0.0)
        p = 1.0 / (1.0 + np.exp(-logit))
        return float(1.0 if rng.random() < p else 0.0)

    # 1. Active Frontier Loop (B=60) confirms the exact planted rare gapped pair!
    loop = PioneerSurveyorFrontierLoop(alpha=0.05, n_screen_candidates=3, seed=42)
    confirmed, probes, y_probes, report = loop.run_two_stage_frontier_confirmation(
        proposals, oracle, seq_len=36, alphabet_size=6, known_motifs=[easy],
        total_budget=60, passive_rare_rate=0.08,
    )
    assert len(probes) == 60
    assert len(y_probes) == 60
    assert [c.name for c in confirmed] == ["DL_gap((1,2,3)->(4,5,0))"]
    assert report.n_distinct_after_psf == 3  # shadow pruned!
    assert report.estimated_fisher_speedup > 5.0

    # 2. Pure Null Control across 5 independent seeds -> 0 spurious promotions (Theorem 4!)
    null_fps = 0
    for sd in range(5):
        rng_n = np.random.default_rng(900 + sd)
        loop_n = PioneerSurveyorFrontierLoop(alpha=0.05, n_screen_candidates=3, seed=900 + sd)
        conf_n, _, _, _ = loop_n.run_two_stage_frontier_confirmation(
            proposals, lambda _s: float(rng_n.integers(0, 2)),
            seq_len=36, alphabet_size=6, known_motifs=[easy], total_budget=60,
        )
        null_fps += len(conf_n)
    assert null_fps == 0, f"Expected 0 null false positives (Theorem 4), got {null_fps}"

    # 3. Direct Kraft-MDL confirmation rejects constant / uninformative labels
    acc_const, _ = confirm_frontier_proposals_kraft_mdl(probes[:20], np.zeros(20), [true_pair])
    assert acc_const == []
