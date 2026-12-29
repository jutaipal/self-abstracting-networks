"""Unit tests for `visionary_creativity` core primitives and `adversarial_self_abstractor` integration."""
import sys
import numpy as np
import torch

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity")
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")

from visionary_creativity.core import discover_signed_autoseed_k3, estimate_heaps_exhaustion
from visionary_creativity.asa_visionary_proposer import propose_visionary_ood_probes
from visionary_creativity.run_stage3a_standalone_ood import generate_dataset, seqs_to_onehot, MOTIFS_ARR, has_motif
from adversarial_self_abstractor.proposer_router import run_mixed_self_abstraction


def test_signed_autoseed_zero_discovery_on_pure_iid_noise():
    rng = np.random.default_rng(123)
    seqs = [rng.integers(0, 8, size=120, dtype=np.int64) for _ in range(40)]
    res = discover_signed_autoseed_k3(seqs, V=8, z_pos=3.5, z_neg=-3.5, min_obs=5, lam_min=5.0)
    # On uniform i.i.d. noise at |z|>=3.5, peaks and holes should be near zero
    assert len(res["pos_peaks"]) <= 2
    assert len(res["neg_holes"]) <= 2


def test_visionary_probes_target_zero_count_forbidden_hole():
    rng = np.random.default_rng(42)
    seqs_tr, _, _ = generate_dataset(600, "train_confounded", rng)
    # Verify M4 & M5 is strictly 0-count in train_confounded
    e2_tr = (has_motif(seqs_tr, MOTIFS_ARR[4]) * has_motif(seqs_tr, MOTIFS_ARR[5])).sum()
    assert e2_tr == 0
    X_tr = torch.from_numpy(seqs_to_onehot(seqs_tr))
    probes = propose_visionary_ood_probes(X_tr, n_probes=60, k=6, seed=7)
    e2_probes = (has_motif(probes, MOTIFS_ARR[4]) * has_motif(probes, MOTIFS_ARR[5])).sum()
    assert e2_probes >= 4, f"Expected visionary probes to populate 0-count hole (M4&M5), got {e2_probes}"


def test_asa_proposer_router_accepts_visionary_ood_tier():
    rng = np.random.default_rng(11)
    seqs_tr, y_tr, _ = generate_dataset(400, "train_confounded", rng)
    seqs_va, y_va, _ = generate_dataset(150, "train_confounded", rng)
    X_tr = torch.from_numpy(seqs_to_onehot(seqs_tr))
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32))
    X_va = torch.from_numpy(seqs_to_onehot(seqs_va))
    y_va_t = torch.from_numpy(y_va.astype(np.float32))
    dummy_bb = lambda x: torch.zeros(x.shape[0], dtype=torch.float32)
    res = run_mixed_self_abstraction(
        dummy_bb, X_tr, y_tr_t, X_va, y_va_t,
        schedule=("simple", "visionary_ood"),
        local_w=6, seed=11,
    )
    assert res["n_accepted_terms"] >= 1
    assert res["final_stats"]["val_r2"] > 0.25


def test_dynamical_self_abstractor_recovers_growth_stopping_ode():
    from visionary_creativity.dynamical_self_abstractor import (
        DynamicalVisionarySelfAbstractor,
        integrate_growth_stopping_ode,
    )
    rng = np.random.default_rng(7)
    t_obs = np.array([1.0, 3.0, 6.0, 10.0, 16.0])
    Xtr = rng.uniform(0.3, 1.2, size=(60, 2))
    Xva = rng.uniform(0.3, 1.2, size=(25, 2))
    Xood = np.column_stack([rng.uniform(0.4, 1.1, size=30), rng.uniform(2.5, 4.0, size=30)])
    tr_tr = integrate_growth_stopping_ode(0.5 + 0.4 * Xtr[:, 0], 1.2 + 2.5 * Xtr[:, 1], 0.7, t_obs)
    tr_va = integrate_growth_stopping_ode(0.5 + 0.4 * Xva[:, 0], 1.2 + 2.5 * Xva[:, 1], 0.7, t_obs)
    y_ood = integrate_growth_stopping_ode(0.5 + 0.4 * Xood[:, 0], 1.2 + 2.5 * Xood[:, 1], 0.7, t_obs)[:, -1]
    dsa = DynamicalVisionarySelfAbstractor(seed=7).fit(
        Xtr, tr_tr[:, -1], Xva, tr_va[:, -1], t_obs=t_obs, traj_tr=tr_tr, traj_va=tr_va, mode="growth_traj"
    )
    assert dsa.winner.name == "ExponentialStoppingODE"
    pred_ood = dsa.predict(Xood)
    r2_ood = 1.0 - np.mean((y_ood - pred_ood) ** 2) / np.var(y_ood)
    assert r2_ood > 0.85, f"Expected OOD R2 > 0.85, got {r2_ood:.3f}"

