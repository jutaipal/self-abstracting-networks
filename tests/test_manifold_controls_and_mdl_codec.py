"""Tests for Stage 34 unified API additions:
  - `san.visionary.SigmaInvControlProjector` (`RELAX` dial, stress cut, JSON roundtrip)
  - `san.visionary.OrthogonalCraftAxisOperator` (`LIVE!/HAND-MADE!` zero primary drift)
  - `san.hasa.DualAutoseedNodeRegistry` (reversible MDL-gated online ingestion & bit attribution)
  - `san.hasa.dudkin_ershov_hierarchy_mdl_select` (flat vs structured stopping rule)
  - Zero-Torch / zero-SciPy import isolation.
"""
from __future__ import annotations

import subprocess
import sys
import numpy as np
import pytest

from san.visionary import (
    ControlProjectionResult,
    OrthogonalCraftAxisOperator,
    SigmaInvControlProjector,
)
from san.hasa import (
    BitAttributionCertificate,
    DualAutoseedNodeRegistry,
    HierarchyMDLSelection,
    OnlineNodeIngestionDecision,
    dudkin_ershov_hierarchy_mdl_select,
)


def test_sigma_inv_control_projector_cuts_stress_and_respects_relax():
    rng = np.random.default_rng(7)
    N, D = 160, 8
    # Correlated feature cloud with strong coupling between dims 0 and 1
    lat = rng.normal(size=(N, 3))
    W = np.array([
        [1.4, 0.1, 0.0],
        [1.3, 0.2, 0.0],
        [0.0, 1.2, 0.2],
        [0.0, 1.0, -0.3],
        [0.2, 0.0, 1.3],
        [-0.3, 0.1, 1.1],
        [0.1, -0.2, 0.2],
        [0.0, 0.1, -0.1],
    ])
    Z = lat @ W.T + 0.12 * rng.normal(size=(N, D))
    # 3 coupled steering axes including a high-stress conflicting pair (dim 0 - dim 1)
    B = np.zeros((D, 3))
    B[0, 0] = 1.0; B[1, 0] = -1.0  # anti-correlated with manifold ridge -> high Σ⁻¹ stress!
    B[2, 1] = 1.0; B[3, 1] = 0.4
    B[4, 2] = 1.0; B[5, 2] = -0.6
    B /= np.linalg.norm(B, axis=0, keepdims=True)

    proj = SigmaInvControlProjector(
        ridge=0.05,
        radius_cap=1.8,
        bounds_low=[-1.0, -1.0, -1.0],
        bounds_high=[1.0, 1.0, 1.0],
        control_names=["c0", "c1", "c2"],
    ).fit(Z, B, center=[0.0, 0.0, 0.0])

    u_extreme = [1.0, 0.9, -0.9]
    res_lock = proj.project(u_extreme, relax=0.0)
    res_mid = proj.project(u_extreme, relax=0.5)
    res_raw = proj.project(u_extreme, relax=1.0)

    assert isinstance(res_lock, ControlProjectionResult)
    assert res_lock.locked_manifold is True
    assert res_raw.locked_manifold is False
    assert np.allclose(res_raw.u_eff, u_extreme, atol=1e-9)
    assert res_lock.stress_eff <= (1.8 ** 2) + 1e-4
    assert res_lock.stress_eff < res_mid.stress_eff < res_raw.stress_eff
    assert res_lock.stress_cut_pct > 20.0

    # JSON serialization roundtrip preserves exact projection
    proj2 = SigmaInvControlProjector.from_dict(proj.to_dict())
    res_lock2 = proj2.project(u_extreme, relax=0.0)
    assert np.allclose(res_lock2.u_eff, res_lock.u_eff, atol=1e-4)


def test_orthogonal_craft_axis_zero_primary_drift():
    rng = np.random.default_rng(19)
    N, D = 120, 10
    Z = rng.normal(size=(N, D))
    # Primary axis along dim 0; craft score driven primarily by dims 4 & 5 with slight bleed into dim 0
    Z[:, 1] = 0.7 * Z[:, 0] + 0.5 * rng.normal(size=N)
    craft_scores = 0.8 * Z[:, 4] - 0.6 * Z[:, 5] + 0.25 * Z[:, 0] + 0.1 * rng.normal(size=N)
    v_primary = np.zeros(D); v_primary[0] = 1.0

    op = OrthogonalCraftAxisOperator(standardize=True).fit(Z, craft_scores, primary_dir=v_primary)
    assert 60.0 < op.raw_angle_to_primary_deg_ < 90.0
    assert abs(op.orth_angle_to_primary_deg_ - 90.0) < 1e-6

    z0 = Z[3].copy()
    z_out, metrics = op.apply(z0, amount=1.5)
    assert metrics["primary_coord_drift"] < 1e-12
    assert np.linalg.norm(z_out - z0) > 0.5


def test_dual_autoseed_node_registry_mdl_gate_rollback_and_attribution():
    rng = np.random.default_rng(101)
    A = 12
    # Two clean baseline Markov styles: G1 prefers low tokens (0..3), G2 prefers mid tokens (4..7)
    def sample_chain(tokens_pool, length=64):
        seq = [int(rng.choice(tokens_pool))]
        for _ in range(length - 1):
            if rng.random() < 0.78:
                nxt = tokens_pool[(tokens_pool.index(seq[-1]) + 1) % len(tokens_pool)] if seq[-1] in tokens_pool else int(rng.choice(tokens_pool))
            else:
                nxt = int(rng.choice(tokens_pool))
            seq.append(nxt)
        return seq

    seqs_g1 = [sample_chain([0, 1, 2, 3]) for _ in range(20)]
    seqs_g2 = [sample_chain([4, 5, 6, 7]) for _ in range(20)]
    reg = DualAutoseedNodeRegistry(alphabet_size=A).fit(
        seqs_g1 + seqs_g2,
        ["G1"] * len(seqs_g1) + ["G2"] * len(seqs_g2),
    )
    assert reg.node_ids == ("G1", "G2")

    # 1. Redundant sample from G1 should NOT spawn a new node in auto mode (merges into G1!)
    redundant_seq = sample_chain([0, 1, 2, 3], length=64)
    dec_dup = reg.ingest_sequence(redundant_seq, name="dup_g1", mode="auto")
    assert isinstance(dec_dup, OnlineNodeIngestionDecision)
    assert dec_dup.action == "merged"
    assert dec_dup.passed_mdl_gate is False
    assert dec_dup.node_id == "G1"
    assert len(reg.node_ids) == 2

    # 2. Genuinely novel regime using unused tokens (8, 9, 10, 11) MUST pass MDL gate & spawn U1!
    novel_seq = sample_chain([8, 9, 10, 11], length=64)
    dec_new = reg.ingest_sequence(novel_seq, name="novel_style", mode="auto")
    assert dec_new.passed_mdl_gate is True
    assert dec_new.delta_mdl_bpt < 0.0
    assert dec_new.action == "spawned"
    assert dec_new.node_id == "U1"
    assert reg.node_ids == ("G1", "G2", "U1")

    # 3. Exact Bit-Level Attribution Certificate on a held-out G1 sequence:
    #    Single peer attribution is tiny (< 5% of total), while community G1 carries strong positive bits!
    test_g1 = sample_chain([0, 1, 2, 3], length=64)
    cert = reg.compute_bit_attribution(test_g1, community_id="G1")
    assert isinstance(cert, BitAttributionCertificate)
    assert cert.community_delta_bits > 2.0
    assert cert.community_delta_bits > 5.0 * cert.max_abs_single_bits
    assert cert.max_single_share_pct < 5.0
    assert cert.low_ic_memorization_free is True

    # 4. Strict reversibility: rolling back U1 restores the exact 2-node registry
    assert reg.rollback_node("U1") is True
    assert reg.node_ids == ("G1", "G2")
    assert reg.rollback_node("G1") is False  # base community protected


def test_dudkin_ershov_hierarchy_mdl_select_distinguishes_flat_vs_structured():
    rng = np.random.default_rng(2026)
    A = 12

    # Case 1: Single flat regime (all sequences drawn from identical transition table)
    # Dudkin–Ershov / MDL stopping rule MUST keep K=1 (not pay wasted log2(K) headers!).
    flat_Z = rng.normal(size=(36, 4))
    flat_seqs = [[int(rng.integers(0, A)) for _ in range(48)] for _ in range(36)]
    sel_flat = dudkin_ershov_hierarchy_mdl_select(
        flat_Z, flat_seqs, alphabet_size=A, K_candidates=(1, 2, 3, 6), nested_pair=(2, 6), k_nn=6, seed=42
    )
    assert isinstance(sel_flat, HierarchyMDLSelection)
    assert sel_flat.optimal_K == 1
    assert sel_flat.should_split_from_flat is False

    # Case 2: 3 genuinely distinct feature + token grammar regimes
    # Dudkin–Ershov / MDL stopping rule MUST beat K=1 and split (optimal_K == 3)!
    pools = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    centers = [np.array([3.0, 0.0, 0.0, 0.0]), np.array([0.0, 3.0, 0.0, 0.0]), np.array([0.0, 0.0, 3.0, 0.0])]
    Z_rows, S_rows = [], []
    for c_idx in range(3):
        pool = pools[c_idx]
        for _ in range(14):
            Z_rows.append(centers[c_idx] + 0.35 * rng.normal(size=4))
            seq = [pool[0]]
            for _t in range(47):
                if rng.random() < 0.85:
                    seq.append(pool[(pool.index(seq[-1]) + 1) % len(pool)])
                else:
                    seq.append(int(rng.choice(pool)))
            S_rows.append(seq)
    sel_struct = dudkin_ershov_hierarchy_mdl_select(
        np.vstack(Z_rows), S_rows, alphabet_size=A, K_candidates=(1, 2, 3, 6), nested_pair=(3, 6), k_nn=8, seed=42
    )
    assert sel_struct.should_split_from_flat is True
    assert sel_struct.optimal_K == 3
    assert sel_struct.delta_vs_k1_bpt < -0.02
    assert sel_struct.nested_bpt is not None and sel_struct.nested_bpt < sel_struct.k1_bpt


def test_zero_torch_and_scipy_import_isolation():
    code = (
        "import sys; "
        "from san.visionary import SigmaInvControlProjector, OrthogonalCraftAxisOperator; "
        "from san.hasa import DualAutoseedNodeRegistry, dudkin_ershov_hierarchy_mdl_select; "
        "assert 'torch' not in sys.modules; "
        "assert 'scipy' not in sys.modules; "
        "assert 'sklearn' not in sys.modules; "
        "print('CLEAN')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "CLEAN" in res.stdout
