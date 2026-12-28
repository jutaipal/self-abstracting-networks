"""Blind domain-agnostic tests for Universal Abstraction Discovery
(Finite Quotiented Wolfram + Black-Box Derivative Geometry Profiler).
"""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

_SAN_ROOT = Path(__file__).resolve().parent.parent
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))

from adversarial_self_abstractor.abstraction_discovery import (
    profile_blackbox_geometry,
    quotient_operator_catalog,
    rank_abstraction_skeletons,
)
from adversarial_self_abstractor.models_e2e import DilatedSequenceNet, train_expression_model


def test_finite_quotiented_wolfram_collapses_equivalent_operators():
    """Verify behavioral quotienting collapses syntactically distinct but functionally
    equivalent expressions into a compact canonical catalog Q << N."""
    rng = np.random.default_rng(0)
    X = rng.normal(0.0, 1.0, size=(64, 4))

    # 10 syntactic expressions representing only 3 genuinely distinct functions (up to affine gauge)
    ops = {
        "sum": lambda x: x.sum(axis=1),
        "mean": lambda x: x.mean(axis=1),
        "2*sum+3": lambda x: 2.0 * x.sum(axis=1) + 3.0,
        "neg_sum": lambda x: -x.sum(axis=1),
        "l2_sq": lambda x: (x ** 2).sum(axis=1),
        "mean_sq": lambda x: (x ** 2).mean(axis=1),
        "5*l2_sq-1": lambda x: 5.0 * (x ** 2).sum(axis=1) - 1.0,
        "prod01": lambda x: x[:, 0] * x[:, 1],
        "x1*x0": lambda x: x[:, 1] * x[:, 0],
        "zero": lambda x: np.zeros(len(x)),
    }
    res = quotient_operator_catalog(ops, X)
    assert res["n_syntactic"] == 10
    assert res["n_quotient"] == 4, f"Expected 4 distinct behavioral classes, got {res}"
    assert set(res["representatives"]) == {"sum", "l2_sq", "x1*x0", "zero"}


def test_blind_geometry_profiler_identifies_pwm_sigmoid_and_sparse_contacts():
    """Verify zero-domain-label derivative geometry profiler autonomously identifies:
      1. Shift+RC-equivariant local additive Boltzmann template (= PWM) from a trained DNA CNN,
      2. Global rank-1 nonlinear envelope (= 2-state thermodynamic sigmoid),
      3. Sparse pairwise interactions (= 3D residue contacts / epistasis).
    """
    rng = np.random.default_rng(123)
    torch.manual_seed(123)

    # --- Blind Case 1: Trained black-box DNA CNN on shift+RC motif (zero domain labels!) ---
    bases = np.array(list("ACGT"))
    N_dna, L_dna = 360, 48
    seqs = []
    y_dna = np.zeros(N_dna, dtype=np.float32)
    rc_motif = "ATCTTATC"  # RC of GATAAGAT
    for i in range(N_dna):
        s = "".join(rng.choice(bases, size=L_dna))
        if i % 2 == 0:
            p = int(rng.integers(4, L_dna - 12))
            m = "GATAAGAT" if (i % 4 == 0) else rc_motif
            s = s[:p] + m + s[p + 8 :]
            y_dna[i] = 2.0 + rng.normal(0.0, 0.1)
        else:
            y_dna[i] = rng.normal(0.0, 0.1)
        seqs.append(s)

    cnn, _ = train_expression_model(
        DilatedSequenceNet(hidden=24),
        seqs[:260], y_dna[:260], seqs[260:], y_dna[260:],
        epochs=14, batch_size=64, seed=0,
    )
    # Build one-hot tensor (N, 4, L) for positive sequences
    b2i = {b: k for k, b in enumerate("ACGT")}
    X_dna = np.zeros((100, 4, L_dna), dtype=np.float32)
    pos_seqs = [s for i, s in enumerate(seqs) if i % 2 == 0][:100]
    for r, s in enumerate(pos_seqs):
        for j, ch in enumerate(s):
            X_dna[r, b2i[ch], j] = 1.0
    cnn_dev = next(cnn.parameters()).device
    X_dna_t = torch.from_numpy(X_dna).to(cnn_dev)
    cnn.eval()
    prof_dna = profile_blackbox_geometry(lambda x: cnn(x), X_dna_t, window_width=8, seed=0)
    ranked_dna = rank_abstraction_skeletons(prof_dna)
    assert ranked_dna[0]["skeleton_id"] == "shift_flip_local_additive_boltzmann", (
        f"Expected PWM skeleton #1 for DNA CNN, got {ranked_dna[:3]} (profile={prof_dna})"
    )

    # --- Blind Case 2: Global 2-state thermodynamic sigmoid envelope sigma(sum w_i x_i) ---
    C_p, L_p = 4, 24
    W_lin = torch.randn(C_p, L_p) * 0.8
    X_env = torch.randn(80, C_p, L_p) * 0.6

    def _sigmoid_blackbox(x):
        dg = (x * W_lin[None, :, :]).sum(dim=(1, 2))
        return torch.sigmoid(dg)

    prof_env = profile_blackbox_geometry(_sigmoid_blackbox, X_env, window_width=6, n_hess_pairs=12, seed=1)
    ranked_env = rank_abstraction_skeletons(prof_env)
    assert ranked_env[0]["skeleton_id"] == "global_nonlinear_rank1_envelope", (
        f"Expected global rank-1 envelope #1, got {ranked_env[:3]} (profile={prof_env})"
    )

    # --- Blind Case 3: Sparse 2D pairwise contacts (epistasis) ---
    W_add = torch.randn(C_p, L_p) * 0.25
    contact_pairs = [(1, 14), (3, 19), (6, 11)]
    J_pair = [torch.randn(C_p, C_p) * 1.4 for _ in contact_pairs]
    X_sp = torch.randn(80, C_p, L_p) * 0.7

    def _sparse_contact_blackbox(x):
        out = (x * W_add[None, :, :]).sum(dim=(1, 2))
        for (i, j), Jm in zip(contact_pairs, J_pair):
            out = out + torch.einsum("bc,cd,bd->b", x[:, :, i], Jm, x[:, :, j])
        return out

    prof_sp = profile_blackbox_geometry(_sparse_contact_blackbox, X_sp, window_width=6, n_hess_pairs=12, seed=2)
    ranked_sp = rank_abstraction_skeletons(prof_sp)
    assert ranked_sp[0]["skeleton_id"] == "sparse_pairwise_interaction", (
        f"Expected sparse pairwise interaction #1, got {ranked_sp[:3]} (profile={prof_sp})"
    )
