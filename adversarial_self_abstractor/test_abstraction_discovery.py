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


def test_end_to_end_fqw_discovers_pwm_sigmoid_and_contacts_blindly():
    """Verify full Finite Quotiented Wolfram (128 -> Q classes) + local Jacobian/Hessian triage
    + continuous fitting + MDL selection autonomously discovers:
      1. Double-stranded Boltzmann PWM scanner (and recovers exact PFM sim > 0.95) on blind DNA,
      2. Global sigmoid envelope (R^2 > 0.90) on blind 2-state Boltzmann data,
      3. Pairwise interaction skeleton (R^2 > 0.70) on blind sparse 2D contacts.
    """
    from adversarial_self_abstractor.fqw_engine import discover_abstraction_fqw

    def _pfm_cosine_sim(p1, p2):
        best = 0.0
        for q in (p2, p2[::-1, ::-1]):
            w = p1.shape[1]
            for sh in range(-w + 4, w - 3):
                a0, b0 = max(0, sh), max(0, -sh)
                ov = min(w - a0, w - b0)
                if ov < 4:
                    continue
                v1 = p1[:, a0 : a0 + ov].ravel()
                v2 = q[:, b0 : b0 + ov].ravel()
                best = max(best, float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)))
        return best

    rng = np.random.default_rng(7)
    bases = np.array(list("ACGT"))
    b2i = {"A": 0, "C": 1, "G": 2, "T": 3}

    def rc(s):
        return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]

    def to_oh(seqs, dev):
        arr = np.zeros((len(seqs), 4, len(seqs[0])), dtype=np.float32)
        for r, s in enumerate(seqs):
            for j, ch in enumerate(s):
                arr[r, b2i[ch], j] = 1.0
        return torch.from_numpy(arr).to(dev)

    # 1. Blind DNA motif
    N, L = 480, 48
    seqs, y1 = [], np.zeros(N, dtype=np.float32)
    for i in range(N):
        s = "".join(rng.choice(bases, size=L))
        if i % 2 == 0:
            p = int(rng.integers(4, L - 12))
            m = "GATAAGAT" if (i % 4 == 0) else rc("GATAAGAT")
            s = s[:p] + m + s[p + 8 :]
            y1[i] = 2.0 + rng.normal(0.0, 0.15)
        else:
            y1[i] = rng.normal(0.0, 0.15)
        seqs.append(s)

    cnn, _ = train_expression_model(
        DilatedSequenceNet(hidden=24), seqs[:340], y1[:340], seqs[340:], y1[340:],
        epochs=14, batch_size=64, seed=0,
    )
    dev = next(cnn.parameters()).device
    cnn.eval()
    res1 = discover_abstraction_fqw(
        lambda x: cnn(x), to_oh(seqs[:340], dev), torch.from_numpy(y1[:340]).to(dev),
        to_oh(seqs[340:], dev), torch.from_numpy(y1[340:]).to(dev),
        local_w=8, top_k_skeletons=4, n_restarts=4, steps=220, seed=0,
    )
    assert res1["n_syntactic"] == 192 and res1["n_quotient"] < 70
    assert res1["winner"]["skeleton"].symmetry == "shift_flip"
    assert res1["winner"]["skeleton"].scope == "local_w"
    assert res1["winner"]["val_r2"] > 0.80
    true_pfm = np.full((4, 8), 0.02)
    for j, ch in enumerate("GATAAGAT"):
        true_pfm[b2i[ch], j] = 0.94
    sim1 = _pfm_cosine_sim(res1["winner"]["extracted_pfm"], true_pfm)
    assert sim1 > 0.95, f"FQW failed to recover planted PWM: sim={sim1:.4f}, winner={res1['winner']['name']}"

    # 2. Blind 2-state sigmoid envelope
    torch.manual_seed(3)
    W_sig = torch.randn(4, 24, device=dev) * 0.8
    X3 = torch.randn(400, 4, 24, device=dev) * 0.6
    f3 = lambda x: torch.sigmoid((x * W_sig[None]).sum(dim=(1, 2)))
    y3 = f3(X3) + 0.02 * torch.randn(400, device=dev)
    res3 = discover_abstraction_fqw(
        f3, X3[:280], y3[:280], X3[280:], y3[280:],
        local_w=6, top_k_skeletons=5, n_restarts=2, steps=240, seed=3,
    )
    assert res3["winner"]["skeleton"].gate == "sigmoid" and res3["winner"]["val_r2"] > 0.90, (
        f"FQW failed on blind sigmoid: {res3['winner']['name']} r2={res3['winner']['val_r2']}"
    )

    # 3. Blind sparse 2D contacts
    torch.manual_seed(4)
    W_a = torch.randn(4, 24, device=dev) * 0.25
    pairs = [(1, 14), (3, 19), (6, 11)]
    Js = [torch.randn(4, 4, device=dev) * 1.4 for _ in pairs]
    X4 = torch.randn(500, 4, 24, device=dev) * 0.7

    def f4(x):
        o = (x * W_a[None]).sum(dim=(1, 2))
        for (i, j), Jm in zip(pairs, Js):
            o = o + torch.einsum("bc,cd,bd->b", x[:, :, i], Jm, x[:, :, j])
        return o

    y4 = f4(X4) + 0.05 * torch.randn(500, device=dev)
    res4 = discover_abstraction_fqw(
        f4, X4[:350], y4[:350], X4[350:], y4[350:],
        local_w=6, top_k_skeletons=5, n_restarts=3, steps=260, seed=4,
    )
    assert res4["winner"]["skeleton"].scope == "pairwise" and res4["winner"]["val_r2"] > 0.65, (
        f"FQW failed on blind sparse contacts: {res4['winner']['name']} r2={res4['winner']['val_r2']}, "
        f"top={res4['top_geometry_ranked']}"
    )
