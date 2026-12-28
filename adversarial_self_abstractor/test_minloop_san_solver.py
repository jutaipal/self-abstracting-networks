"""Unit & integration tests for the `minloop_san` candidate solver tier in `proposer_router.py`.

Verifies:
  1. End-to-end `proposer_router` integration on blind unstranded multi-motif DNA (zero domain hints).
  2. Built-in reversible validation MDL gate rejects unnecessary `ctx_bilinear`/`hessian_pairs`
     on pure additive small-N positional data (preventing M6-style small-N overfitting).
  3. Competes cleanly alongside `simple` and `fqw_jth` on the shared reversible prequential MDL gate.
"""
import sys
from pathlib import Path
import numpy as np
import torch

_SAN_ROOT = Path(__file__).resolve().parent.parent
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))

from adversarial_self_abstractor.models_e2e import DilatedSequenceNet, train_expression_model
from adversarial_self_abstractor.proposer_router import run_mixed_self_abstraction


def test_minloop_san_tier_recovers_blind_unstranded_dna_motifs():
    """Verify `tier='minloop_san'` blindly detects RC symmetry and fits multi-motif DNA."""
    rng = np.random.default_rng(19)
    bases = np.array(list("ACGT"))
    b2i = {"A": 0, "C": 1, "G": 2, "T": 3}

    def rc(s):
        return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]

    N, L = 560, 48
    seqs = []
    y = np.zeros(N, dtype=np.float32)
    for i in range(N):
        s = "".join(rng.choice(bases, size=L))
        val = 0.0
        if i % 2 == 0:
            p1 = int(rng.integers(2, 18))
            m1 = "GATAAGAT" if (i % 4 == 0) else rc("GATAAGAT")
            s = s[:p1] + m1 + s[p1 + 8 :]
            val += 2.2
        if (i // 3) % 2 == 0:
            p2 = int(rng.integers(26, L - 10))
            m2 = "CACGTGAC" if (i % 5 == 0) else rc("CACGTGAC")
            s = s[:p2] + m2 + s[p2 + 8 :]
            val -= 1.8
        y[i] = val + rng.normal(0.0, 0.15)
        seqs.append(s)

    cnn, _ = train_expression_model(
        DilatedSequenceNet(hidden=24), seqs[:400], y[:400], seqs[400:], y[400:],
        epochs=14, batch_size=64, seed=0,
    )
    dev = next(cnn.parameters()).device
    cnn.eval()

    X = np.zeros((N, 4, L), dtype=np.float32)
    for r, s in enumerate(seqs):
        for j, ch in enumerate(s):
            X[r, b2i[ch], j] = 1.0
    X_t = torch.from_numpy(X).to(dev)
    y_t = torch.from_numpy(y).to(dev)

    out = run_mixed_self_abstraction(
        lambda x: cnn(x), X_t[:400], y_t[:400], X_t[400:], y_t[400:],
        schedule=("simple", "minloop_san"), local_w=8, seed=0,
    )
    assert out["final_stats"]["val_r2"] > 0.85, f"MinLoopSAN failed on blind 2-motif DNA: {out['final_stats']}"
    assert any(m["source"] == "MinLoopSAN:fqw_routed" for m in out["term_provenance"])
    ml_entry = [h for h in out["history"] if h["tier"] == "minloop_san"][0]
    assert ml_entry["accepted"] is True
    assert ml_entry["fqw_meta"]["route"]["rc_equivariant"] is True


def test_minloop_san_mdl_gate_blocks_overfitting_on_small_n_additive_data():
    """Verify M6 safeguard: on purely additive positional data, blind FQW + reversible MDL gating
    keeps the lean positional model and rejects unnecessary ctx_bilinear / hessian_pairs."""
    torch.manual_seed(23)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N, C, L = 560, 8, 16
    W_true = torch.randn(C, L, device=dev) * 0.45
    X = torch.randn(N, C, L, device=dev) * 0.7
    f_true = lambda x: (x * W_true[None]).sum(dim=(1, 2))
    y = f_true(X) + 0.15 * torch.randn(N, device=dev)

    out = run_mixed_self_abstraction(
        f_true, X[:400], y[:400], X[400:], y[400:],
        schedule=("minloop_san",), local_w=6, seed=0,
    )
    assert out["final_stats"]["val_r2"] > 0.90, f"MinLoopSAN failed on additive positional data: {out['final_stats']}"
    ml_entry = [h for h in out["history"] if h["tier"] == "minloop_san"][0]
    route = ml_entry["fqw_meta"]["route"]
    assert route["rc_equivariant"] is False and route["use_pos"] is True
    # Pure additive truth -> zero unnecessary ctx_bilinear / hessian_pairs!
    assert route["use_ctx_bilinear"] is False and route["n_hessian_pairs"] == 0, (
        f"Expected MDL gate / FQW to reject unnecessary nonlinear modules on additive truth, got {ml_entry['fqw_meta']}"
    )


def test_minloop_san_competes_cleanly_with_fqw_jth_in_mixed_schedule():
    """Verify `minloop_san` works seamlessly alongside `fqw_jth` inside a mixed schedule
    and strictly improves both val_r2 and held-out prequential MDL on coupled nonlinear + pairwise data."""
    torch.manual_seed(31)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N, C, L = 600, 6, 18
    W_lin = torch.randn(C, L, device=dev) * 0.35
    J_pair = torch.randn(C, C, device=dev) * 0.85
    X = torch.randn(N, C, L, device=dev) * 0.65

    def f_true(x):
        eta = (x * W_lin[None]).sum(dim=(1, 2)) + torch.einsum("bc,cd,bd->b", x[:, :, 3], J_pair, x[:, :, 14])
        return 2.0 * torch.tanh(eta / 2.0)

    y = f_true(X) + 0.08 * torch.randn(N, device=dev)
    out_fqw = run_mixed_self_abstraction(
        f_true, X[:440], y[:440], X[440:], y[440:],
        schedule=("simple", "fqw_jth"),
        fqw_tier="fast", local_w=6, seed=0,
    )
    out_mix = run_mixed_self_abstraction(
        f_true, X[:440], y[:440], X[440:], y[440:],
        schedule=("simple", "minloop_san", "fqw_jth"),
        fqw_tier="fast", local_w=6, seed=0,
    )
    assert out_mix["final_stats"]["val_r2"] > out_fqw["final_stats"]["val_r2"] + 0.20, (
        f"Expected MinLoopSAN+FQW to strictly beat FQW-only: mix={out_mix['final_stats']}, fqw={out_fqw['final_stats']}"
    )
    assert out_mix["final_stats"]["mdl_bits"] < out_fqw["final_stats"]["mdl_bits"] - 0.20
    assert any(m["source"] == "MinLoopSAN:fqw_routed" for m in out_mix["term_provenance"])
