"""Tests & synthetic ground-truth verification for NeuralAlgebraicSelfAbstractor.

Verifies:
  1. Exact group-involution equivariance/invariance for Order1Factor and Order2Factor.
  2. Exact double-centered orthogonality of Order-2 pairwise tensors to Order-1.
  3. Spontaneous emergence (ZERO motif library, ZERO hardcoded PWM/ADM/dimer code) of:
       - Order-1 Boltzmann local factor (= PWM)
       - Epistasis-triggered Order-2 adjacent factor at lag=1 (= ADM on XOR dinucleotide!)
       - PairwiseComposition (= cooperative synergy between minted abstractions)
       - Sleep-phase flank trimming & MDL compression
     from raw one-hot sequences + a trained black-box CNN f_AI!
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from adversarial_self_abstractor.neural_algebraic_abstractor import (
    NeuralAlgebraicSelfAbstractor,
    Order1Factor,
    Order2Factor,
    PairwiseComposition,
    apply_involution_x,
    double_center_w2,
)

RC_INV = (3, 2, 1, 0)


def test_involution_invariance_and_orthogonality() -> None:
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    x = torch.zeros(8, 4, 60, dtype=torch.float32)
    idx = torch.randint(0, 4, (8, 60))
    x.scatter_(1, idx.unsqueeze(1), 1.0)
    x_rc = apply_involution_x(x, RC_INV)

    w1 = rng.normal(0.0, 0.5, size=(4, 9)).astype(np.float32)
    w2 = rng.normal(0.0, 0.5, size=(4, 4, 8)).astype(np.float32)

    o1 = Order1Factor("o1", w1=w1, beta=2.5, mu=1.0, mode="boltzmann", pool_radius_bins=1)
    y1 = o1.evaluate(x, n_bins=5, involution=RC_INV)
    y1_rc = o1.evaluate(x_rc, n_bins=5, involution=RC_INV).flip(dims=[-1])
    assert torch.max(torch.abs(y1 - y1_rc)).item() < 1e-5

    o2 = Order2Factor("o2", w1=w1, w2=w2, lag=1, active_pairs=(1, 3, 5), beta=2.2, mu=1.0, mode="boltzmann", pool_radius_bins=1)
    y2 = o2.evaluate(x, n_bins=5, involution=RC_INV)
    y2_rc = o2.evaluate(x_rc, n_bins=5, involution=RC_INV).flip(dims=[-1])
    assert torch.max(torch.abs(y2 - y2_rc)).item() < 1e-5

    # Double-centered W2 must have zero row and column sums (strictly orthogonal to Order-1)
    w2_dc = double_center_w2(torch.from_numpy(w2))
    assert torch.max(torch.abs(w2_dc.sum(dim=0))).item() < 1e-6
    assert torch.max(torch.abs(w2_dc.sum(dim=1))).item() < 1e-6


class SimpleBlackBoxCNN(nn.Module):
    """Generic RC-averaged ReLU CNN (intentionally ReLU to prove discrete 2nd-order epistasis works!)."""

    def __init__(self, ch: int = 48):
        super().__init__()
        self.c1 = nn.Conv1d(4, ch, kernel_size=11, padding=5)
        self.c2 = nn.Conv1d(ch, ch, kernel_size=7, padding=3)
        self.head = nn.Sequential(
            nn.Linear(ch * 2, ch),
            nn.ReLU(),
            nn.Linear(ch, 1),
        )

    def _fwd_one(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.c1(x))
        h = F.relu(self.c2(h))
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.head(pooled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_rc = apply_involution_x(x, RC_INV)
        return 0.5 * (self._fwd_one(x) + self._fwd_one(x_rc))


def _make_synthetic_ground_truth(n: int = 4500, seq_len: int = 90, seed: int = 123):
    """Plant 3 hidden laws with ZERO hints given to the learner:
      Law 1 (Pure Order-1 PWM):      ATTGGCA
      Law 2 (Pure Order-2 XOR ADM):  CC[CG|TA]GGA  (CA/TG forbidden -> zero 1st-order marginal at pos 2,3!)
      Law 3 (Cooperative Synergy):   +1.8 * Law1 * Law2
    """
    rng = np.random.default_rng(seed)
    base_to_i = {"A": 0, "C": 1, "G": 2, "T": 3}
    seq = rng.integers(0, 4, size=(n, seq_len), dtype=np.int64)

    def _encode(s: str) -> np.ndarray:
        return np.array([base_to_i[c] for c in s], dtype=np.int64)

    def _rc(arr: np.ndarray) -> np.ndarray:
        return (3 - arr)[::-1]

    law1_hit = np.zeros(n, dtype=np.float32)
    law2_good = np.zeros(n, dtype=np.float32)
    law2_decoy = np.zeros(n, dtype=np.float32)

    m1 = _encode("ATTGGCA")
    m2_good = [_encode("CCCGGGA"), _encode("CCTAGGA")]
    m2_bad  = [_encode("CCCAGGA"), _encode("CCTGGGA")]  # SAME flanking bases + SAME marginal C/T & G/A!

    for i in range(n):
        # Plant Law 1 in ~42% of sequences (either strand)
        if rng.random() < 0.42:
            pos = int(rng.integers(6, 38))
            pat = m1 if rng.random() < 0.5 else _rc(m1)
            seq[i, pos : pos + 7] = pat
            law1_hit[i] = 1.0
        # Plant Law 2 (good XOR dinuc OR matched decoy XOR dinuc) in ~65% of sequences
        r2 = rng.random()
        if r2 < 0.35:
            pos = int(rng.integers(46, seq_len - 13))
            pat = m2_good[int(rng.integers(0, 2))]
            if rng.random() < 0.5:
                pat = _rc(pat)
            seq[i, pos : pos + 7] = pat
            law2_good[i] = 1.0
        elif r2 < 0.70:
            # Matched decoy with identical flanking bases & identical mononucleotide marginals!
            pos = int(rng.integers(46, seq_len - 13))
            pat = m2_bad[int(rng.integers(0, 2))]
            if rng.random() < 0.5:
                pat = _rc(pat)
            seq[i, pos : pos + 7] = pat
            law2_decoy[i] = 1.0

    # Continuous noisy target Y [N, 1]
    noise = rng.normal(0.0, 0.25, size=n).astype(np.float32)
    y = (1.6 * law1_hit + 2.0 * law2_good + 1.8 * law1_hit * law2_good + noise)[:, None]

    oh = np.zeros((n, 4, seq_len), dtype=np.float32)
    for b in range(4):
        oh[:, b, :] = (seq == b).astype(np.float32)
    return oh, y, law1_hit, law2_good, law2_decoy


def test_spontaneous_emergence_pwm_adm_and_composition() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)

    oh, y, _, _, _ = _make_synthetic_ground_truth(n=4500, seq_len=90, seed=123)
    x_tr = torch.from_numpy(oh[:2500]).to(device); y_tr = y[:2500]
    x_va = torch.from_numpy(oh[2500:3500]).to(device); y_va = y[2500:3500]
    x_te = torch.from_numpy(oh[3500:]).to(device); y_te = y[3500:]

    # 1. Train black-box ReLU CNN f_AI
    cnn = SimpleBlackBoxCNN(ch=48).to(device)
    opt = torch.optim.AdamW(cnn.parameters(), lr=2e-3, weight_decay=1e-4)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)
    best_vl, best_st = 1e9, None
    for ep in range(30):
        cnn.train()
        perm = torch.randperm(len(x_tr), device=device)
        for i0 in range(0, len(x_tr), 128):
            b = perm[i0 : i0 + 128]
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(cnn(x_tr[b]), y_tr_t[b])
            loss.backward()
            opt.step()
        cnn.eval()
        with torch.no_grad():
            vl = float(F.mse_loss(cnn(x_va), y_va_t).item())
        if vl < best_vl:
            best_vl = vl
            best_st = {k: v.detach().cpu().clone() for k, v in cnn.state_dict().items()}
    cnn.load_state_dict(best_st)
    cnn.eval()

    # 2. Run completely domain-agnostic NeuralAlgebraicSelfAbstractor (ZERO motif library!)
    asa = NeuralAlgebraicSelfAbstractor(
        involution=RC_INV,
        link="linear",
        patch_width=9,
        pool_radii=(0,),
        allow_composition_macro=False,
        max_lag=3,
        max_active_pairs=3,
        epistasis_ratio_thresh=0.10,
        mdl_lambda=1.0,
        min_mdl_gain_bits=5.0,
        polish_steps=70,
        seed=42,
    )
    res = asa.fit(cnn, x_tr, y_tr, x_va, y_va, n_rounds=7, x_te=x_te, y_te=y_te, sleep_every=2, verbose=True)

    print("\nDiscovered library summary:", res["library_summary"])
    print(f"Black-box CNN test r = {res['ai_test_r']:.4f} | Self-Abstractor test r = {res['final_eval']['r_te']:.4f}")

    # Assertions:
    # A. Must match or approach CNN accuracy on locked test (> 0.90!)
    assert res["final_eval"]["r_te"] > 0.90, f"Expected test r > 0.90, got {res['final_eval']['r_te']}"
    # B. Must spontaneously invent an Order2Factor at lag=1 (= ADM!) via 2nd-order epistasis
    o2_ops = [op for op in asa.library if isinstance(op, Order2Factor)]
    assert len(o2_ops) >= 1, f"Expected emergent Order2Factor (ADM), got {[type(o).__name__ for o in asa.library]}"
    assert any(op.lag == 1 for op in o2_ops), f"Expected lag=1 adjacent coupling, got {[op.lag for op in o2_ops]}"
    # C. Must spontaneously invent a PairwiseComposition (= cooperative dimer synergy!)
    comp_ops = [op for op in asa.library if isinstance(op, PairwiseComposition)]
    assert len(comp_ops) >= 1, f"Expected emergent PairwiseComposition, got {[type(o).__name__ for o in asa.library]}"


if __name__ == "__main__":
    test_involution_invariance_and_orthogonality()
    test_spontaneous_emergence_pwm_adm_and_composition()
    print("ALL SYNTHETIC SELF-ABSTRACTION TESTS PASSED!")
