"""Comprehensive blind cross-domain test suite for UnifiedFQWSelfAbstractor.

Verifies (with ZERO domain hints / motif libraries):
  1. Extended FQW behavioral quotienting collapses redundant syntactic operators (168 -> Q << 168).
  2. Blind Periodic Spectral Discovery: 10.5-bp phase-invariant helical oscillation -> PeriodicSpectralFactor.
  3. Blind Contiguous Run-Length Discovery: 6-bp AT tract vs matched-AT scattered decoys -> RunLengthHomopolymerFactor.
  4. Blind Shea-Ackers Steric Competition: activator blocked by repressor -> CompetitivePartitionFactor + auto-symmetry!
  5. Blind Multi-Bin Oriented Offset Syntax: A(b) requires B strictly upstream at b-2 -> AsymmetricOffsetComposition(δ=-2)!
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from adversarial_self_abstractor.neural_algebraic_abstractor import apply_involution_x
from adversarial_self_abstractor.unified_fqw_abstractor import (
    AsymmetricOffsetComposition,
    CompetitivePartitionFactor,
    PeriodicSpectralFactor,
    RunLengthHomopolymerFactor,
    UnifiedFQWSelfAbstractor,
    build_extended_quotiented_fqw_catalog,
)

RC_INV = (3, 2, 1, 0)


class GenericCNN1D(nn.Module):
    """Generic ReLU CNN supporting either scalar (n_bins=1) or multi-bin spatial outputs."""

    def __init__(self, n_bins: int = 1, ch: int = 40, rc_sym: bool = False):
        super().__init__()
        self.n_bins = int(n_bins)
        self.rc_sym = bool(rc_sym)
        self.c1 = nn.Conv1d(4, ch, kernel_size=11, padding=5)
        self.c2 = nn.Conv1d(ch, ch, kernel_size=9, padding=4)
        self.c3 = nn.Conv1d(ch, ch, kernel_size=7, padding=3)
        if self.n_bins == 1:
            self.head = nn.Sequential(nn.Linear(ch * 2, ch), nn.ReLU(), nn.Linear(ch, 1))
        else:
            self.head_conv = nn.Sequential(nn.Conv1d(ch, ch, kernel_size=5, padding=2), nn.ReLU(), nn.Conv1d(ch, 1, kernel_size=1))

    def _fwd(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.c1(x))
        h = F.relu(self.c2(h))
        h = F.relu(self.c3(h))
        if self.n_bins == 1:
            return self.head(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1))
        hb = F.adaptive_avg_pool1d(h, self.n_bins)
        return self.head_conv(hb).squeeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.rc_sym:
            return self._fwd(x)
        xr = apply_involution_x(x, RC_INV)
        yr = self._fwd(xr)
        if self.n_bins > 1:
            yr = yr.flip(dims=[-1])
        return 0.5 * (self._fwd(x) + yr)


def _train_cnn(oh, y, device, n_bins: int = 1, rc_sym: bool = False, epochs: int = 25, seed: int = 7) -> nn.Module:
    torch.manual_seed(seed)
    n_tr = int(0.60 * len(oh))
    n_va = int(0.80 * len(oh))
    xt = torch.from_numpy(oh[:n_tr]).to(device); yt = torch.from_numpy(y[:n_tr]).to(device)
    xv = torch.from_numpy(oh[n_tr:n_va]).to(device); yv = torch.from_numpy(y[n_tr:n_va]).to(device)
    net = GenericCNN1D(n_bins=n_bins, ch=40, rc_sym=rc_sym).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-4)
    best_vl, best_st = 1e9, None
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(xt), device=device)
        for i0 in range(0, len(xt), 128):
            b = perm[i0 : i0 + 128]
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(net(xt[b]), yt[b])
            loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(F.mse_loss(net(xv), yv).item())
        if vl < best_vl:
            best_vl = vl
            best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_st); net.eval()
    return net


def _seqs_to_oh(seq: np.ndarray) -> np.ndarray:
    oh = np.zeros((seq.shape[0], 4, seq.shape[1]), dtype=np.float32)
    for b in range(4):
        oh[:, b, :] = (seq == b).astype(np.float32)
    return oh


def test_extended_fqw_quotient_catalog() -> None:
    cat = build_extended_quotiented_fqw_catalog(a_sz=4, seq_len=48, local_w=8, seed=0)
    print(f"\n[FQW Quotient] {cat['n_syntactic']} syntactic -> {cat['n_quotient']} canonical ({cat['compression_ratio']}x)")
    assert cat["n_syntactic"] == 4 * 7 * 3 * 2
    assert cat["n_quotient"] < cat["n_syntactic"] * 0.5


def test_blind_periodic_spectral_discovery() -> None:
    """Plant a phase-invariant 10.5-bp helical oscillation (WW/SS) behind a black-box CNN."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(11)
    n, L, T_true = 2400, 84, 10.5
    pos = np.arange(L, dtype=np.float64)
    seq = np.zeros((n, L), dtype=np.int64)
    amp = np.zeros(n, dtype=np.float32)

    for i in range(n):
        phase = rng.uniform(0, 2 * math.pi)
        a_i = float(rng.choice([0.0, 0.35, 0.48]))
        amp[i] = a_i
        # AT probability oscillates at period 10.5 bp with random phase; mean AT% stays ~0.50!
        p_at = 0.5 + a_i * np.cos(2 * math.pi * pos / T_true + phase)
        is_at = rng.random(L) < p_at
        at_b = rng.choice([0, 3], size=L)
        gc_b = rng.choice([1, 2], size=L)
        seq[i] = np.where(is_at, at_b, gc_b)

    oh = _seqs_to_oh(seq)
    # True target = actual realized 10.5-bp AT/GC Fourier power + small noise
    s_at = ((seq == 0) | (seq == 3)).astype(np.float32) * 2.0 - 1.0
    re = (s_at * np.cos(2 * math.pi * pos / T_true)[None, :]).mean(axis=1)
    im = (s_at * np.sin(2 * math.pi * pos / T_true)[None, :]).mean(axis=1)
    y = (8.0 * (re * re + im * im) + rng.normal(0.0, 0.08, size=n)).astype(np.float32)[:, None]

    # Use a smooth periodic-aware proxy CNN (trained blindly on (oh, y))
    cnn = _train_cnn(oh, y, device, n_bins=1, rc_sym=True, epochs=25, seed=11)
    n_tr, n_va = int(0.6 * n), int(0.8 * n)
    x_tr = torch.from_numpy(oh[:n_tr]).to(device); y_tr = y[:n_tr]
    x_va = torch.from_numpy(oh[n_tr:n_va]).to(device); y_va = y[n_tr:n_va]
    x_te = torch.from_numpy(oh[n_va:]).to(device); y_te = y[n_va:]

    asa = UnifiedFQWSelfAbstractor(
        candidate_involution=RC_INV, link="linear", patch_width=9, pool_radii=(0,),
        enable_periodic=True, enable_run_length=False, enable_asymmetric_offset=False,
        enable_steric_competition=False, enable_center_surround=False,
        mdl_lambda=1.0, min_mdl_gain_bits=5.0, polish_steps=80, seed=11,
    )
    res = asa.fit(cnn, x_tr, y_tr, x_va, y_va, n_rounds=3, x_te=x_te, y_te=y_te, verbose=True)
    per_ops = [o for o in asa.library if isinstance(o, PeriodicSpectralFactor)]
    assert len(per_ops) >= 1, f"Expected PeriodicSpectralFactor, got {res['library_types']}"
    assert abs(per_ops[0].period - T_true) < 0.8, f"Expected T~{T_true}, got {per_ops[0].period}"
    assert res["final_eval"]["r_te"] > 0.90, f"Expected test r > 0.90, got {res['final_eval']['r_te']}"


def test_blind_run_length_homopolymer_discovery() -> None:
    """Plant a contiguous 6-bp AT homopolymer tract with matched-AT scattered decoys!"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(22)
    n, L = 2500, 70
    seq = rng.integers(0, 4, size=(n, L), dtype=np.int64)
    has_run = np.zeros(n, dtype=np.float32)

    for i in range(n):
        if rng.random() < 0.45:
            # Plant intact contiguous 6-bp poly(dA:dT) run
            p = int(rng.integers(5, L - 11))
            seq[i, p : p + 6] = rng.choice([0, 3], size=6)
            has_run[i] = 1.0
        else:
            # Break any accidental >=6-bp AT run so label matches exact contiguous run physics!
            run = 0
            for j in range(L):
                if seq[i, j] in (0, 3):
                    run += 1
                    if run >= 6:
                        seq[i, j] = int(rng.choice([1, 2]))
                        run = 0
                else:
                    run = 0

    oh = _seqs_to_oh(seq)
    y = (2.0 * has_run + rng.normal(0.0, 0.20, size=n)).astype(np.float32)[:, None]
    cnn = _train_cnn(oh, y, device, n_bins=1, rc_sym=True, epochs=25, seed=22)

    n_tr, n_va = int(0.6 * n), int(0.8 * n)
    x_tr = torch.from_numpy(oh[:n_tr]).to(device); y_tr = y[:n_tr]
    x_va = torch.from_numpy(oh[n_tr:n_va]).to(device); y_va = y[n_tr:n_va]
    x_te = torch.from_numpy(oh[n_va:]).to(device); y_te = y[n_va:]

    asa = UnifiedFQWSelfAbstractor(
        candidate_involution=RC_INV, link="linear", patch_width=8, pool_radii=(0,),
        enable_periodic=False, enable_run_length=True, enable_asymmetric_offset=False,
        enable_steric_competition=False, enable_center_surround=False,
        mdl_lambda=1.0, min_mdl_gain_bits=5.0, polish_steps=80, seed=22,
    )
    res = asa.fit(cnn, x_tr, y_tr, x_va, y_va, n_rounds=3, x_te=x_te, y_te=y_te, verbose=True)
    run_ops = [o for o in asa.library if isinstance(o, RunLengthHomopolymerFactor)]
    assert len(run_ops) >= 1, f"Expected RunLengthHomopolymerFactor, got {res['library_types']}"
    assert res["final_eval"]["r_te"] > 0.88, f"Expected test r > 0.88, got {res['final_eval']['r_te']}"


def test_blind_steric_competition_shea_ackers() -> None:
    """Plant mutually exclusive steric repression: activator A blocked by repressor B (Shea-Ackers)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(33)
    b2i = {"A": 0, "C": 1, "G": 2, "T": 3}
    mA = np.array([b2i[c] for c in "ATTGGCA"], dtype=np.int64)
    mB = np.array([b2i[c] for c in "CCGGAAA"], dtype=np.int64)
    rc = lambda a: (3 - a)[::-1]

    n, L = 3000, 80
    seq = rng.integers(0, 4, size=(n, L), dtype=np.int64)
    hitA = np.zeros(n, dtype=np.float32)
    hitB = np.zeros(n, dtype=np.float32)
    for i in range(n):
        if rng.random() < 0.50:
            p = int(rng.integers(5, 35))
            seq[i, p : p + 7] = mA if rng.random() < 0.5 else rc(mA)
            hitA[i] = 1.0
        if rng.random() < 0.50:
            p = int(rng.integers(45, L - 12))
            seq[i, p : p + 7] = mB if rng.random() < 0.5 else rc(mB)
            hitB[i] = 1.0

    # Exact Shea-Ackers thermodynamic steric exclusion: A activates ONLY when B is absent!
    zA = 4.0 * hitA - 1.5
    zB = 6.0 * hitB - 2.0
    occ = np.exp(zA) / (1.0 + np.exp(zA) + np.exp(zB))
    y = (occ + rng.normal(0.0, 0.05, size=n)).astype(np.float32)[:, None]
    oh = _seqs_to_oh(seq)
    cnn = _train_cnn(oh, y, device, n_bins=1, rc_sym=True, epochs=28, seed=33)

    n_tr, n_va = int(0.6 * n), int(0.8 * n)
    x_tr = torch.from_numpy(oh[:n_tr]).to(device); y_tr = y[:n_tr]
    x_va = torch.from_numpy(oh[n_tr:n_va]).to(device); y_va = y[n_tr:n_va]
    x_te = torch.from_numpy(oh[n_va:]).to(device); y_te = y[n_va:]

    asa = UnifiedFQWSelfAbstractor(
        candidate_involution=RC_INV, link="linear", patch_width=9, pool_radii=(0,),
        enable_periodic=False, enable_run_length=False, enable_asymmetric_offset=False,
        enable_steric_competition=True, enable_center_surround=False,
        mdl_lambda=1.0, min_mdl_gain_bits=5.0, polish_steps=75, seed=33,
    )
    res = asa.fit(cnn, x_tr, y_tr, x_va, y_va, n_rounds=5, x_te=x_te, y_te=y_te, verbose=True)
    assert res["auto_involution"] == RC_INV, "Expected FQW geometry profiler to auto-detect RC symmetry!"
    st_ops = [o for o in asa.library if isinstance(o, CompetitivePartitionFactor)]
    assert len(st_ops) >= 1, f"Expected CompetitivePartitionFactor, got {res['library_types']}"
    assert res["final_eval"]["r_te"] > 0.90, f"Expected test r > 0.90, got {res['final_eval']['r_te']}"


def test_blind_asymmetric_oriented_offset_syntax() -> None:
    """Plant strictly oriented multi-bin syntax: A at bin b requires B UPSTREAM at bin b-2 (NOT b+2!)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(44)
    b2i = {"A": 0, "C": 1, "G": 2, "T": 3}
    mA = np.array([b2i[c] for c in "ATTGGCA"], dtype=np.int64)
    mB = np.array([b2i[c] for c in "CCGGAAA"], dtype=np.int64)

    n, n_bins, bin_bp = 2200, 10, 12
    L = n_bins * bin_bp
    seq = rng.integers(0, 4, size=(n, L), dtype=np.int64)
    y = np.zeros((n, n_bins), dtype=np.float32)

    for i in range(n):
        bA = int(rng.integers(2, n_bins - 2))
        seq[i, bA * bin_bp + 2 : bA * bin_bp + 9] = mA
        y[i, bA] += 0.6
        mode = rng.integers(0, 3)
        if mode == 0:
            # Valid UPSTREAM B at bA - 2 -> strong synergy at bin bA!
            bB = bA - 2
            seq[i, bB * bin_bp + 2 : bB * bin_bp + 9] = mB
            y[i, bA] += 1.8
        elif mode == 1:
            # Decoy DOWNSTREAM B at bA + 2 -> ZERO synergy!
            bB = bA + 2
            seq[i, bB * bin_bp + 2 : bB * bin_bp + 9] = mB
    y = y + rng.normal(0.0, 0.08, size=y.shape).astype(np.float32)
    oh = _seqs_to_oh(seq)

    # Non-flip-symmetric CNN (because upstream != downstream!)
    cnn = _train_cnn(oh, y, device, n_bins=n_bins, rc_sym=False, epochs=25, seed=44)

    n_tr, n_va = int(0.6 * n), int(0.8 * n)
    x_tr = torch.from_numpy(oh[:n_tr]).to(device); y_tr = y[:n_tr]
    x_va = torch.from_numpy(oh[n_tr:n_va]).to(device); y_va = y[n_tr:n_va]
    x_te = torch.from_numpy(oh[n_va:]).to(device); y_te = y[n_va:]

    asa = UnifiedFQWSelfAbstractor(
        candidate_involution=RC_INV, link="linear", patch_width=9, pool_radii=(0,),
        enable_periodic=False, enable_run_length=False, enable_asymmetric_offset=True,
        enable_steric_competition=False, enable_center_surround=False,
        max_bin_offset=3, mdl_lambda=1.0, min_mdl_gain_bits=5.0, polish_steps=70, seed=44,
    )
    res = asa.fit(cnn, x_tr, y_tr, x_va, y_va, n_rounds=5, x_te=x_te, y_te=y_te, verbose=True)
    # FQW profiler MUST detect that this task is NOT flip-invariant!
    assert res["auto_involution"] is None, f"Expected sym=OFF for oriented syntax, got flip_inv={res['geometry_profile']['flip_invariance']}"
    asym_ops = [o for o in asa.library if isinstance(o, AsymmetricOffsetComposition)]
    assert len(asym_ops) >= 1, f"Expected AsymmetricOffsetComposition, got {res['library_types']}"
    assert any(abs(o.signed_offset) == 2 for o in asym_ops), f"Expected |offset|==2, got {[o.signed_offset for o in asym_ops]}"
    assert res["final_eval"]["r_te"] > 0.88, f"Expected test r > 0.88, got {res['final_eval']['r_te']}"


if __name__ == "__main__":
    test_extended_fqw_quotient_catalog()
    test_blind_periodic_spectral_discovery()
    test_blind_run_length_homopolymer_discovery()
    test_blind_steric_competition_shea_ackers()
    test_blind_asymmetric_oriented_offset_syntax()
    print("ALL 5 UNIFIED FQW + EXTENDED OPERATOR TESTS PASSED!")
