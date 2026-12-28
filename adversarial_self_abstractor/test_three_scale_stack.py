"""Tests for the Unified 3-Scale Stack:
  1. `autoseed_graph`-inspired Huddinge-1 Edit-Graph Local Maxima deduplication,
  2. Scale 2: Hierarchical Level-2 FQW on coarse-grained Level-1 averages (discovers cooperative AND-dimer!),
  3. Scale 3: Algorithm-Mined `EKI:algo_library` (Spectral FFT periodicity, Grand-Canonical Order-1, Orthogonal Order-2 Lag),
  4. Latent-Energy Composition (composing sparse pairwise couplings INSIDE a Boltzmann sigmoid envelope).
"""
import sys
from pathlib import Path
import numpy as np
import torch

_SAN_ROOT = Path(__file__).resolve().parent.parent
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))

from adversarial_self_abstractor.algo_library_eki import (
    GrandCanonicalOrder1Module,
    HierarchicalPairwiseContactModule,
    OrthogonalOrder2LagModule,
    SpectralFFTPeriodicModule,
    build_algo_library_eki_priors,
)
from adversarial_self_abstractor.eki import EKIPrior
from adversarial_self_abstractor.fqw_engine import FQWSkeleton
from adversarial_self_abstractor.hierarchical_fqw import (
    select_edit_local_maxima,
    skeleton_edit_distance,
)
from adversarial_self_abstractor.proposer_router import run_mixed_self_abstraction


def test_autoseed_edit_graph_local_maxima_deduplicates_without_thresholds():
    """Verify Huddinge-1 local-maxima rule removes dominated 1-edit neighbors while preserving distinct peaks."""
    s1 = FQWSkeleton("shift_flip", "local_w", "boltzmann_lse", "identity")
    s1_n1 = FQWSkeleton("shift_flip", "local_w", "max", "identity")          # 1 edit from s1
    s1_n2 = FQWSkeleton("shift", "local_w", "boltzmann_lse", "identity")     # 1 edit from s1
    s2 = FQWSkeleton("none", "pairwise", "sum", "sigmoid")                   # 4 edits from s1 (distinct peak!)
    s2_n1 = FQWSkeleton("none", "pairwise", "mean", "sigmoid")               # 1 edit from s2

    scored = [(0.92, s1), (0.85, s1_n1), (0.78, s1_n2), (0.80, s2), (0.70, s2_n1)]
    peaks = select_edit_local_maxima(scored, skeleton_edit_distance, max_edit=1)
    peak_objs = [obj for _, obj in peaks]
    assert peak_objs == [s1, s2], f"Expected exactly 2 distinct edit-graph peaks, got {peak_objs}"


def test_scale2_hierarchical_fqw_discovers_cooperative_and_dimer_on_averages():
    """Verify Level-2 Hierarchical FQW on coarse Level-1 averages captures cooperative A*B synergy
    that additive Level-1 terms cannot represent."""
    rng = np.random.default_rng(11)
    bases = np.array(list("ACGT"))
    b2i = {"A": 0, "C": 1, "G": 2, "T": 3}

    def _pwm(cons):
        m = np.full((4, len(cons)), 0.02, dtype=np.float64)
        for j, ch in enumerate(cons):
            m[b2i[ch], j] = 0.94
        return m

    N, L = 440, 48
    X = np.zeros((N, 4, L), dtype=np.float32)
    y = np.zeros(N, dtype=np.float32)
    for i in range(N):
        s = "".join(rng.choice(bases, size=L))
        has_a = (i % 2 == 0)
        has_b = ((i // 2) % 2 == 0)
        if has_a:
            p1 = int(rng.integers(2, 14))
            s = s[:p1] + "GATAAGAT" + s[p1 + 8 :]
        if has_b:
            p2 = int(rng.integers(20, 34))
            s = s[:p2] + "CACGTGAC" + s[p2 + 8 :]
        for j, ch in enumerate(s):
            X[i, b2i[ch], j] = 1.0
        # Additive + STRONG cooperative AND-synergy (+3.0 only when BOTH motifs present!)
        y[i] = (1.0 if has_a else 0.0) + (1.0 if has_b else 0.0) + (3.0 if (has_a and has_b) else 0.0) + rng.normal(0.0, 0.12)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_t = torch.from_numpy(X).to(dev)
    y_t = torch.from_numpy(y).to(dev)

    # Provide Level-1 motifs via EKI, then run `hierarchical_fqw` on their pooled coarse averages!
    priors = [
        EKIPrior("MotifA", "pfm_motif", _pwm("GATAAGAT"), source="EKI:human", metadata={"stranded": True}),
        EKIPrior("MotifB", "pfm_motif", _pwm("CACGTGAC"), source="EKI:human", metadata={"stranded": True}),
    ]
    # Dummy exact-like black box for w_adv weighting
    bb_oracle = lambda x: torch.zeros(x.shape[0], device=x.device)

    out_no_l2 = run_mixed_self_abstraction(
        bb_oracle, X_t[:320], y_t[:320], X_t[320:], y_t[320:],
        eki_priors=priors, schedule=("eki", "eki"), seed=0,
    )
    out_with_l2 = run_mixed_self_abstraction(
        bb_oracle, X_t[:320], y_t[:320], X_t[320:], y_t[320:],
        eki_priors=priors, schedule=("eki", "eki", "hierarchical_fqw"), pool_stride_l2=4, seed=0,
    )
    assert out_with_l2["final_stats"]["val_r2"] > out_no_l2["final_stats"]["val_r2"] + 0.12, (
        f"Expected Level-2 Hierarchical FQW to capture cooperative synergy: "
        f"with_L2={out_with_l2['final_stats']}, no_L2={out_no_l2['final_stats']}"
    )
    assert any(m["source"] == "FQW-JTH:hierarchical_L2" for m in out_with_l2["term_provenance"])


def test_scale3_algo_library_spectral_fft_and_latent_energy_composition():
    """Verify:
      (1) Scale-3 `EKI:algo_library` SpectralFFTPeriodicModule discovers a global periodic wave,
      (2) Latent-Energy Composition composes sparse 2D contacts INSIDE a 2-state Boltzmann sigmoid
          strictly beating additive output-space composition!
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(5)

    # --- Part 1: Constant-norm frequency discrimination (period 6 vs period 16 across L=48) caught by Spectral FFT ---
    N, C, L = 320, 4, 48
    t_grid = torch.arange(L, device=dev, dtype=torch.float32)
    X_per = torch.randn(N, C, L, device=dev) * 0.25
    is_fast = (torch.arange(N, device=dev) % 2 == 0).float()
    phases = torch.rand(N, device=dev) * 2.0 * np.pi
    freqs = torch.where(is_fast > 0.5, torch.full((N,), 1.0 / 6.0, device=dev), torch.full((N,), 1.0 / 16.0, device=dev))
    wave = torch.sin(2.0 * np.pi * freqs[:, None] * t_grid[None, :] + phases[:, None])
    X_per[:, 0, :] += wave
    y_per = 2.0 * is_fast - 1.0 + 0.08 * torch.randn(N, device=dev)

    out_fft = run_mixed_self_abstraction(
        lambda x: torch.zeros(x.shape[0], device=x.device),
        X_per[:220], y_per[:220], X_per[220:], y_per[220:],
        schedule=("algo_eki",),
        algo_library_priors=[
            p for p in build_algo_library_eki_priors(C=C, L=L, include_spectral=True, include_order2_lags=())
            if "SpectralFFT" in p.name or "GrandCanonical" in p.name
        ],
        seed=0,
    )
    assert out_fft["final_stats"]["val_r2"] > 0.85, f"Spectral FFT failed to separate frequencies: {out_fft['history']}"
    assert any("SpectralFFT" in m["name"] for m in out_fft["term_provenance"])

    # --- Part 2: Latent-Energy Composition (contacts INSIDE Boltzmann sigmoid!) ---
    torch.manual_seed(9)
    N2, C2, L2 = 700, 6, 20
    W_lin = torch.randn(C2, L2, device=dev) * 0.85
    true_pairs = [(2, 11), (5, 17)]
    U_t = [torch.randn(C2, 2, device=dev) * 0.9 for _ in true_pairs]
    V_t = [torch.randn(C2, 2, device=dev) * 0.9 for _ in true_pairs]
    X_boltz = torch.randn(N2, C2, L2, device=dev) * 0.65

    def f_true(x):
        eta = -0.2 + (x * W_lin[None]).sum(dim=(1, 2))
        for (i, j), u, v in zip(true_pairs, U_t, V_t):
            eta = eta + ((x[:, :, i] @ u) * (x[:, :, j] @ v)).sum(dim=-1)
        return -1.0 + 2.5 * torch.sigmoid(eta)

    y_boltz = f_true(X_boltz) + 0.03 * torch.randn(N2, device=dev)
    base_env_prior = [
        EKIPrior(
            name="BaseSigmoid",
            kind="skeleton_hint",
            payload=FQWSkeleton("none", "w1", "sum", "sigmoid"),
            source="EKI:human",
        ),
    ]
    contact_algo_prior = [
        EKIPrior(
            name="TruePairs_LowRank",
            kind="contact_pairs",
            payload=true_pairs,
            source="EKI:algo_library",
        ),
    ]

    # Compare output-additive (`compose_in_latent_energy=False`) vs latent-energy (`True`)!
    out_add = run_mixed_self_abstraction(
        f_true, X_boltz[:500], y_boltz[:500], X_boltz[500:], y_boltz[500:],
        eki_priors=base_env_prior, algo_library_priors=contact_algo_prior,
        schedule=("eki", "algo_eki"),
        compose_in_latent_energy=False, local_w=4, seed=0,
    )
    out_lat = run_mixed_self_abstraction(
        f_true, X_boltz[:500], y_boltz[:500], X_boltz[500:], y_boltz[500:],
        eki_priors=base_env_prior, algo_library_priors=contact_algo_prior,
        schedule=("eki", "algo_eki"),
        compose_in_latent_energy=True, local_w=4, seed=0,
    )
    assert out_lat["final_stats"]["val_r2"] > out_add["final_stats"]["val_r2"], (
        f"Latent-energy composition should strictly beat output-additive on R^2: "
        f"latent={out_lat['final_stats']}, additive={out_add['final_stats']}"
    )
    assert out_lat["final_stats"]["mdl_bits"] < out_add["final_stats"]["mdl_bits"] - 0.05, (
        f"Latent-energy composition should strictly beat output-additive on MDL: "
        f"latent={out_lat['final_stats']}, additive={out_add['final_stats']}"
    )
    assert out_lat["final_stats"]["k_eff"] < out_add["final_stats"]["k_eff"]
    assert any(m.get("composed_in_latent_energy") for m in out_lat["term_provenance"])
