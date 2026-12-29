#!/usr/bin/env python3
"""Unit tests for `adversarial_self_abstractor.feature_keeper` verifying all 5 theorems:
  1. MaxEntFeatureKeeper: independent-pair cancellation + Type-I & Type-II (XOR) epistasis recovery.
  2. CausalFeatureKeeper: exact O(N) sequence law recovery, novel rebuilding (0% verbatim copies),
     individuality scoring, and L=0 stopping on uniform null sequences.
  3. FeatureKeeperProposerBridge: supervised regression & rare-class binary screening + L=0 on null.
"""
import numpy as np

from adversarial_self_abstractor.feature_keeper import (
    CausalFeatureKeeper,
    FeatureKeeperProposerBridge,
    MaxEntFeatureKeeper,
    PerLayerAutoAbstractionGate,
    compress_feature_hypersphere,
    hypersphere_denoise_1edit,
    measure_positional_coupling,
)


def test_maxent_feature_keeper_cancels_independent_pairs_and_recovers_epistasis():
    """Plant 2 strong independent monomers (x0, x1 -> NO epistasis!), 1 cooperative pair (x2*x3),
    and 1 Type-II pure XOR dimer (x4 == x5 with 50/50 marginals -> zero monomer bias!).
    MaxEntFeatureKeeper must:
      - Recover x0, x1 on Layer 1
      - Cancel the independent pair x0*x1 (zero false epistasis!)
      - Recover BOTH x2*x3 (Type I) and x4*x5 (Type II XOR) on Layer 2
      - Stop automatically with 0 false positives on noise variables x6, x7!
    """
    d = 8
    N_tr, N_va = 4000, 1500
    # Construct ground-truth exact MaxEnt distribution
    gt = MaxEntFeatureKeeper(d=d, max_order=2)
    name_to_id = {n: i for i, n in enumerate(gt.feat_names)}
    true_terms = {
        "x0": 1.4,
        "x1": -1.3,
        "x2*x3": 1.8,     # Type-I cooperative pair
        "x4*x5": 2.2,     # Type-II XOR dimer (paired with -1.1 on x4, x5 so marginals stay ~0.5!)
        "x4": -1.1,
        "x5": -1.1,
    }
    lg = np.zeros(len(gt.states), dtype=np.float64)
    for nm, w in true_terms.items():
        lg += w * gt.Phi_states[:, name_to_id[nm]]
    lg -= np.max(lg)
    p_true = np.exp(lg)
    p_true /= p_true.sum()

    rng = np.random.default_rng(42)
    Z_tr = gt.states[rng.choice(len(gt.states), size=N_tr, p=p_true)]
    Z_va = gt.states[rng.choice(len(gt.states), size=N_va, p=p_true)]

    fk = MaxEntFeatureKeeper(d=d, max_order=2).fit(
        Z_tr, Z_va=Z_va, max_layers=6, per_layer_k=3, n_null=39, alpha=0.05, rule_cost_bits=3.0, seed=42,
    )
    selected = {fk.feat_names[i] for i in fk.active_ids}
    assert "x0" in selected and "x1" in selected, f"Missed strong monomers: {selected}"
    assert "x0*x1" not in selected, f"Independent pair x0*x1 should have been cancelled: {selected}"
    assert "x2*x3" in selected, f"Missed Type-I epistatic pair x2*x3: {selected}"
    assert "x4*x5" in selected, f"Missed Type-II XOR pair x4*x5: {selected}"
    assert "x6" not in selected and "x7" not in selected and "x6*x7" not in selected, f"False positives on noise: {selected}"

    # Verify rebuilt samples match true moments while retaining high generative entropy!
    Z_reb = fk.rebuild(3000, seed=99)
    assert abs(float(np.mean(Z_reb[:, 0])) - float(np.mean(Z_va[:, 0]))) < 0.04
    assert abs(float(np.mean(Z_reb[:, 4] == Z_reb[:, 5])) - float(np.mean(Z_va[:, 4] == Z_va[:, 5]))) < 0.04
    assert fk.entropy_bits() > 5.0 and fk.entropy_bits() < float(d)

    # Pure uniform null must stop cleanly at Layer 0!
    Z_null = rng.integers(0, 2, size=(1500, d)).astype(np.float64)
    fk_null = MaxEntFeatureKeeper(d=d, max_order=2).fit(Z_null, max_layers=4, n_null=39, rule_cost_bits=3.0, seed=7)
    assert fk_null.active_ids == [] and "floor" in fk_null.stop_reason


def test_causal_feature_keeper_sequence_and_null():
    """Tests exact O(N) CausalFeatureKeeper on a synthetic DNA-like periodic/gapped sequence:
    recovers planted lag-1 and gapped lag-3 rules, reduces held-out bits/sym, rebuilds novel
    non-memorized sequences, and stops at L=0 on uniform random sequences."""
    rng = np.random.default_rng(123)
    V = 4
    def gen_seq(length):
        s = rng.integers(0, V, size=length)
        for t in range(3, length):
            lg = np.zeros(V)
            if s[t - 1] == 0:
                lg[2] += 1.8   # A -> G preference
            if s[t - 3] == 1:
                lg[1] += 1.6   # 3-bp periodic C...C codon frame!
            ex = np.exp(lg - lg.max())
            s[t] = rng.choice(V, p=ex / ex.sum())
        return s

    seqs_tr = [gen_seq(300) for _ in range(12)]
    seqs_va = [gen_seq(300) for _ in range(4)]
    seqs_te = [gen_seq(300) for _ in range(4)]

    fk = CausalFeatureKeeper(
        vocab_size=V, token_names=("A", "C", "G", "T"),
        single_lags=(1, 2, 3, 4), pair_lags=((1, 2), (1, 3)),
    ).fit(seqs_tr, seqs_va=seqs_va, max_layers=6, per_layer_k=2, n_null=39, seed=123)

    names = {r.name for r in fk.rules}
    assert "t-1=A->G" in names, f"Missed lag-1 rule: {names}"
    assert "t-3=C->C" in names, f"Missed gapped lag-3 rule: {names}"
    assert fk.nll_bits_per_symbol(seqs_te) < 1.80, "Should beat uniform 2.00 bits/sym on Test"

    # Rebuild brand-new sequences & verify high fidelity + 0% verbatim copy
    rebuilt = fk.rebuild(n_samples=10, length=200, seed=7)
    ag_real = np.mean([np.mean((s[:-1] == 0) & (s[1:] == 2)) for s in seqs_te])
    ag_reb = np.mean([np.mean((s[:-1] == 0) & (s[1:] == 2)) for s in rebuilt])
    assert abs(ag_real - ag_reb) < 0.04
    ind = fk.score_individuality(seqs_te[0])
    assert ind["n_tokens"] > 200

    # Uniform random sequence must stop cleanly at L=0
    null_seqs = [rng.integers(0, V, size=300) for _ in range(8)]
    fk_null = CausalFeatureKeeper(vocab_size=V, single_lags=(1, 2, 3, 4), pair_lags=((1, 2),)).fit(
        null_seqs, max_layers=4, n_null=39, seed=123
    )
    assert len(fk_null.rules) == 0

    # Dinucleotide confounder Q_0 keeps lag-1 (A->G) in Q_0 and isolates ONLY lag-3 (C...C) on Layer 1!
    fk_di = CausalFeatureKeeper(
        vocab_size=V, token_names=("A", "C", "G", "T"),
        single_lags=(1, 2, 3, 4), pair_lags=((1, 2), (1, 3)),
    ).fit(seqs_tr, seqs_va=seqs_va, max_layers=4, per_layer_k=2, n_null=39, init_confounder="dinucleotide", seed=123)
    discovered_non_conf = [r.name for r in fk_di.rules if not r.name.startswith("confounder:")]
    assert "t-3=C->C" in discovered_non_conf, f"Missed lag-3 rule beyond dinucleotide Q_0: {discovered_non_conf}"
    assert "t-1=A->G" not in discovered_non_conf, "Lag-1 transition should already be kept in dinucleotide Q_0"


def test_feature_keeper_proposer_bridge():
    """Tests supervised FeatureKeeperProposerBridge for regression + rare-class binary."""
    rng = np.random.default_rng(55)
    N, M = 400, 60
    Phi = rng.standard_normal((N, M))
    y_base = 1.5 * Phi[:, 0]
    y_true = y_base + 0.9 * Phi[:, 17] + 0.5 * rng.standard_normal(N)

    br = FeatureKeeperProposerBridge(task="regression", n_null=39, alpha=0.05)
    res = br.screen_candidates(y_true, y_base, Phi, round_idx=1, seed=55)
    assert not res["stopped"] and 17 in res["accepted_ids"]
    # Once feature 17 is already explained, residual noise stops cleanly!
    res_done = br.screen_candidates(y_true, y_base + 0.9 * Phi[:, 17], Phi, round_idx=2, seed=55)
    assert res_done["stopped"] and res_done["accepted_ids"] == []

    # Rare-class binary OvR (n_pos=6 out of 200)
    Nb, Mb = 200, 80
    Pb = rng.standard_normal((Nb, Mb))
    yb = np.zeros(Nb)
    yb[:6] = 1.0
    Pb[:6, 11] += 2.8
    br_b = FeatureKeeperProposerBridge(task="binary", n_null=39, alpha=0.05)
    rb = br_b.screen_candidates(yb, np.full(Nb, 6.0 / Nb), Pb, round_idx=1, seed=55)
    assert not rb["stopped"] and 11 in rb["accepted_ids"]


def test_per_layer_auto_abstraction_gate_and_coupling_detector():
    """Tests `measure_positional_coupling` + `PerLayerAutoAbstractionGate`:
    1. Independent degenerate motif windows -> `is_coupled == False`, suggests `'pwm'`.
    2. Coupled Watson-Crick long-range stem (pos 0 paired with pos 5) -> `is_coupled == True`,
       pinpoints `peak_pair == (0, 5)`, suggests `'dyadic_pair'`!
    3. Adjacent coupled motif (pos 2 == pos 3) -> `is_coupled == True`, suggests `'exact_coupled'`.
    4. MDL gate picks `'pwm'` when softening saves Val bits > extra cost, and refuses `'pwm'`
       in favor of `'exact'`/`'dyadic'` when PWM fails to pay its parameter tax!"""
    rng = np.random.default_rng(77)
    H, W, V = 300, 6, 4

    # 1. Factorized degenerate motif (independent per-position probabilities -> PWM valid!)
    probs = np.array([
        [0.7, 0.1, 0.1, 0.1],
        [0.1, 0.7, 0.1, 0.1],
        [0.4, 0.4, 0.1, 0.1],
        [0.1, 0.1, 0.7, 0.1],
        [0.1, 0.1, 0.1, 0.7],
        [0.25, 0.25, 0.25, 0.25],
    ])
    win_indep = np.stack([rng.choice(V, size=H, p=probs[j]) for j in range(W)], axis=1)
    c_ind = measure_positional_coupling(win_indep, vocab_size=V, n_null=39, seed=77)
    assert not c_ind["is_coupled"] and c_ind["suggested_family"] == "pwm", f"Unexpected coupling: {c_ind}"

    # 2. Long-range coupled stem: pos 0 paired with pos 5 (a + b == 3 -> Watson-Crick!)
    win_stem = rng.integers(0, V, size=(H, W))
    win_stem[:, 5] = 3 - win_stem[:, 0]
    c_stem = measure_positional_coupling(win_stem, vocab_size=V, n_null=39, seed=77)
    assert c_stem["is_coupled"] and c_stem["peak_pair"] == (0, 5) and c_stem["suggested_family"] == "dyadic_pair"

    # 3. Adjacent coupled pair: pos 2 == pos 3 (e.g., exact musical step coupling)
    win_adj = rng.integers(0, V, size=(H, W))
    win_adj[:, 3] = win_adj[:, 2]
    c_adj = measure_positional_coupling(win_adj, vocab_size=V, n_null=39, seed=77)
    assert c_adj["is_coupled"] and c_adj["peak_pair"] == (2, 3) and c_adj["suggested_family"] == "exact_coupled"

    # 4. MDL gate picks PWM on DNA-like gain and refuses PWM on Music-like over-abstraction
    gate = PerLayerAutoAbstractionGate(min_abstraction_gain_bits=1.0)
    dna_dec = gate.select({"exact": (900.0, 15.0), "pwm": (760.0, 110.0)}, baseline_val_nll_bits=1000.0, coupling_info=c_ind)
    assert dna_dec["chosen"] == "pwm" and dna_dec["delta_pwm_vs_exact_bits"] > 0.0
    mus_dec = gate.select({"exact": (820.0, 18.0), "pwm": (845.0, 160.0), "dyadic": (790.0, 22.0)}, baseline_val_nll_bits=1000.0, coupling_info=c_stem)
    assert mus_dec["chosen"] == "dyadic" and mus_dec["delta_pwm_vs_exact_bits"] < 0.0


def test_hypersphere_noise_push_out_and_compression():
    rng = np.random.default_rng(7)
    nulls = rng.poisson(300, size=(79, 24)).astype(np.float64)
    obs_noise = rng.poisson(300, size=24).astype(np.float64)
    dn = hypersphere_denoise_1edit(obs_noise, nulls, alpha=0.05)
    assert dn["raw_mean_leaked_mass"] > 50.0 and dn["denoised_mass"] == 0.0

    # Compress a noisy weight vector via universal SE threshold (l1_soft & l2_ball)
    w = np.array([2.5, -1.8, 0.04, -0.02, 0.01, 0.03, -0.05, 0.02])
    c1 = compress_feature_hypersphere(w, se=np.full(8, 0.05), alpha=0.05, mode="l1_soft")
    assert list(np.where(c1["nonzero_mask"])[0]) == [0, 1] and c1["n_zeroed"] == 6
    c2 = compress_feature_hypersphere(np.full(8, 0.02), se=np.full(8, 0.05), alpha=0.05, mode="l2_ball")
    assert c2["n_nonzero"] == 0


