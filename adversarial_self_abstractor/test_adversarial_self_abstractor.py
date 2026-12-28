"""Fast unit tests for adversarial_self_abstractor components (CPU/GPU agnostic)."""
import sys
from pathlib import Path
import numpy as np

_MOTIFSCAN_ROOT = Path("/home/agy/.gemini/antigravity-cli/scratch/motifscan")
if _MOTIFSCAN_ROOT.is_dir() and str(_MOTIFSCAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_MOTIFSCAN_ROOT))
_SAN_ROOT = Path(__file__).resolve().parent.parent
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))

from adversarial_self_abstractor.models_biophys import BiophysicalModel
from adversarial_self_abstractor.models_e2e import (
    DilatedSequenceNet,
    MultiScaleExpressionNet,
    auroc_score,
    evaluate_kmer_critic,
    train_critic,
    train_e2e_generator,
    train_expression_model,
    predict_expression,
)


def _pwm(cons, strength=0.94):
    bases = "ACGT"
    m = np.full((4, len(cons)), (1.0 - strength) / 3.0)
    for j, ch in enumerate(cons):
        m[bases.index(ch), j] = strength
    return m


def test_auroc_exact():
    assert abs(auroc_score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) - 1.0) < 1e-9
    assert abs(auroc_score([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) - 0.5) < 1e-9


def test_e2e_generator_and_biophys_roundtrip():
    rng = np.random.default_rng(0)
    bases = np.array(list("ACGT"))
    seqs = ["".join(rng.choice(bases, size=50)) for _ in range(120)]
    # Plant a strong motif in half of sequences
    for i in range(60):
        seqs[i] = seqs[i][:15] + "GATAAGAT" + seqs[i][23:]
    tr, va = seqs[:90], seqs[90:]
    y_tr = np.array([1.0 if "GATAAGAT" in s else 0.0 for s in tr])
    y_va = np.array([1.0 if "GATAAGAT" in s else 0.0 for s in va])

    g_e2e, stats = train_e2e_generator(tr, va, hidden=16, epochs=2, batch_size=32, seed=0)
    sampled = g_e2e.sample(20, 50, seed=1)
    assert len(sampled) == 20 and all(len(s) == 50 for s in sampled)

    bio = BiophysicalModel(
        [{"name": "GATA", "counts": _pwm("GATAAGAT")}],
        stranded=False, markov_order=1, use_syntax=True, affinity_mode="boltzmann",
    ).fit_generative(tr).fit_expression(tr, y_tr)
    gen_b = bio.generate(20, seed=2, length=50)["sequences"]
    assert len(gen_b) == 20
    pred_b = bio.predict_expression(va)
    assert pred_b.shape == (len(va),)

    km = evaluate_kmer_critic(tr[:40], gen_b, va[:15], gen_b[:15], k=4, steps=20)
    assert 0.0 <= km["test_auroc"] <= 1.0

    m1, _ = train_expression_model(DilatedSequenceNet(hidden=16), tr, y_tr, va, y_va, epochs=2, batch_size=32, seed=0)
    m2, _ = train_expression_model(MultiScaleExpressionNet(hidden=12), tr, y_tr, va, y_va, epochs=2, batch_size=32, seed=1)
    assert predict_expression(m1, va).shape == (len(va),)
    assert predict_expression(m2, va).shape == (len(va),)


def test_gc_mixture_and_deduplication_and_binary_readout():
    from adversarial_self_abstractor.genint_syntax_ext import compare_syntax_sequences, deduplicate_motifs
    rng = np.random.default_rng(11)
    # Create bimodal GC dataset: half 30% GC, half 70% GC
    seqs, y = [], []
    for i in range(240):
        p = [0.35, 0.15, 0.15, 0.35] if i < 120 else [0.15, 0.35, 0.35, 0.15]
        s = "".join(rng.choice(list("ACGT"), size=60, p=p))
        if i % 2 == 0:
            s = s[:20] + "GATAAGAT" + s[28:]
            y.append(1.0)
        else:
            y.append(0.0)
        seqs.append(s)

    # Deduplication catches near-identical sibling
    raw_m = [
        {"name": "GATA1", "counts": _pwm("GATAAGAT")},
        {"name": "GATA_dup", "counts": _pwm("GATAAGAC")},
        {"name": "EBOX", "counts": _pwm("CACGTGAC")},
    ]
    kept, dropped = deduplicate_motifs(raw_m, sim_threshold=0.65)
    assert len(kept) == 2 and len(dropped) == 1

    # Single Markov fails to match bimodal GC std; 4-component GC mixture captures it!
    bio_k1 = BiophysicalModel(kept, bg_components=1, markov_order=1).fit_generative(seqs)
    bio_k4 = BiophysicalModel(kept, bg_components=4, markov_order=1).fit_generative(seqs)
    c1 = compare_syntax_sequences(seqs, bio_k1.generate(240, seed=3, length=60), bio_k1.gen_model)
    c4 = compare_syntax_sequences(seqs, bio_k4.generate(240, seed=3, length=60), bio_k4.gen_model)
    assert c4["gc"]["gc_ks"] < c1["gc"]["gc_ks"] - 0.10, f"GC mixture didn't improve KS: {c4['gc']} vs {c1['gc']}"

    # Binary logistic readout produces calibrated probabilities in (0, 1)
    bio_k4.fit_expression(seqs, np.array(y), binary=True)
    probs = bio_k4.predict_expression(seqs[:20])
    assert probs.min() > 0.0 and probs.max() < 1.0 and auroc_score(y[:20], probs) > 0.85


def test_residual_hunter_detects_full_vs_empty_black_box():
    """Verify Residual Black-Box Hunter sees trapped signal when bio is incomplete, and ~0 when bio is complete."""
    from adversarial_self_abstractor.models_e2e import train_residual_hunter
    rng = np.random.default_rng(17)
    bases = np.array(list("ACGT"))
    seqs = ["".join(rng.choice(bases, size=50)) for _ in range(360)]
    y = np.zeros(len(seqs), dtype=float)
    for i in range(len(seqs)):
        if i % 2 == 0:
            seqs[i] = seqs[i][:15] + "GATAAGAT" + seqs[i][23:]
            y[i] += 2.0
        y[i] += rng.normal(0.0, 0.05)

    # Case 1: Empty biophysical predictor (predicts constant mean) -> residual hunter captures strong R^2!
    mean_pred = np.full(len(seqs), y[:240].mean())
    _, info_full = train_residual_hunter(
        seqs[:240], y[:240], mean_pred[:240],
        seqs[240:300], y[240:300], mean_pred[240:300],
        seqs[300:], y[300:], mean_pred[300:],
        binary=False, hidden=24, epochs=10, seed=0,
    )
    assert info_full["residual_test_r2"] > 0.4, f"Expected residual hunter to detect missing motif: {info_full}"

    # Case 2: Exact biophysical predictor (zero systematic residual) -> residual hunter sees ~0!
    oracle_pred = np.array([2.0 if "GATAAGAT" in s else 0.0 for s in seqs])
    _, info_empty = train_residual_hunter(
        seqs[:240], y[:240], oracle_pred[:240],
        seqs[240:300], y[240:300], oracle_pred[240:300],
        seqs[300:], y[300:], oracle_pred[300:],
        binary=False, hidden=24, epochs=6, seed=0,
    )
    assert info_empty["blackbox_var_fraction_remaining"] < 0.02, f"Expected empty black box: {info_empty}"


def test_continuous_boltzmann_pwm_extractor_recovers_degenerate_motif_with_noise():
    """Verify zero-k-mer continuous Boltzmann PWM extraction recovers a degenerate/fuzzy motif
    from continuous AI-advantage weights even under heavy experimental noise outliers."""
    from adversarial_self_abstractor.constructor import (
        compute_continuous_ai_advantage,
        extract_missing_motif_continuous_e2e,
    )
    from adversarial_self_abstractor.genint_syntax_ext import motif_pfm_similarity

    rng = np.random.default_rng(42)
    bases = np.array(list("ACGT"))
    # Degenerate 8-bp motif: [AG][CT]GATA[AG][CT] -> 16 exact 8-mer variants (dilutes discrete k-mers!)
    true_pfm = np.array([
        [0.48, 0.02, 0.02, 0.94, 0.02, 0.94, 0.48, 0.02],  # A
        [0.02, 0.48, 0.02, 0.02, 0.02, 0.02, 0.02, 0.48],  # C
        [0.48, 0.02, 0.94, 0.02, 0.02, 0.02, 0.48, 0.02],  # G
        [0.02, 0.48, 0.02, 0.02, 0.94, 0.02, 0.02, 0.48],  # T
    ], dtype=float)

    def _sample_degenerate_site():
        return "".join(rng.choice(bases, p=true_pfm[:, j]) for j in range(8))

    N = 400
    seqs, bg_seqs = [], []
    y = np.zeros(N, dtype=float)
    pred_bio = np.zeros(N, dtype=float)
    pred_ai = np.zeros(N, dtype=float)

    for i in range(N):
        s = "".join(rng.choice(bases, size=50))
        bg_seqs.append("".join(rng.choice(bases, size=50)))
        if i < 180:
            # True missing degenerate motif: AI predicts it well, bio misses it -> HIGH w_adv
            pos = int(rng.integers(5, 37))
            s = s[:pos] + _sample_degenerate_site() + s[pos + 8 :]
            y[i] = 2.5 + rng.normal(0.0, 0.15)
            pred_bio[i] = 0.0
            pred_ai[i] = 2.4 + rng.normal(0.0, 0.15)
        elif i < 220:
            # Noisy outliers (no motif): BOTH bio and AI fail -> LOW w_adv!
            y[i] = 4.0
            pred_bio[i] = 0.0
            pred_ai[i] = 0.0
        else:
            # Normal background: both predict ~0
            y[i] = rng.normal(0.0, 0.15)
            pred_bio[i] = 0.0
            pred_ai[i] = rng.normal(0.0, 0.15)
        seqs.append(s)

    w_adv = compute_continuous_ai_advantage(y, pred_bio, pred_ai, task="regression")
    # AI-advantage weights must strongly favor true motif sequences over noisy outliers
    assert float(np.mean(w_adv[:180])) > 3.0 * float(np.mean(w_adv[180:220])), (
        f"Expected w_adv to suppress noisy outliers: motif={np.mean(w_adv[:180]):.2f}, outlier={np.mean(w_adv[180:220]):.2f}"
    )

    extracted = extract_missing_motif_continuous_e2e(
        seqs, bg_seqs, ai_adv_weights=w_adv, width=8, n_restarts=6, steps=140, seed=0
    )
    assert extracted is not None, "Continuous Boltzmann PWM extractor failed to discover degenerate motif"
    p_ext = extracted["counts"] / extracted["counts"].sum(axis=0, keepdims=True)
    sim = motif_pfm_similarity(p_ext, true_pfm)
    assert sim > 0.80, f"Continuous extracted PFM similarity too low ({sim:.3f}); stats={extracted['discovery_stats']}"
    assert extracted["discovery_stats"]["method"] == "continuous_boltzmann_pwm"
