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
