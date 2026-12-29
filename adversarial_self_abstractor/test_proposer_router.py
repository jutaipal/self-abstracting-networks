"""Tests for Three-Tier Proposer Separation: SIMPLE vs. FQW-JTH (Zero-Prior) vs. EKI (Human/LLM) vs. MIXED."""
import sys
from pathlib import Path
import numpy as np
import torch

_SAN_ROOT = Path(__file__).resolve().parent.parent
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))

from adversarial_self_abstractor.eki import EKIPrior
from adversarial_self_abstractor.fqw_engine import SCOPES_EXPANDED, build_quotiented_fqw_catalog
from adversarial_self_abstractor.models_e2e import DilatedSequenceNet, train_expression_model
from adversarial_self_abstractor.proposer_router import run_mixed_self_abstraction


def _pwm(cons, strength=0.92):
    b2i = {"A": 0, "C": 1, "G": 2, "T": 3}
    m = np.full((4, len(cons)), (1.0 - strength) / 3.0, dtype=np.float64)
    for j, ch in enumerate(cons):
        m[b2i[ch], j] = strength
    return m


def _rc(s):
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def _to_oh(seqs, dev):
    b2i = {"A": 0, "C": 1, "G": 2, "T": 3}
    arr = np.zeros((len(seqs), 4, len(seqs[0])), dtype=np.float32)
    for r, s in enumerate(seqs):
        for j, ch in enumerate(s):
            arr[r, b2i[ch], j] = 1.0
    return torch.from_numpy(arr).to(dev)


def test_expanded_fqw_matrix_quotients_cleanly():
    """Verify expanded FQW-JTH matrix (288 syntactic tuples with Twin-Boltzmann gate) collapses cleanly via behavioral quotienting."""
    q_std = build_quotiented_fqw_catalog(C=4, L=24, local_w=8, seed=0)
    q_exp = build_quotiented_fqw_catalog(C=4, L=24, local_w=8, scopes=SCOPES_EXPANDED, seed=0)
    assert q_std["n_syntactic"] == 192 and q_std["n_quotient"] < 70
    assert q_exp["n_syntactic"] == 288 and q_exp["n_quotient"] > q_std["n_quotient"]
    assert q_exp["n_quotient"] < 105, f"Expected strong behavioral compression, got {q_exp['n_quotient']}/288"


def test_mixed_fqw_jth_and_eki_beats_either_alone_and_rejects_bad_eki_prior():
    """2-mechanism sequence benchmark:
      - Motif A ('GATAAGAT'): injected softly via EKI:human (slightly corrupted at 1 bp to test soft revision!)
      - Motif B ('CACGTGAC'): completely UNKNOWN to EKI -> must be discovered from scratch by FQW-JTH!
      - Decoy EKI:llm ('TTTTTTTT'): false prior -> must be REJECTED by reversible MDL gate!
    Verify MIXED (simple -> eki -> fqw_jth) beats EKI-only AND cleanly separates provenance.
    """
    rng = np.random.default_rng(19)
    bases = np.array(list("ACGT"))
    N, L = 520, 48
    seqs, y = [], np.zeros(N, dtype=np.float32)
    for i in range(N):
        s = "".join(rng.choice(bases, size=L))
        val = 0.0
        if i % 2 == 0:
            p1 = int(rng.integers(2, 16))
            m1 = "GATAAGAT" if rng.random() < 0.5 else _rc("GATAAGAT")
            s = s[:p1] + m1 + s[p1 + 8 :]
            val += 2.0
        if (i // 2) % 2 == 0:
            p2 = int(rng.integers(26, 38))
            m2 = "CACGTGAC" if rng.random() < 0.5 else _rc("CACGTGAC")
            s = s[:p2] + m2 + s[p2 + 8 :]
            val += 2.0
        y[i] = val + rng.normal(0.0, 0.15)
        seqs.append(s)

    cnn, _ = train_expression_model(
        DilatedSequenceNet(hidden=24), seqs[:360], y[:360], seqs[360:], y[360:],
        epochs=16, batch_size=64, seed=0,
    )
    dev = next(cnn.parameters()).device
    cnn.eval()
    X_tr, X_va = _to_oh(seqs[:360], dev), _to_oh(seqs[360:], dev)
    y_tr, y_va = torch.from_numpy(y[:360]).to(dev), torch.from_numpy(y[360:]).to(dev)

    # Human EKI injects slightly noisy Motif A; LLM EKI injects a completely bogus decoy motif
    eki_priors = [
        EKIPrior(
            name="GATA_known_noisy",
            kind="pfm_motif",
            payload=_pwm("GATAAGAC", strength=0.80),  # 1-bp mismatch at pos 7 -> tests soft revision!
            source="EKI:human",
            rationale="Known erythroid motif (soft prior, revisable)",
        ),
        EKIPrior(
            name="Bogus_polyT_decoy",
            kind="pfm_motif",
            payload=_pwm("TTTTTTTT", strength=0.92),
            source="EKI:llm",
            rationale="Deliberately wrong decoy prior to test MDL rejection",
        ),
    ]

    # 1. Pure EKI-only (simple -> eki -> eki): accepts GATA, REJECTS bogus decoy, misses unknown CACGTGAC
    res_eki = run_mixed_self_abstraction(
        lambda x: cnn(x), X_tr, y_tr, X_va, y_va,
        eki_priors=eki_priors,
        schedule=("simple", "eki", "eki"),
        seed=0,
    )
    accepted_eki_names = [m["name"] for m in res_eki["term_provenance"]]
    assert "EKI:GATA_known_noisy" in accepted_eki_names, f"Valid EKI prior should be accepted: {res_eki['history']}"
    assert "EKI:Bogus_polyT_decoy" not in accepted_eki_names, f"Bogus EKI prior must be rejected: {res_eki['history']}"
    assert 0.35 < res_eki["final_stats"]["val_r2"] < 0.65  # explains only ~half the variance!

    # 2. MIXED (simple -> eki -> fqw_jth): EKI handles known Motif A, then FQW-JTH discovers unknown Motif B!
    res_mixed = run_mixed_self_abstraction(
        lambda x: cnn(x), X_tr, y_tr, X_va, y_va,
        eki_priors=eki_priors,
        schedule=("simple", "eki", "fqw_jth"),
        fqw_tier="fast",
        max_round_seconds=20.0,
        seed=0,
    )
    sources = {m["source"] for m in res_mixed["term_provenance"]}
    assert "EKI:human" in sources and "FQW-JTH:fast" in sources, (
        f"Expected both EKI:human and FQW-JTH:fast in provenance, got {res_mixed['term_provenance']}"
    )
    assert res_mixed["final_stats"]["val_r2"] > res_eki["final_stats"]["val_r2"] + 0.30, (
        f"MIXED must strongly beat EKI-only: mixed={res_mixed['final_stats']}, eki={res_eki['final_stats']}"
    )
    assert res_mixed["final_stats"]["mdl_bits"] < res_eki["final_stats"]["mdl_bits"] - 0.15


def test_visionary_vector_tier_discovers_shoulder_and_destructor_kills_noise():
    """Verify `tier='visionary_vector'` pilot in proposer_router:
      1. Discovers a hidden continuous flank-shoulder nonlinear interaction (improving val R2 & MDL).
      2. Destructor cleanly rejects weak visions on pure Gaussian noise (0% false discovery!).
    """
    rng = np.random.default_rng(42)
    N, C, L = 420, 6, 16
    X = rng.normal(0.0, 1.0, size=(N, C, L)).astype(np.float32)
    # Main peak linear signal on ch 0 + hidden flank-shoulder nonlinear interaction on ch 2 * ch 4!
    peak_sig = 0.8 * X[:, 0, :].mean(axis=-1)
    ch2_pk = np.maximum(0.0, X[:, 2, :]).max(axis=-1)
    ch4_pk = np.maximum(0.0, X[:, 4, :]).max(axis=-1)
    shoulder_sig = 1.6 * (ch2_pk * ch4_pk)
    y = (peak_sig + shoulder_sig + rng.normal(0.0, 0.25, size=N)).astype(np.float32)

    X_tr, X_va = torch.from_numpy(X[:300]), torch.from_numpy(X[300:])
    y_tr, y_va = torch.from_numpy(y[:300]), torch.from_numpy(y[300:])
    zero_bb = lambda x: torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)

    # 1. Real hidden flank-shoulder interaction -> visionary_vector should discover and strongly beat simple-only!
    res_s = run_mixed_self_abstraction(zero_bb, X_tr, y_tr, X_va, y_va, schedule=("simple",), seed=0)
    res_v = run_mixed_self_abstraction(zero_bb, X_tr, y_tr, X_va, y_va, schedule=("simple", "visionary_vector"), seed=0)
    assert res_v["final_stats"]["val_r2"] > res_s["final_stats"]["val_r2"] + 0.15, (
        f"visionary_vector should strongly beat simple: v={res_v['final_stats']} vs s={res_s['final_stats']}"
    )
    assert any(m["source"] == "visionary_vector" for m in res_v["term_provenance"])

    # 2. Pure noise -> Destructor MDL gate MUST reject the weak visionary proposal!
    y_noise = torch.from_numpy(rng.normal(0.0, 1.0, size=N).astype(np.float32))
    res_n = run_mixed_self_abstraction(
        zero_bb, X_tr, y_noise[:300], X_va, y_noise[300:],
        schedule=("visionary_vector",), seed=1,
    )
    assert res_n["n_accepted_terms"] == 0, f"Destructor must kill pure-noise weak vision, got {res_n['history']}"
