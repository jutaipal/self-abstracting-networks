"""Fast unit tests for protein_dms encoding, biophysical hypotheses, and residual hunter."""
import sys
from pathlib import Path
import numpy as np

_SAN_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))

from adversarial_self_abstractor.protein_dms.encoding import (
    AA_ALPHABET,
    apply_mutations,
    encode_aa_onehot,
    hamming_orders,
    parse_mutant_code,
    seq_to_mutant_code,
    split_dms_mutational_order,
)
from adversarial_self_abstractor.protein_dms.models_biophys import (
    AdditiveEnergyModel,
    ComposedThermodynamicContactModel,
    ThreeStateFoldingBindingModel,
    TwoStateThermodynamicModel,
)
from adversarial_self_abstractor.protein_dms.models_e2e import (
    ProteinAttentionNet,
    ProteinDilatedCNN,
    predict_protein_nn,
    train_protein_nn,
)


def test_mutant_parsing_and_zero_leakage_split():
    wt = "ACDEFGHIKLMNPQRSTVWY"
    s = parse_mutant_code("A1V:D3E", wt)
    assert s[0] == "V" and s[2] == "E"
    assert seq_to_mutant_code(s, wt) == "A1V:D3E"
    assert encode_aa_onehot([wt, s]).shape == (2, 20, 20)

    # Verify zero sequence overlap between train/val/test and all triples in test
    rng = np.random.default_rng(0)
    seqs = [wt]
    for i in range(20):
        seqs.append(apply_mutations(wt, [(i, AA_ALPHABET[(i + 1) % 20])]))
    for k in range(40):
        i, j = rng.choice(20, size=2, replace=False)
        seqs.append(apply_mutations(wt, [(int(i), AA_ALPHABET[(int(i) + 2) % 20]), (int(j), AA_ALPHABET[(int(j) + 3) % 20])]))
    for k in range(10):
        ps = rng.choice(20, size=3, replace=False)
        seqs.append(apply_mutations(wt, [(int(p), AA_ALPHABET[(int(p) + 4) % 20]) for p in ps]))
    y = rng.normal(size=len(seqs))
    sp = split_dms_mutational_order(seqs, y, wt, seed=0)
    tr_set, va_set, te_set = set(sp["train"][0]), set(sp["val"][0]), set(sp["test"][0])
    assert not (tr_set & va_set) and not (tr_set & te_set) and not (va_set & te_set)
    assert (sp["train"][2] < 3).all() and (sp["val"][2] < 3).all()
    assert (sp["test"][2] == 3).sum() == 10


def test_biophys_portfolio_and_blackbox_smoke():
    wt = "MQYKLILNGKTLKGETTTEAVD"
    rng = np.random.default_rng(3)
    seqs = [wt]
    for i in range(len(wt)):
        for k in range(1, 5):
            seqs.append(apply_mutations(wt, [(i, AA_ALPHABET[(i + k) % 20])]))
    for _ in range(100):
        i, j = rng.choice(len(wt), size=2, replace=False)
        seqs.append(apply_mutations(wt, [(int(i), AA_ALPHABET[(int(i) + 1) % 20]), (int(j), AA_ALPHABET[(int(j) + 2) % 20])]))
    y = rng.normal(size=len(seqs))
    tr_s, va_s = seqs[:140], seqs[140:]
    tr_y, va_y = y[:140], y[140:]

    for mod in (
        AdditiveEnergyModel(wt),
        TwoStateThermodynamicModel(wt),
        ThreeStateFoldingBindingModel(wt),
        ComposedThermodynamicContactModel(wt, active_pairs=[(2, 15)], three_state=True),
    ):
        mod.fit_dms(tr_s, tr_y, va_s, va_y, epochs=15, lr=0.05)
        p = mod.predict(va_s)
        assert p.shape == (len(va_s),) and np.all(np.isfinite(p))

    m1, _ = train_protein_nn(ProteinDilatedCNN(hidden=16), tr_s, tr_y, va_s, va_y, epochs=2, batch_size=32)
    m2, _ = train_protein_nn(ProteinAttentionNet(seq_len=len(wt), wt_seq=wt, d_model=16, n_heads=2, n_layers=1), tr_s, tr_y, va_s, va_y, epochs=2, batch_size=32)
    assert predict_protein_nn(m1, va_s).shape == (len(va_s),)
    assert predict_protein_nn(m2, va_s).shape == (len(va_s),)


def test_mdl_compression_batch_eig_and_cli_dms_parser():
    from adversarial_self_abstractor.cli import build_parser
    from adversarial_self_abstractor.protein_dms.compression import (
        compress_and_refactor_dms_model,
        select_batch_eig_dms,
    )

    wt = "MQYKLILNGKTLKGETTTEAVD"
    rng = np.random.default_rng(11)
    seqs = [wt]
    for i in range(len(wt)):
        for k in range(1, 5):
            seqs.append(apply_mutations(wt, [(i, AA_ALPHABET[(i + k) % 20])]))
    for _ in range(120):
        i, j = rng.choice(len(wt), size=2, replace=False)
        seqs.append(apply_mutations(wt, [(int(i), AA_ALPHABET[(int(i) + 1) % 20]), (int(j), AA_ALPHABET[(int(j) + 2) % 20])]))
    y = rng.normal(size=len(seqs))
    tr_s, va_s, pool_s = seqs[:130], seqs[130:170], seqs[170:]
    tr_y, va_y = y[:130], y[130:170]

    mod = ComposedThermodynamicContactModel(wt, active_pairs=[(2, 15)], three_state=True).fit_dms(tr_s, tr_y, va_s, va_y, epochs=20, lr=0.05)
    comp_m, rep, _ = compress_and_refactor_dms_model(mod, tr_s, tr_y, va_s, va_y, fine_tune_epochs=10)
    assert rep["after_compression"]["k_eff"] <= rep["before_compression"]["k_eff"]
    assert np.all(np.isfinite(comp_m.predict(va_s)))

    eig = select_batch_eig_dms(comp_m, {}, None, None, wt, tr_s, pool_s, n_select=10)
    assert len(eig["selected_sequences"]) == 10 and eig["batch_param_eig_bits"] >= 0.0

    args = build_parser().parse_args(["dms", "--dataset", "x.csv", "--out", "out_dir", "--span", "1:22"])
    assert args.cmd == "dms" and args.span == "1:22" and not args.no_compress


def test_continuous_ai_advantage_filters_noise_outliers():
    from adversarial_self_abstractor.constructor import compute_continuous_ai_advantage
    from adversarial_self_abstractor.protein_dms.models_e2e import compute_dms_ai_advantage_weights

    # Point 0: AI nails it, bio fails (true missing mechanism -> highest weight!)
    # Point 1: BOTH fail equally (noisy outlier -> low weight!)
    # Point 2: bio beats AI (lowest weight!)
    y = np.array([2.0, 2.0, 2.0])
    pred_bio = np.array([0.0, 0.0, 2.0])
    pred_ai = np.array([2.0, 0.0, 0.0])
    w_dna = compute_continuous_ai_advantage(y, pred_bio, pred_ai, task="regression")
    w_dms = compute_dms_ai_advantage_weights(y, pred_bio, pred_ai)
    assert w_dna[0] > w_dna[1] > w_dna[2] > 0.0
    assert w_dms[0] > w_dms[1] > w_dms[2] > 0.0
