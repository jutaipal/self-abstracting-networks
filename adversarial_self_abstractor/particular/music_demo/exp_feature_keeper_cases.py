#!/usr/bin/env python3
"""Real-World & Synthetic Cases for the Feature-Keeper Self-Abstractor (`feature_keeper.py`).

Tests all three Feature-Keeper engines across 4 concrete cases:
  - Case 1 (Synthetic Epistasis): `MaxEntFeatureKeeper` — independent-pair cancellation +
    Type-I cooperative & Type-II pure XOR epistasis recovery + moment-faithful rebuilding.
  - Case 2 (Real Unsupervised DNA Genomes): `CausalFeatureKeeper` on Bacteriophage Lambda
    (48.5 kb) & Phage T7 (39.9 kb), strict 70/15/15 contiguous Train/Val/Test split —
    peels codon/dinucleotide/periodic laws, rebuilds novel synthetic phage DNA (checking
    2-mer/3-mer fidelity vs unseen Test + 0% verbatim 30-bp copying), and verifies L=0 on null.
  - Case 3 (Real Unsupervised Classical Music): `CausalFeatureKeeper` on Mozart String Quartets
    (strict whole-quartet Train/Val/Test split) — peels melodic voice-leading & dyadic lag
    laws, rebuilds brand-new Mozart-style phrases (bigram/trigram fidelity + 0% 12-note copying),
    and ranks unseen Test movements by individuality surprisal ("what makes a movement special").
  - Case 4 (Supervised Self-Abstractor Bridge): `FeatureKeeperProposerBridge` acting as Tier-0.5
    statistical gate on real intact 80-bp yeast promoters (`deboer_glu.txt.gz`), verifying
    biological discovery on real residuals and clean L=0 rejection on permuted labels.
"""
import gzip
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from adversarial_self_abstractor.feature_keeper import (
    CausalFeatureKeeper,
    FeatureKeeperProposerBridge,
    MaxEntFeatureKeeper,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_curated_pd_corpus

OUT_PATH = Path(__file__).parent / "results" / "exp_feature_keeper_cases_results.json"
GENOMICS_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/genomics_data")
YEAST_PATH = Path("/tmp/yeast_real_data/deboer_glu.txt.gz")


def read_fasta(path: Path) -> str:
    parts = []
    with open(path, "r") as f:
        for line in f:
            if not line.startswith(">"):
                parts.append(line.strip().upper())
    return "".join(c for c in "".join(parts) if c in "ACGT")


def kmer_profile(seqs, V, k):
    counts = np.zeros(V ** k, dtype=np.float64)
    for s in seqs:
        arr = np.asarray(s, dtype=np.int64)
        if len(arr) < k:
            continue
        code = np.zeros(len(arr) - k + 1, dtype=np.int64)
        for j in range(k):
            code = code * V + arr[j:len(arr) - k + 1 + j]
        np.add.at(counts, code, 1.0)
    return counts / max(counts.sum(), 1.0)


def verbatim_copy_rate(train_seqs, rebuilt_seqs, win=24):
    """Fraction of `win`-length windows in rebuilt sequences that appear verbatim in Train."""
    tr_set = set()
    for s in train_seqs:
        arr = np.asarray(s, dtype=np.int64)
        for i in range(0, len(arr) - win + 1):
            tr_set.add(arr[i:i + win].tobytes())
    hits, total = 0, 0
    for s in rebuilt_seqs:
        arr = np.asarray(s, dtype=np.int64)
        for i in range(0, len(arr) - win + 1, max(1, win // 4)):
            total += 1
            if arr[i:i + win].tobytes() in tr_set:
                hits += 1
    return hits / max(total, 1)


def run_case1_epistasis():
    print("\n================ CASE 1: SYNTHETIC EPISTASIS & SHADOW CANCELLATION (`MaxEntFeatureKeeper`) ================")
    d = 8
    gt = MaxEntFeatureKeeper(d=d, max_order=2)
    nm2id = {n: i for i, n in enumerate(gt.feat_names)}
    true_terms = {"x0": 1.4, "x1": -1.3, "x2*x3": 1.8, "x4*x5": 2.2, "x4": -1.1, "x5": -1.1}
    lg = np.zeros(len(gt.states))
    for nm, w in true_terms.items():
        lg += w * gt.Phi_states[:, nm2id[nm]]
    lg -= lg.max()
    p_true = np.exp(lg); p_true /= p_true.sum()
    rng = np.random.default_rng(42)
    Z_tr = gt.states[rng.choice(len(gt.states), size=4000, p=p_true)]
    Z_va = gt.states[rng.choice(len(gt.states), size=1500, p=p_true)]
    Z_te = gt.states[rng.choice(len(gt.states), size=1500, p=p_true)]

    fk = MaxEntFeatureKeeper(d=d, max_order=2).fit(
        Z_tr, Z_va=Z_va, max_layers=6, per_layer_k=3, n_null=39, alpha=0.05, rule_cost_bits=3.0, seed=42,
    )
    sel = [fk.feat_names[i] for i in fk.active_ids]
    Z_reb = fk.rebuild(3000, seed=99)
    # Compare ALL 36 order-1+2 empirical moments between rebuilt and unseen Test!
    m_te = np.mean(fk.eval_features(Z_te), axis=0)
    m_reb = np.mean(fk.eval_features(Z_reb), axis=0)
    mom_r = float(np.corrcoef(m_te, m_reb)[0, 1])

    Z_null = rng.integers(0, 2, size=(1500, d)).astype(np.float64)
    fk_null = MaxEntFeatureKeeper(d=d, max_order=2).fit(Z_null, max_layers=4, n_null=39, rule_cost_bits=3.0, seed=7)
    res = dict(
        selected=sel,
        independent_pair_x0x1_cancelled=("x0*x1" not in sel),
        type1_x2x3_found=("x2*x3" in sel),
        type2_xor_x4x5_found=("x4*x5" in sel),
        noise_fps=sum(1 for n in sel if "x6" in n or "x7" in n),
        test_nll_bits=round(fk.nll_bits_per_sample(Z_te), 4),
        uniform_bits=float(d),
        entropy_bits=round(fk.entropy_bits(), 4),
        rebuilt_moment_r=round(mom_r, 4),
        null_selected=len(fk_null.active_ids),
        stop_reason=fk.stop_reason,
    )
    print(f"  Selected={sel} | x0*x1 cancelled={res['independent_pair_x0x1_cancelled']} | Type-I={res['type1_x2x3_found']} | Type-II XOR={res['type2_xor_x4x5_found']} | noise_FPs={res['noise_fps']}")
    print(f"  Test NLL={res['test_nll_bits']:.4f}b (vs 8.0b uniform) | H(Q)={res['entropy_bits']:.4f}b | Rebuilt moment r={res['rebuilt_moment_r']:.4f} | Null FPs={res['null_selected']}")
    return res


def run_case2_real_dna_genomes():
    print("\n================ CASE 2: REAL UNSUPERVISED PHAGE GENOMES (`CausalFeatureKeeper`) ================")
    bmap = {"A": 0, "C": 1, "G": 2, "T": 3}
    out = {}
    for gname, fname in [("phage_lambda", "phage_lambda.fasta"), ("phage_t7", "phage_t7.fasta")]:
        seq_str = read_fasta(GENOMICS_DIR / fname)
        arr = np.array([bmap[c] for c in seq_str], dtype=np.int64)
        N = len(arr)
        i1, i2 = int(0.70 * N), int(0.85 * N)
        s_tr, s_va, s_te = [arr[:i1]], [arr[i1:i2]], [arr[i2:]]

        # Base-prior NLL (L=0)
        fk0 = CausalFeatureKeeper(vocab_size=4, token_names=("A", "C", "G", "T"))
        fk0.fit(s_tr, seqs_va=s_va, max_layers=0)
        base_te = fk0.nll_bits_per_symbol(s_te)

        fk = CausalFeatureKeeper(
            vocab_size=4, token_names=("A", "C", "G", "T"),
            single_lags=(1, 2, 3, 4, 6), pair_lags=((1, 2), (1, 3), (2, 3), (3, 6)),
        ).fit(s_tr, seqs_va=s_va, max_layers=12, per_layer_k=4, n_null=39, alpha=0.05, min_count=40, seed=42)

        te_nll = fk.nll_bits_per_symbol(s_te)
        ent = fk.conditional_entropy_bits(s_te)
        rebuilt = fk.rebuild(n_samples=10, length=1000, seed=7)
        r2 = float(np.corrcoef(kmer_profile(s_te, 4, 2), kmer_profile(rebuilt, 4, 2))[0, 1])
        r3 = float(np.corrcoef(kmer_profile(s_te, 4, 3), kmer_profile(rebuilt, 4, 3))[0, 1])
        copy_rate = verbatim_copy_rate(s_tr, rebuilt, win=24)

        # Shuffled-base null control
        rng = np.random.default_rng(11)
        shuf_tr = [rng.permutation(arr[:i1])]
        fk_null = CausalFeatureKeeper(
            vocab_size=4, token_names=("A", "C", "G", "T"),
            single_lags=(1, 2, 3, 4, 6), pair_lags=((1, 2), (1, 3), (2, 3), (3, 6)),
        ).fit(shuf_tr, max_layers=4, per_layer_k=4, n_null=39, alpha=0.05, min_count=40, seed=42)

        top_rules = [r.name for r in fk.rules[:8]]
        out[gname] = dict(
            length_bp=N,
            n_layers=len(fk.history),
            n_rules=len(fk.rules),
            stop_reason=fk.stop_reason,
            base_test_bits_per_bp=round(base_te, 4),
            fk_test_bits_per_bp=round(te_nll, 4),
            test_total_bits_saved=round((base_te - te_nll) * (len(s_te[0]) - fk.max_lag), 1),
            entropy_bits_per_bp=round(ent, 4),
            rebuilt_dinuc_r=round(r2, 4),
            rebuilt_trinuc_r=round(r3, 4),
            rebuilt_24bp_verbatim_copy_rate=round(copy_rate, 5),
            shuffled_null_rules=len(fk_null.rules),
            top_rules=top_rules,
        )
        o = out[gname]
        print(f"  [{gname:12s}, {N:5d}bp] L={o['n_layers']:2d} ({o['n_rules']:2d} rules, {o['stop_reason']}) | Test={o['base_test_bits_per_bp']:.4f} -> {o['fk_test_bits_per_bp']:.4f} b/bp (+{o['test_total_bits_saved']:.1f}b)")
        print(f"    H(Q)={o['entropy_bits_per_bp']:.4f} b/bp | Rebuilt fidelity: 2-mer r={o['rebuilt_dinuc_r']:.4f}, 3-mer r={o['rebuilt_trinuc_r']:.4f} | 24-bp copy={o['rebuilt_24bp_verbatim_copy_rate']:.4f} | ShufNull rules={o['shuffled_null_rules']}")
        print(f"    Top laws: {top_rules}")
    return out


def run_case3_real_mozart():
    print("\n================ CASE 3: REAL UNSUPERVISED MOZART QUARTETS (`CausalFeatureKeeper`) ================")
    splits, _ = load_curated_pd_corpus("Mozart")
    # Quantize melodic intervals to 11 classes: {-5..+5} semitones (0=leap<= -5 .. 5=unison .. 10=leap>= +5)
    tok_names = ("-5-", "-4", "-3", "-2", "-1", "0", "+1", "+2", "+3", "+4", "+5+")
    def to_iv_seq(m):
        iv = np.clip(np.asarray(m.iv, dtype=np.int64), -5, 5) + 5
        return iv

    tr_seqs = [to_iv_seq(m) for m in splits["train"]]
    va_seqs = [to_iv_seq(m) for m in splits["val"]]
    te_mvts = splits["test"]
    te_seqs = [to_iv_seq(m) for m in te_mvts]

    fk0 = CausalFeatureKeeper(vocab_size=11, token_names=tok_names)
    fk0.fit(tr_seqs, seqs_va=va_seqs, max_layers=0)
    base_te = fk0.nll_bits_per_symbol(te_seqs)

    fk = CausalFeatureKeeper(
        vocab_size=11, token_names=tok_names,
        single_lags=(1, 2, 3, 4, 8), pair_lags=((1, 2), (1, 4), (2, 4)),
    ).fit(tr_seqs, seqs_va=va_seqs, max_layers=12, per_layer_k=4, n_null=39, alpha=0.05, min_count=30, seed=42)

    te_nll = fk.nll_bits_per_symbol(te_seqs)
    ent = fk.conditional_entropy_bits(te_seqs)
    rebuilt = fk.rebuild(n_samples=20, length=400, seed=7)
    r1 = float(np.corrcoef(kmer_profile(te_seqs, 11, 1), kmer_profile(rebuilt, 11, 1))[0, 1])
    r2 = float(np.corrcoef(kmer_profile(te_seqs, 11, 2), kmer_profile(rebuilt, 11, 2))[0, 1])
    copy_rate = verbatim_copy_rate(tr_seqs, rebuilt, win=12)

    # Individuality ("What makes each unseen Mozart movement special?")
    indiv = []
    for idx_m, (m, seq) in enumerate(zip(te_mvts, te_seqs)):
        sc = fk.score_individuality(seq)
        m_id = getattr(m, "movement_id", f"mvt_{idx_m}")
        indiv.append((m_id, sc["individuality_surprisal_bits"], sc["nll_bits_per_sym"], sc["top_rule_z"][:2]))
    indiv.sort(key=lambda x: -x[1])

    # Shuffled-note null control
    rng = np.random.default_rng(19)
    shuf_tr = [rng.permutation(s) for s in tr_seqs]
    fk_null = CausalFeatureKeeper(
        vocab_size=11, token_names=tok_names,
        single_lags=(1, 2, 3, 4, 8), pair_lags=((1, 2), (1, 4), (2, 4)),
    ).fit(shuf_tr, max_layers=4, per_layer_k=4, n_null=39, alpha=0.05, min_count=30, seed=42)

    n_te_tok = sum(max(0, len(s) - fk.max_lag) for s in te_seqs)
    res = dict(
        n_layers=len(fk.history),
        n_rules=len(fk.rules),
        stop_reason=fk.stop_reason,
        base_test_bits_per_note=round(base_te, 4),
        fk_test_bits_per_note=round(te_nll, 4),
        test_total_bits_saved=round((base_te - te_nll) * n_te_tok, 1),
        entropy_bits_per_note=round(ent, 4),
        rebuilt_1gram_r=round(r1, 4),
        rebuilt_2gram_r=round(r2, 4),
        rebuilt_12note_verbatim_copy_rate=round(copy_rate, 5),
        shuffled_null_rules=len(fk_null.rules),
        top_rules=[r.name for r in fk.rules[:10]],
        most_individual_test_mvt=dict(mvt=indiv[0][0], excess_surprisal_b=indiv[0][1], nll_b=indiv[0][2]),
        most_typical_test_mvt=dict(mvt=indiv[-1][0], excess_surprisal_b=indiv[-1][1], nll_b=indiv[-1][2]),
    )
    print(f"  [Mozart Test, {n_te_tok} notes] L={res['n_layers']:2d} ({res['n_rules']:2d} rules, {res['stop_reason']}) | Test={res['base_test_bits_per_note']:.4f} -> {res['fk_test_bits_per_note']:.4f} b/note (+{res['test_total_bits_saved']:.1f}b)")
    print(f"    H(Q)={res['entropy_bits_per_note']:.4f} b/note | Rebuilt fidelity: 1-gram r={res['rebuilt_1gram_r']:.4f}, 2-gram r={res['rebuilt_2gram_r']:.4f} | 12-note copy={res['rebuilt_12note_verbatim_copy_rate']:.4f} | ShufNull rules={res['shuffled_null_rules']}")
    print(f"    Top laws: {res['top_rules']}")
    print(f"    Individuality span: most special={indiv[0][0]} ({indiv[0][1]:+.3f} b/note) vs most typical={indiv[-1][0]} ({indiv[-1][1]:+.3f} b/note)")
    return res


def run_case4_supervised_bridge_yeast():
    print("\n================ CASE 4: SUPERVISED SELF-ABSTRACTOR BRIDGE (`FeatureKeeperProposerBridge` on Yeast DNA) ================")
    ACGT_SET = set("ACGT")
    RC_TRANS = str.maketrans("ACGT", "TGCA")
    tr_s, tr_y = [], []
    seen = set()
    with gzip.open(YEAST_PATH, "rt") as f:
        for line in f:
            p = line.strip().split()
            if len(p) != 2 or len(p[0]) != 110:
                continue
            v = p[0].upper()[17:97]
            if len(v) != 80 or not set(v).issubset(ACGT_SET):
                continue
            r = v.translate(RC_TRANS)[::-1]
            c = v if v <= r else r
            if c in seen:
                continue
            seen.add(c)
            if int(hashlib.sha256(c.encode("ascii")).hexdigest(), 16) % 10 < 6:
                tr_s.append(v); tr_y.append(float(p[1]))
    y_tr = np.array(tr_y, dtype=np.float64)

    # Simple Tier-0 base model G^(0): GC content only (linear regression on GC%)
    gc = np.array([(s.count("G") + s.count("C")) / 80.0 for s in tr_s], dtype=np.float64)
    coef = np.polyfit(gc, y_tr, 1)
    y_gc = coef[0] * gc + coef[1]

    # Candidate bank: 2,080 canonical 6-mers
    bmap = np.full(128, -1, dtype=np.int8)
    for ch, i in zip("ACGT", range(4)):
        bmap[ord(ch)] = i
    id_of, names = {}, []
    cmap = np.zeros(4096, dtype=np.int32)
    for x in range(4096):
        s = "".join("ACGT"[(x >> (2 * (5 - j))) & 3] for j in range(6))
        r = s.translate(RC_TRANS)[::-1]
        c = s if s <= r else r
        if c not in id_of:
            id_of[c] = len(names); names.append(c)
        cmap[x] = id_of[c]
    Phi = np.zeros((len(tr_s), len(names)), dtype=np.float32)
    for i, s in enumerate(tr_s):
        a = bmap[np.frombuffer(s.encode("ascii"), dtype=np.uint8)].astype(np.int32)
        codes = (a[:-5] << 10) | (a[1:-4] << 8) | (a[2:-3] << 6) | (a[3:-2] << 4) | (a[4:-1] << 2) | a[5:]
        np.add.at(Phi[i], cmap[codes], 1.0)
    Phi = np.sqrt(Phi).astype(np.float64)

    bridge = FeatureKeeperProposerBridge(task="regression", n_null=39, alpha=0.05)
    real_out = bridge.screen_candidates(y_tr, y_gc, Phi, feature_names=names, round_idx=1, top_k=8, seed=42)
    rng = np.random.default_rng(77)
    null_out = bridge.screen_candidates(rng.permutation(y_tr), np.full_like(y_tr, y_tr.mean()), Phi, feature_names=names, round_idx=1, top_k=8, seed=42)

    res = dict(
        n_train=len(tr_s),
        gc_base_r2=round(float(1.0 - np.mean((y_tr - y_gc) ** 2) / np.var(y_tr)), 4),
        real_top_cmi_bits=real_out["top_cmi_bits"],
        real_floor_bits=real_out["floor_bits"],
        real_accepted_motifs=real_out["accepted_names"],
        null_stopped=null_out["stopped"],
        null_accepted_count=len(null_out["accepted_ids"]),
    )
    print(f"  [Yeast Tier-0 GC R2={res['gc_base_r2']:.4f}] Real topCMI={res['real_top_cmi_bits']:.1f}b vs FK floor={res['real_floor_bits']:.1f}b -> accepted={res['real_accepted_motifs']}")
    print(f"  [Permuted-Label Null] stopped={res['null_stopped']} (accepted={res['null_accepted_count']}, must be True / 0!)")
    return res


def main():
    t0 = time.time()
    summary = {
        "case1_epistasis": run_case1_epistasis(),
        "case2_real_dna_genomes": run_case2_real_dna_genomes(),
        "case3_real_mozart_quartets": run_case3_real_mozart(),
        "case4_supervised_yeast_bridge": run_case4_supervised_bridge_yeast(),
        "runtime_sec": round(time.time() - t0, 1),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved all 4 Feature-Keeper cases to {OUT_PATH} in {summary['runtime_sec']}s")


if __name__ == "__main__":
    main()
