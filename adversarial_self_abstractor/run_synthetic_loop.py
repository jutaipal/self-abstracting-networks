"""Track 1: Synthetic Ground-Truth Closed-Loop Adversarial Self-Abstractor & Active Design.

Ground truth combines BOTH sequence distribution P(X) and quantitative expression P(Y | X):
  - 5 core motifs + 1 HIDDEN motif (omitted from the initial v0 biophysical model!):
      * A_anchor + B_dimer: sharp cooperative dimer at d=4, orientation +- (synergistic +1.8 expr)
      * A_anchor + C_weak: strong-anchor + weak-partner dimer at d=2, ++ (synergistic +1.2 expr)
      * TATA_tss: sharp TSS-anchored motif at TSS - 30 (+ strand; active ONLY near TSS!)
      * D_softaff: soft/saturated affinity motif (beta=0.55)
      * E_adm: adjacent-dinucleotide coupled motif (CG/TA exclusively at step 2->3)
      * H_hidden: hidden activator motif (omitted from v0 -> must be self-extracted from E2E feed!)
  - Strict train / val / test splits (zero leakage).
  - Trains BOTH black-box models on train split:
      * G_E2E (causal dilated DNA LM) -> generates the E2E feed to the adversarial constructor!
      * f_BB1 (DilatedSequenceNet) + f_BB2 (MultiScaleExpressionNet) -> 2-BB expression predictors.
  - Runs the autonomous Adversarial Self-Abstractor loop starting from an impoverished v0
    biophysical model, evaluating locked held-out test metrics at EVERY iteration:
      * 5-way critic AUROCs (Real vs keep_features, keep_features vs G_bio, Real vs G_bio,
        Real vs G_E2E ceiling, and G_E2E feed vs G_bio)
      * Sequence-to-expression test Pearson r, R^2, RMSE, and 1-bp VEP Pearson r
  - Finally runs a simulated Active Experimental Design cycle on an undersampled initial
    dataset (N=500 + 400 designed probes vs N=500 + 400 random sequences) proving sample
    efficiency gain for BOTH f_bio and f_BB1!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

_MOTIFSCAN_ROOT = Path("/home/agy/.gemini/antigravity-cli/scratch/motifscan")
if _MOTIFSCAN_ROOT.is_dir() and str(_MOTIFSCAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_MOTIFSCAN_ROOT))
_SAN_ROOT = Path(__file__).resolve().parent.parent
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))

import tss_motif as tm
from adversarial_self_abstractor.genint_syntax_ext import _prepare_motif, _score_windows_1seq, _sigmoid

from adversarial_self_abstractor.constructor import (
    advise_optimal_experiments,
    audit_generative_gaps,
    diagnose_and_upgrade_step,
)
from adversarial_self_abstractor.models_biophys import BiophysicalModel
from adversarial_self_abstractor.models_e2e import (
    DilatedSequenceNet,
    MultiScaleExpressionNet,
    pearson_r,
    predict_expression,
    train_e2e_generator,
    train_expression_model,
)


def _pwm(cons, strength=0.95):
    bases = "ACGT"
    m = np.full((4, len(cons)), (1.0 - strength) / 3.0)
    for j, ch in enumerate(cons):
        m[bases.index(ch), j] = strength
    return m


def _sample_pwm(rng, mat, beta=1.0):
    p = np.power(np.maximum(mat, 1e-6), beta)
    p /= p.sum(axis=0, keepdims=True)
    return (p.cumsum(axis=0) > rng.random(mat.shape[1])[None, :]).argmax(axis=0).astype(np.uint8)


def _rc(a):
    return (3 - a[::-1]).astype(np.uint8)


def _decode(arrs):
    lut = np.frombuffer(b"ACGT", np.uint8)
    return [lut[a].tobytes().decode("ascii") for a in arrs]


class SyntheticOracle:
    """Known biophysical ground-truth generator + exact sequence-to-expression oracle."""

    def __init__(self, L=100, tss=70.0):
        self.L = L
        self.tss = float(tss)
        mA = _pwm("GATAAGAT", 0.95)
        mB = _pwm("CAGCTGTC", 0.95)
        mC = _pwm("GGAAGTCC", 0.95)
        mTATA = _pwm("TATAAAAG", 0.94)
        mD = _pwm("TGACTCAG", 0.95)
        mH = _pwm("CACGTGAC", 0.95)  # HIDDEN motif omitted from initial biophysical v0!

        # ADM motif E with strong step 2->3 coupling (CG or TA)
        monoE = _pwm("ACGATGCG", 0.92)
        monoE[:, 2] = [0.04, 0.46, 0.04, 0.46]
        monoE[:, 3] = [0.46, 0.04, 0.46, 0.04]
        transE = np.zeros((16, 7), dtype=float)
        for j in range(7):
            for a in range(4):
                for b in range(4):
                    transE[a * 4 + b, j] = monoE[b, j + 1]
        transE[1 * 4 + 2, 2] = 0.94; transE[1 * 4 + 0, 2] = 0.02; transE[1 * 4 + 1, 2] = 0.02; transE[1 * 4 + 3, 2] = 0.02
        transE[3 * 4 + 0, 2] = 0.94; transE[3 * 4 + 2, 2] = 0.02; transE[3 * 4 + 1, 2] = 0.02; transE[3 * 4 + 3, 2] = 0.02

        self.all_motifs = [
            {"name": "A_anchor", "counts": mA, "struct3d": {"pfm_position": 4.0, "phi_deg": 40.0, "r_A": 15.0, "z_A": 0.0, "rg_A": 11.5}},
            {"name": "B_dimer", "counts": mB, "struct3d": {"pfm_position": 4.0, "phi_deg": 195.0, "r_A": 15.0, "z_A": 0.0, "rg_A": 11.5}},
            {"name": "C_weak", "counts": mC},
            {"name": "TATA_tss", "counts": mTATA},
            {"name": "D_softaff", "counts": mD},
            {"name": "E_adm", "adm": {"mono": monoE, "trans": transE}, "counts": monoE},
            {"name": "H_hidden", "counts": mH},
        ]
        self.monoE = monoE
        base = np.full(4, 0.25)
        tr = np.full((4, 4), 0.25)
        self.prepared = [_prepare_motif(m, i, base, tr) for i, m in enumerate(self.all_motifs)]
        # Exact thermodynamic thresholds (in nats) for oracle occupancy
        self.mu = np.array([-6.2, -6.2, -5.0, -6.0, -5.2, -6.5, -6.2], dtype=float)
        self.beta = np.array([1.2, 1.2, 1.1, 1.2, 0.9, 1.2, 1.2], dtype=float)

    def sample_sequences(self, n, seed=0):
        rng = np.random.default_rng(seed)
        mA, mB, mC = self.all_motifs[0]["counts"], self.all_motifs[1]["counts"], self.all_motifs[2]["counts"]
        mTATA, mD, mH = self.all_motifs[3]["counts"], self.all_motifs[4]["counts"], self.all_motifs[6]["counts"]
        seqs = []
        for _ in range(n):
            s = rng.integers(0, 4, size=self.L, dtype=np.uint8)
            taken = np.zeros(self.L, dtype=bool)

            def _place(st, arr):
                if st < 0 or st + len(arr) > self.L or taken[st : st + len(arr)].any():
                    return False
                s[st : st + len(arr)] = arr
                taken[st : st + len(arr)] = True
                return True

            # 1) TSS-anchored TATA at TSS - 30 (+ strand)
            if rng.random() < 0.42:
                pos_t = int(self.tss) - 30 + int(rng.choice([-1, 0, 0, 0, 0, 1]))
                _place(pos_t, _sample_pwm(rng, mTATA, beta=1.0))

            # 2) Sharp dimer A + B (d=4, +-) or strong-anchor + weak-partner A + C (d=2, ++)
            u = rng.random()
            if u < 0.34:
                st1 = int(rng.integers(4, 24))
                if _place(st1, _sample_pwm(rng, mA, beta=1.0)):
                    _place(st1 + 8 + 4, _rc(_sample_pwm(rng, mB, beta=1.0)))
            elif u < 0.56:
                st1 = int(rng.integers(4, 24))
                if _place(st1, _sample_pwm(rng, mA, beta=1.0)):
                    beta_c = 1.0 if rng.random() < 0.15 else 0.48
                    _place(st1 + 8 + 2, _sample_pwm(rng, mC, beta=beta_c))

            # 3) Soft-affinity motif D (beta=0.55)
            if rng.random() < 0.38:
                for _t in range(8):
                    st = int(rng.integers(4, self.L - 12))
                    if not taken[st : st + 8].any():
                        inst = _sample_pwm(rng, mD, beta=0.55)
                        if rng.random() < 0.5:
                            inst = _rc(inst)
                        _place(st, inst)
                        break

            # 4) ADM-coupled motif E (CG / TA exclusively at step 2->3)
            if rng.random() < 0.32:
                for _t in range(8):
                    st = int(rng.integers(4, self.L - 12))
                    if not taken[st : st + 8].any():
                        inst = _sample_pwm(rng, self.monoE, beta=0.95)
                        if rng.random() < 0.5:
                            inst[2], inst[3] = 1, 2
                        else:
                            inst[2], inst[3] = 3, 0
                        _place(st, inst)
                        break

            # 5) HIDDEN motif H (high activity, omitted from v0 biophysical model!)
            if rng.random() < 0.36:
                for _t in range(8):
                    st = int(rng.integers(4, self.L - 12))
                    if not taken[st : st + 8].any():
                        inst = _sample_pwm(rng, mH, beta=0.98)
                        if rng.random() < 0.5:
                            inst = _rc(inst)
                        _place(st, inst)
                        break

            seqs.append(s)
        return _decode(seqs)

    def evaluate_expression(self, seqs, noise_sd=0.05, seed=0):
        """Exact ground-truth biophysical sequence-to-expression oracle Y(X)."""
        rng = np.random.default_rng(seed)
        codes = tm.generate._as_codes(seqs)
        N = len(codes)
        y = np.zeros(N, dtype=np.float64)
        # Main activities: A, B, C, TATA(at TSS only!), D, E(ADM!), H(hidden!)
        w_main = np.array([0.8, 0.7, 0.5, 0.15, 0.9, 1.1, 1.5], dtype=float)
        for r, c in enumerate(codes):
            occ_sites = []  # (st, m, sd, occ)
            val = 0.0
            for m, mot in enumerate(self.prepared):
                fwd, rev = _score_windows_1seq(c, mot)
                best = np.maximum(fwd, rev)
                sd = (rev > fwd).astype(np.int8)
                occ = _sigmoid(self.beta[m] * best + self.mu[m])
                idx = np.flatnonzero(occ > 0.05)
                if len(idx) == 0:
                    continue
                order = idx[np.argsort(-occ[idx])]
                taken = np.zeros(len(c), dtype=bool)
                W = mot["width"]
                for i in order:
                    if not taken[i : i + W].any():
                        taken[i : i + W] = True
                        o_i = float(occ[i])
                        val += w_main[m] * o_i
                        # TSS-position-specific TATA boost (active ONLY near TSS - 30 on + strand!)
                        if m == 3 and sd[i] == 0:
                            dist_tss = abs((i - self.tss) - (-30.0))
                            if dist_tss <= 2.0:
                                val += 1.6 * o_i * np.exp(-0.5 * (dist_tss / 1.0) ** 2)
                        occ_sites.append((int(i), m, int(sd[i]), o_i))
            # Pairwise spacing & orientation cooperativity (A-B at d=4 +-, A-C at d=2 ++)
            occ_sites.sort(key=lambda x: x[0])
            for i in range(len(occ_sites)):
                st1, m1, sd1, o1 = occ_sites[i]
                for j in range(i + 1, len(occ_sites)):
                    st2, m2, sd2, o2 = occ_sites[j]
                    d = st2 - (st1 + 8)
                    if m1 == 0 and m2 == 1 and d == 4 and sd1 == 0 and sd2 == 1:
                        val += 1.8 * o1 * o2
                    elif m1 == 0 and m2 == 2 and d == 2 and sd1 == 0 and sd2 == 0:
                        val += 1.2 * o1 * o2
            y[r] = val
        if noise_sd > 0:
            y += rng.normal(0.0, noise_sd, size=N)
        return y


def compute_1bp_vep(oracle, predict_fn, base_seqs, n_muts_per_seq=12, seed=77):
    """Evaluate 1-bp variant effect prediction (VEP) Pearson r and neutral-flank FP MAE."""
    rng = np.random.default_rng(seed)
    bases = "ACGT"
    wt_list, mut_list = [], []
    for s in base_seqs:
        L = len(s)
        pos_list = rng.choice(L, size=min(n_muts_per_seq, L), replace=False)
        for p in pos_list:
            alts = [b for b in bases if b != s[p]]
            alt = alts[int(rng.integers(0, 3))]
            wt_list.append(s)
            mut_list.append(s[:p] + alt + s[p + 1 :])
    # Unique WT evaluation
    y_true_wt = oracle.evaluate_expression(base_seqs, noise_sd=0.0)
    wt_map_true = dict(zip(base_seqs, y_true_wt))
    y_true_mut = oracle.evaluate_expression(mut_list, noise_sd=0.0)
    delta_true = np.array([y_true_mut[i] - wt_map_true[wt_list[i]] for i in range(len(mut_list))])

    y_pred_wt = predict_fn(base_seqs)
    wt_map_pred = dict(zip(base_seqs, y_pred_wt))
    y_pred_mut = predict_fn(mut_list)
    delta_pred = np.array([y_pred_mut[i] - wt_map_pred[wt_list[i]] for i in range(len(mut_list))])

    vep_r = pearson_r(delta_true, delta_pred)
    neutral = np.abs(delta_true) < 0.02
    flank_mae = float(np.mean(np.abs(delta_pred[neutral]))) if neutral.any() else float("nan")
    return {"vep_r": round(vep_r, 4), "neutral_flank_mae": round(flank_mae, 4), "n_variants": len(mut_list)}


def run_synthetic_campaign(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Track 1 Synthetic] Running on {dev}")

    oracle = SyntheticOracle(L=100, tss=70.0)
    tr_seqs = oracle.sample_sequences(4000, seed=1)
    va_seqs = oracle.sample_sequences(1000, seed=2)
    te_seqs = oracle.sample_sequences(1500, seed=3)
    tr_y = oracle.evaluate_expression(tr_seqs, noise_sd=0.05, seed=11)
    va_y = oracle.evaluate_expression(va_seqs, noise_sd=0.05, seed=12)
    te_y = oracle.evaluate_expression(te_seqs, noise_sd=0.05, seed=13)
    tr_tss = np.full(len(tr_seqs), oracle.tss)
    va_tss = np.full(len(va_seqs), oracle.tss)
    te_tss = np.full(len(te_seqs), oracle.tss)

    # 1. Train End-to-End Neural Side (G_E2E generator + 2 diverse black-box predictors f_BB1 & f_BB2)
    t0 = time.perf_counter()
    e2e_gen, e2e_gen_stats = train_e2e_generator(tr_seqs, va_seqs, hidden=64, epochs=16, seed=42, device=dev)
    print(f"G_E2E trained in {time.perf_counter() - t0:.1f}s | val_bits/bp={e2e_gen_stats['val_bits_per_bp']:.4f}")

    f_bb1, bb1_va = train_expression_model(
        DilatedSequenceNet(hidden=48, stranded=True), tr_seqs, tr_y, va_seqs, va_y, epochs=18, seed=42, device=dev
    )
    f_bb2, bb2_va = train_expression_model(
        MultiScaleExpressionNet(hidden=36, stranded=True), tr_seqs, tr_y, va_seqs, va_y, epochs=18, seed=43, device=dev
    )
    bb1_te_r = pearson_r(te_y, predict_expression(f_bb1, te_seqs, device=dev))
    bb2_te_r = pearson_r(te_y, predict_expression(f_bb2, te_seqs, device=dev))
    bb1_vep = compute_1bp_vep(oracle, lambda s: predict_expression(f_bb1, s, device=dev), te_seqs[:120])
    print(f"f_BB1 (DilatedCNN) test_r={bb1_te_r:.4f} VEP_r={bb1_vep['vep_r']:.4f} flank_MAE={bb1_vep['neutral_flank_mae']:.4f}")
    print(f"f_BB2 (MultiScale) test_r={bb2_te_r:.4f}")

    # 2. Initialize IMPOVERISHED v0 Biophysical Model:
    #    - Missing H_hidden!
    #    - E_adm given ONLY as mononucleotide PWM (dinucleotide coupling stripped!)
    #    - No syntax (independent placement), no TSS anchor, raw PFM affinity, no 3D prior!
    init_motifs = [
        {"name": m["name"], "counts": m["counts"]}
        for m in oracle.all_motifs[:6]  # omits index 6 (H_hidden) AND strips ADM from E_adm & struct3d!
    ]
    struct3d_catalog = {m["name"]: m["struct3d"] for m in oracle.all_motifs if "struct3d" in m}

    bio = BiophysicalModel(
        init_motifs,
        stranded=True,
        anchor=oracle.tss,
        markov_order=1,
        use_syntax=False,
        use_weak_smoothing=False,
        use_anchor=False,
        affinity_mode="pfm",
        cooccurrence="empirical",
        use_struct3d=False,
        strong_pvalue=3.5,
        weak_pvalue=1.8,
    )
    bio.fit_generative(tr_seqs, anchors=tr_tss)
    bio.fit_expression(tr_seqs, tr_y, anchors=tr_tss)

    # 3. Closed-Loop Adversarial Self-Abstraction (fed by G_E2E!)
    history = []
    for it in range(7):
        audit, feed_critic, feeds = audit_generative_gaps(
            tr_seqs[:2000], va_seqs[:800], te_seqs[:1200],
            bio, e2e_gen, stranded=True, seed=100 + it, critic_epochs=10, device=dev,
        )
        bio_te_pred = bio.predict_expression(te_seqs, anchors=te_tss)
        bio_te_r = pearson_r(te_y, bio_te_pred)
        bio_te_r2 = 1.0 - float(np.mean((te_y - bio_te_pred) ** 2) / np.var(te_y))
        bio_vep = compute_1bp_vep(
            oracle, lambda s: bio.predict_expression(s, anchors=np.full(len(s), oracle.tss)), te_seqs[:120]
        )

        rec = {
            "iteration": it,
            "n_motifs": len(bio.motifs),
            "config": {
                "use_syntax": bio.use_syntax,
                "use_anchor": bio.use_anchor,
                "affinity_mode": bio.affinity_mode,
                "n_adm": sum(1 for m in bio.motifs if "adm" in m),
                "use_struct3d": bio.use_struct3d,
            },
            "audit": audit,
            "expr_test_r": round(bio_te_r, 4),
            "expr_test_r2": round(bio_te_r2, 4),
            "vep": bio_vep,
        }
        print(
            f"\n[Iter {it}] Real_vs_Bio AUC={audit['total_real_vs_bio']['cnn_test_auroc']:.4f} "
            f"(Gap1={audit['gap1_real_vs_keepfeat']['cnn_test_auroc']:.4f}, "
            f"Gap2={audit['gap2_keepfeat_vs_bio']['cnn_test_auroc']:.4f}, "
            f"E2E_ceil={audit['ceiling_real_vs_e2e']['cnn_test_auroc']:.4f}, "
            f"E2E_vs_Bio={audit['feed_e2e_vs_bio']['cnn_test_auroc']:.4f}) | "
            f"Expr r={bio_te_r:.4f} VEP r={bio_vep['vep_r']:.4f} flank_MAE={bio_vep['neutral_flank_mae']:.4f}"
        )

        if it == 6:
            rec["upgrade"] = {"accepted": False, "action": "max_iterations"}
            history.append(rec)
            break

        # Autonomous E2E-fed diagnosis & reversible upgrade
        bio_next, step_info = diagnose_and_upgrade_step(
            bio,
            feeds["e2e_feed"],
            feeds["e2e_val"],
            feed_critic,
            tr_seqs,
            va_seqs,
            anchors_train=tr_tss,
            anchors_val=va_tss,
            train_y=tr_y,
            val_y=va_y,
            stranded=True,
            available_struct3d=struct3d_catalog,
            seed=200 + it,
            device=dev,
        )
        rec["upgrade"] = step_info
        history.append(rec)
        print(f"   -> Constructor: {step_info['action']} | accepted={step_info['accepted']} | {step_info['description']}")
        if not step_info["accepted"]:
            break
        bio = bio_next

    # 4. Optimal Experimental Design + Simulated Active Cycle on Undersampled Regime (N=500 -> +400)
    print("\n[Active Experiment Design Cycle] Undersampled N=500 + 400 Designed vs +400 Random...")
    u_tr = tr_seqs[:500]
    u_y = tr_y[:500]
    u_tss = np.full(len(u_tr), oracle.tss)

    u_e2e, _ = train_e2e_generator(u_tr, va_seqs[:400], hidden=48, epochs=12, seed=7, device=dev)
    u_bb1, _ = train_expression_model(DilatedSequenceNet(hidden=48, stranded=True), u_tr, u_y, va_seqs[:400], va_y[:400], epochs=16, seed=7, device=dev)
    u_bb2, _ = train_expression_model(MultiScaleExpressionNet(hidden=36, stranded=True), u_tr, u_y, va_seqs[:400], va_y[:400], epochs=16, seed=8, device=dev)
    u_bio = BiophysicalModel(
        oracle.all_motifs, stranded=True, anchor=oracle.tss, markov_order=1,
        use_syntax=True, use_weak_smoothing=True, use_anchor=True, affinity_mode="fermi_dirac",
        cooccurrence="parametric", use_struct3d=True,
    )
    u_bio.fit_generative(u_tr, anchors=u_tss)
    u_bio.fit_expression(u_tr, u_y, anchors=u_tss)

    base_bio_r = pearson_r(te_y, u_bio.predict_expression(te_seqs, anchors=te_tss))
    base_bb1_r = pearson_r(te_y, predict_expression(u_bb1, te_seqs, device=dev))

    advice = advise_optimal_experiments(
        u_bio, u_e2e, f_bb1=u_bb1, f_bb2=u_bb2, seq_length=oracle.L, anchor_val=oracle.tss, seed=9, device=dev
    )
    designed_400 = advice["designed_sequences"][:400]
    random_400 = oracle.sample_sequences(400, seed=555)

    # Query ground-truth oracle for both candidate batches
    y_des = oracle.evaluate_expression(designed_400, noise_sd=0.05, seed=556)
    y_rnd = oracle.evaluate_expression(random_400, noise_sd=0.05, seed=557)

    active_results = {"base_N500": {"bio_test_r": round(base_bio_r, 4), "bb1_test_r": round(base_bb1_r, 4)}}
    for tag, add_s, add_y in (("plus400_random", random_400, y_rnd), ("plus400_designed", designed_400, y_des)):
        comb_s = u_tr + add_s
        comb_y = np.concatenate([u_y, add_y])
        comb_tss = np.full(len(comb_s), oracle.tss)
        b_m = BiophysicalModel(
            oracle.all_motifs, stranded=True, anchor=oracle.tss, markov_order=1,
            use_syntax=True, use_weak_smoothing=True, use_anchor=True, affinity_mode="fermi_dirac",
            cooccurrence="parametric", use_struct3d=True,
        )
        # Decoupled active learning: fit G_bio sequence distribution on NATURAL sequences (u_tr)
        # so designed probe libraries do not cause covariate shift in G_bio, while fitting f_bio
        # expression weights on natural + designed probes!
        b_m.fit_generative(u_tr, anchors=u_tss)
        b_m.fit_expression(comb_s, comb_y, anchors=comb_tss)
        c_m, _ = train_expression_model(DilatedSequenceNet(hidden=48, stranded=True), comb_s, comb_y, va_seqs[:400], va_y[:400], epochs=16, seed=7, device=dev)
        br = pearson_r(te_y, b_m.predict_expression(te_seqs, anchors=te_tss))
        cr = pearson_r(te_y, predict_expression(c_m, te_seqs, device=dev))
        active_results[tag] = {"bio_test_r": round(br, 4), "bb1_test_r": round(cr, 4)}
        print(f"  {tag:<18}: bio_test_r={br:.4f} (d={br-base_bio_r:+.4f}), bb1_test_r={cr:.4f} (d={cr-base_bb1_r:+.4f})")

    summary = {
        "e2e_baselines": {
            "e2e_gen_stats": e2e_gen_stats,
            "f_bb1_test_r": round(bb1_te_r, 4),
            "f_bb1_vep": bb1_vep,
            "f_bb2_test_r": round(bb2_te_r, 4),
        },
        "self_abstraction_history": history,
        "final_top_expression_weights": bio.top_expression_weights(12),
        "experiment_recommendations": advice["recommendations"][:10],
        "active_design_cycle": active_results,
    }
    (out_dir / "synthetic_loop_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {out_dir / 'synthetic_loop_summary.json'}")
    return summary


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("adversarial_self_abstractor/runs/synthetic_track1")
    run_synthetic_campaign(out)
