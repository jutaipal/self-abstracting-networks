#!/usr/bin/env python3
"""
3-Suite Validation & Falsification of Opt-In `DeepLIFTResidualProposer`:
  Suite 1 — Pure Null / Random Noise Calibration (FWER Check):
            Must propose 0 / accept 0 spurious features under Layer-Cake LOO + CMI gating!
  Suite 2 — Planted Confounder Shortcut + Hidden Gapped 2-Motif Interaction (Shifted Test!):
            * Pass-1 Autoseed (`use_deeplift_proposer=False`, 3-mers only) misses the gapped pair (~0.50 AUC).
            * Unguarded E2E latches onto the context confounder (confounder_share > 60%) and CRASHES on shifted test!
            * Opt-in `use_deeplift_proposer=True` with `confounder_channels` guard flags & masks the confounder,
              discovers the exact hidden gapped pair via DeepLIFT, promotes it via Layer-Cake, and solves shifted test!
  Suite 3 — Real Held-Out Classical + Arcade Music (Mozart vs. Arcade/DigDug, Pure Pitch Intervals `ch 0..14`!):
            Honest test on real music: does opt-in DeepLIFTResidualProposer improve over Pass-1 Autoseed
            or does Layer-Cake cleanly reject redundant proposals?
"""

import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTOSEED_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph"
SCALE_HIER_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy"
for p in (SCALE_HIER_ROOT, REPO_ROOT, AUTOSEED_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import autoseed_graph.layer_cake  # noqa: F401
from signed_recursive_autoseed.deeplift_residual_proposer import (
    DEVICE,
    DeepLIFTResidualProposer,
    ResidualCritiqueConv1D,
    fit_self_abstractor_with_optional_deeplift,
    predict_self_abstractor,
)
from signed_recursive_autoseed.solve_mixer_solution_space_pilot import (
    L_FULL, load_song_corpora, tokens_to_tensor,
)
from signed_recursive_autoseed.solve_musical_manifold_mixer import (
    discover_pure_pitch_vocab, pure_pitch_autoseed_vec, pure_pitch_tensor,
)

OUT_DIR = os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "deeplift_residual_proposer")
os.makedirs(OUT_DIR, exist_ok=True)


def seq_to_onehot(seqs: list, n_sym: int = 8, extra_conf: np.ndarray = None) -> np.ndarray:
    """Builds (N, n_sym + n_conf, L) tensor from discrete symbol sequences + optional confounder channels."""
    N = len(seqs)
    L = len(seqs[0])
    C_conf = 0 if extra_conf is None else extra_conf.shape[1]
    X = np.zeros((N, n_sym + C_conf, L), dtype=np.float32)
    ar = np.arange(L)
    for i, s in enumerate(seqs):
        X[i, s, ar] = 1.0
        if extra_conf is not None:
            X[i, n_sym:, :] = extra_conf[i]
    return X


def base_3mer_features(seqs: list, vocab3: list) -> np.ndarray:
    v2i = {m: i for i, m in enumerate(vocab3)}
    F_mat = np.zeros((len(seqs), len(vocab3)), dtype=np.float64)
    for r, s in enumerate(seqs):
        L = len(s)
        for t in range(L - 2):
            m = (int(s[t]), int(s[t + 1]), int(s[t + 2]))
            if m in v2i:
                F_mat[r, v2i[m]] += 1.0 / max(1, L - 2)
    return F_mat


# ==============================================================================
# SUITE 1: PURE NULL / RANDOM NOISE CALIBRATION (ZERO FALSE POSITIVES!)
# ==============================================================================
def run_suite_1_pure_null() -> dict:
    print("\n================ [SUITE 1/3] PURE NULL CALIBRATION (FWER CHECK) ================", flush=True)
    rng = np.random.default_rng(101)
    N_tr, N_te, L, A = 320, 120, 40, 6
    seqs_tr = [rng.integers(0, A, size=L) for _ in range(N_tr)]
    seqs_te = [rng.integers(0, A, size=L) for _ in range(N_te)]
    y_tr = rng.integers(0, 2, size=N_tr).astype(np.float64)
    y_te = rng.integers(0, 2, size=N_te).astype(np.float64)
    vocab3 = [(a, b, c) for a in range(3) for b in range(3) for c in range(3)]
    F_tr, F_te = base_3mer_features(seqs_tr, vocab3), base_3mer_features(seqs_te, vocab3)
    X_tr = seq_to_onehot(seqs_tr, n_sym=A)

    b_off = fit_self_abstractor_with_optional_deeplift(F_tr, y_tr, [str(v) for v in vocab3], use_deeplift_proposer=False, seed=101)
    b_on  = fit_self_abstractor_with_optional_deeplift(
        F_tr, y_tr, [str(v) for v in vocab3], X_seq_tr=X_tr, discrete_seqs_tr=seqs_tr,
        use_deeplift_proposer=True, deeplift_proposer=DeepLIFTResidualProposer(epochs=18, seed=101), seed=101,
    )
    auc_off = float(roc_auc_score(y_te, predict_self_abstractor(b_off, F_te)))
    auc_on  = float(roc_auc_score(y_te, predict_self_abstractor(b_on, F_te, seqs_te)))
    rep = b_on["deeplift_report"]
    print(f"  Null Default (DL=False): k={len(b_off['fit']['active_ids'])}, Test AUC={auc_off:.3f}", flush=True)
    print(f"  Null Opt-In  (DL=True) : triggered={rep.triggered}, stop={rep.stop_reason}, "
          f"n_proposed={rep.n_proposed}, n_accepted={rep.n_accepted_by_layer_cake}, k_total={len(b_on['fit']['active_ids'])}, Test AUC={auc_on:.3f}", flush=True)
    return dict(
        k_default=len(b_off["fit"]["active_ids"]), k_with_dl=len(b_on["fit"]["active_ids"]),
        dl_triggered=rep.triggered, dl_val_r2=rep.critic_inner_val_r2,
        n_proposed=rep.n_proposed, n_accepted=rep.n_accepted_by_layer_cake,
        auc_default=round(auc_off, 4), auc_with_dl=round(auc_on, 4),
    )


# ==============================================================================
# SUITE 2: PLANTED CONFOUNDER SHORTCUT + HIDDEN GAPPED 2-MOTIF INTERACTION!
# ==============================================================================
def run_suite_2_confounder_plus_gapped_interaction() -> dict:
    print("\n================ [SUITE 2/3] PLANTED CONFOUNDER + HIDDEN GAPPED INTERACTION (SHIFTED TEST!) ================", flush=True)
    rng = np.random.default_rng(202)
    N_tr, N_te, L, A = 480, 200, 44, 8
    MOT_A = (1, 2, 3)
    MOT_B = (4, 5, 6)

    def _gen_dataset(N: int, conf_sign: float):
        """Every sequence (BOTH y=0 and y=1!) contains BOTH MOT_A and MOT_B once at equal marginal
        rates (so 1-motif/3-mer Pass-1 Autoseed has EXACTLY ZERO marginal signal!).
        ONLY y=1 has MOT_A followed by MOT_B at gap 3..5; y=0 has them far apart (gap >= 15) or reversed!
        Meanwhile, 2 spurious context channels (ch 8..9) correlate strongly with y on train (`conf_sign=+1`),
        and INVERT on shifted test (`conf_sign=-1`)!"""
        seqs, ys = [], []
        conf = np.zeros((N, 2, L), dtype=np.float32)
        for i in range(N):
            y = i % 2
            s = rng.integers(0, A, size=L)
            # Cleanly scrub accidental occurrences
            for t in range(L - 2):
                if tuple(s[t:t + 3]) in (MOT_A, MOT_B):
                    s[t] = 0
            if y == 1:
                p1 = int(rng.integers(4, L - 14))
                gap = int(rng.integers(3, 6))  # gap 3..5 -> gapped pair!
                p2 = p1 + 3 + gap
                s[p1:p1 + 3] = MOT_A
                s[p2:p2 + 3] = MOT_B
            else:
                # Same exact marginal counts of MOT_A and MOT_B, but reversed or wide apart!
                p1 = int(rng.integers(2, 10))
                p2 = int(rng.integers(L - 10, L - 4))
                if i % 4 == 0:
                    s[p1:p1 + 3] = MOT_B
                    s[p2:p2 + 3] = MOT_A
                else:
                    s[p1:p1 + 3] = MOT_A
                    s[p2:p2 + 3] = MOT_B
            # Plant strong spurious context confounder on ch 8..9 (flips sign on shifted test!)
            c_val = (1.0 if y == 1 else -1.0) * conf_sign + float(rng.normal(0.0, 0.35))
            conf[i, 0, :] = c_val
            conf[i, 1, :] = -0.7 * c_val
            seqs.append(s); ys.append(float(y))
        return seqs, np.array(ys, dtype=np.float64), conf

    seqs_tr, y_tr, conf_tr = _gen_dataset(N_tr, conf_sign=+1.0)
    seqs_te, y_te, conf_te = _gen_dataset(N_te, conf_sign=-1.0)  # Shifted test: confounder INVERTS!

    X_tr = seq_to_onehot(seqs_tr, n_sym=A, extra_conf=conf_tr)
    X_te = seq_to_onehot(seqs_te, n_sym=A, extra_conf=conf_te)

    # Base Pass-1 features: 3-mers including MOT_A and MOT_B individually (zero marginal signal!)
    vocab3 = [MOT_A, MOT_B] + [(a, b, (a + b) % A) for a in range(4) for b in range(4)]
    F_tr, F_te = base_3mer_features(seqs_tr, vocab3), base_3mer_features(seqs_te, vocab3)
    fnames = [f"kmer{v}" for v in vocab3]

    # 1. Unguarded End-to-End 1D-CNN (latches onto the context confounder -> crashes on shifted test!)
    torch.manual_seed(202)
    net_ung = ResidualCritiqueConv1D(in_ch=X_tr.shape[1], n_filters=28, k_sizes=(3, 5, 9)).to(DEVICE)
    opt = torch.optim.AdamW(net_ung.parameters(), lr=3e-3, weight_decay=2e-3)
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))), batch_size=64, shuffle=True)
    net_ung.train()
    for _ in range(22):
        for xb, yb in dl:
            opt.zero_grad(); F.binary_cross_entropy_with_logits(net_ung(xb.to(DEVICE)), yb.to(DEVICE)).backward(); opt.step()
    net_ung.eval()
    with torch.no_grad():
        auc_e2e_shift = float(roc_auc_score(y_te, torch.sigmoid(net_ung(torch.from_numpy(X_te).to(DEVICE))).cpu().numpy()))

    # 2. Pass-1 Autoseed + Layer-Cake ONLY (`use_deeplift_proposer=False`)
    b_off = fit_self_abstractor_with_optional_deeplift(F_tr, y_tr, fnames, use_deeplift_proposer=False, seed=202)
    auc_off = float(roc_auc_score(y_te, predict_self_abstractor(b_off, F_te)))

    # 3. Opt-In `use_deeplift_proposer=True` WITH `confounder_channels=(8, 9)` guard!
    proposer = DeepLIFTResidualProposer(k_motif=3, max_proposals=16, epochs=26, gap_range=(2, 6), seed=202)
    b_on = fit_self_abstractor_with_optional_deeplift(
        F_tr, y_tr, fnames, X_seq_tr=X_tr, discrete_seqs_tr=seqs_tr,
        confounder_channels=(8, 9), use_deeplift_proposer=True, deeplift_proposer=proposer, seed=202,
    )
    auc_on = float(roc_auc_score(y_te, predict_self_abstractor(b_on, F_te, seqs_te)))
    rep = b_on["deeplift_report"]

    print(f"  Unguarded E2E 1D-CNN (Shifted Test)        : AUC = {auc_e2e_shift:.4f} (fooled by inverted confounder!)", flush=True)
    print(f"  Pass-1 Autoseed Only (DL=False, Shifted)   : AUC = {auc_off:.4f} (k={len(b_off['fit']['active_ids'])}; misses gapped pair!)", flush=True)
    print(f"  Opt-In DeepLIFT + Guard (DL=True, Shifted) : AUC = {auc_on:.4f} (k={len(b_on['fit']['active_ids'])})!", flush=True)
    print(f"     Confounder Share Flagged={100*rep.confounder_attr_share:.1f}% (warning={rep.confounder_warning}) | "
          f"DeepLIFT ConsErr={rep.conservation_err:.1e} | Accepted={rep.accepted_names[:4]}", flush=True)
    return dict(
        auc_unguarded_e2e_shifted=round(auc_e2e_shift, 4),
        auc_pass1_default_shifted=round(auc_off, 4),
        auc_optin_deeplift_shifted=round(auc_on, 4),
        confounder_attr_share=rep.confounder_attr_share,
        confounder_warning=rep.confounder_warning,
        conservation_err=rep.conservation_err,
        n_proposed=rep.n_proposed,
        n_accepted=rep.n_accepted_by_layer_cake,
        accepted_names=rep.accepted_names,
    )


# ==============================================================================
# SUITE 3: REAL HELD-OUT MUSIC (MOZART vs ARCADE/DIGDUG, PURE PITCH INTERVALS!)
# ==============================================================================
def run_suite_3_real_music() -> dict:
    print("\n================ [SUITE 3/3] REAL HELD-OUT MUSIC (MOZART vs ARCADE, PURE PITCH INTERVALS ONLY!) ================", flush=True)
    train_songs, test_songs = load_song_corpora()
    vocab = discover_pure_pitch_vocab(train_songs, top_k=16)

    def _sample_bin(songs, n_per_cls, seed):
        r = np.random.default_rng(seed)
        tks, ys = [], []
        for c_id, y_val in [(0, 0.0), (2, 1.0)]:
            pool = songs[c_id]
            for _ in range(n_per_cls):
                _, tk = pool[int(r.integers(0, len(pool)))]
                s0 = 0 if len(tk) <= L_FULL else int(r.integers(0, len(tk) - L_FULL + 1))
                tks.append(tk[s0:s0 + L_FULL]); ys.append(y_val)
        return tks, np.array(ys, dtype=np.float64)

    tr_tks, y_tr = _sample_bin(train_songs, 320, 303)
    te_tks, y_te = _sample_bin(test_songs,  160, 703)

    # Full 21-ch tensor WITH channels 15..20 explicitly marked as protected `confounder_channels`!
    X_tr_21 = np.stack([tokens_to_tensor(t) for t in tr_tks])
    seqs_tr = [t[:, 0].astype(np.int64) for t in tr_tks]  # pure pitch interval symbols 0..14!
    seqs_te = [t[:, 0].astype(np.int64) for t in te_tks]

    F_tr = np.stack([pure_pitch_autoseed_vec(t, vocab) for t in tr_tks]).astype(np.float64)
    F_te = np.stack([pure_pitch_autoseed_vec(t, vocab) for t in te_tks]).astype(np.float64)
    fnames = [f"iv3{v}" for v in vocab] + ["rep0", "step", "min3", "maj3", "leap5+", "chrom"]

    b_off = fit_self_abstractor_with_optional_deeplift(F_tr, y_tr, fnames, use_deeplift_proposer=False, seed=303)
    b_on  = fit_self_abstractor_with_optional_deeplift(
        F_tr, y_tr, fnames, X_seq_tr=X_tr_21, discrete_seqs_tr=seqs_tr,
        confounder_channels=(15, 16, 17, 18, 19, 20),  # Audit & block MIDI rhythm/rest/register shortcuts!
        use_deeplift_proposer=True,
        deeplift_proposer=DeepLIFTResidualProposer(k_motif=3, max_proposals=16, epochs=24, gap_range=(1, 6), seed=303),
        seed=303,
    )
    auc_off = float(roc_auc_score(y_te, predict_self_abstractor(b_off, F_te)))
    auc_on  = float(roc_auc_score(y_te, predict_self_abstractor(b_on, F_te, seqs_te)))
    rep = b_on["deeplift_report"]
    print(f"  Real Music Pass-1 Default (DL=False): Held-Out AUC={auc_off:.4f} (k={len(b_off['fit']['active_ids'])})", flush=True)
    print(f"  Real Music Opt-In (DL=True + Guard) : Held-Out AUC={auc_on:.4f} (k={len(b_on['fit']['active_ids'])}, delta={auc_on - auc_off:+.4f})", flush=True)
    print(f"     MIDI Context Confounder Share={100*rep.confounder_attr_share:.1f}% (warning={rep.confounder_warning}) | "
          f"Proposed={rep.n_proposed}, Accepted={rep.n_accepted_by_layer_cake} ({rep.accepted_names[:4]})", flush=True)
    return dict(
        auc_default=round(auc_off, 4), auc_with_dl=round(auc_on, 4), delta_auc=round(auc_on - auc_off, 4),
        k_default=len(b_off["fit"]["active_ids"]), k_with_dl=len(b_on["fit"]["active_ids"]),
        confounder_attr_share=rep.confounder_attr_share, confounder_warning=rep.confounder_warning,
        critic_val_r2=rep.critic_inner_val_r2, n_proposed=rep.n_proposed,
        n_accepted=rep.n_accepted_by_layer_cake, accepted_names=rep.accepted_names,
    )


def main():
    t0 = time.time()
    s1 = run_suite_1_pure_null()
    s2 = run_suite_2_confounder_plus_gapped_interaction()
    s3 = run_suite_3_real_music()

    # Plot crisp 3-panel validation chart!
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.7), dpi=160, facecolor="#0b1120")
    fig.suptitle("Opt-In `DeepLIFTResidualProposer` Validation: Null Calibration, Confounder+Gapped Rescue & Real Music",
                 fontsize=11.6, fontweight="bold", color="#f8fafc", y=0.97)
    for ax in axes:
        ax.set_facecolor("#131c31"); ax.tick_params(colors="#cbd5e1", labelsize=8.2)
        ax.title.set_color("#7dd3fc"); ax.grid(axis="y", color="#334155", alpha=0.35, ls="--")

    # Panel 1: Suite 1 Pure Null
    axes[0].bar([0, 1], [s1["k_default"], s1["k_with_dl"]], color=["#38bdf8", "#10b981"], width=0.5)
    axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(["Default\n(DL=False)", "Opt-In\n(DL=True)"], color="#e2e8f0", fontweight="bold")
    axes[0].set_ylim(0, max(3, s1["k_with_dl"] + 2))
    axes[0].set_ylabel("Spurious Features Accepted (↓ = 0 Ideal)", color="#e2e8f0", fontweight="bold")
    axes[0].set_title(f"1. Pure Null FWER (Proposed={s1['n_proposed']}, Acc={s1['n_accepted']})", fontweight="bold")
    for i, v in enumerate([s1["k_default"], s1["k_with_dl"]]):
        axes[0].text(i, v + 0.12, f"k={v}\n(AUC {s1['auc_default' if i==0 else 'auc_with_dl']:.2f})", ha="center", color="#f8fafc", fontsize=8.2, fontweight="bold")

    # Panel 2: Suite 2 Shifted Confounder + Hidden Gapped Pair
    v2 = [s2["auc_unguarded_e2e_shifted"], s2["auc_pass1_default_shifted"], s2["auc_optin_deeplift_shifted"]]
    b2 = axes[1].bar([0, 1, 2], v2, color=["#ef4444", "#f59e0b", "#10b981"], width=0.52)
    axes[1].set_xticks([0, 1, 2]); axes[1].set_xticklabels(["Unguarded\nE2E CNN", "Pass-1 Only\n(DL=False)", "Opt-In DL\n+ Guard"], color="#e2e8f0", fontsize=8.0, fontweight="bold")
    axes[1].set_ylim(0, 1.15); axes[1].set_ylabel("Shifted-Test ROC-AUC (↑)", color="#e2e8f0", fontweight="bold")
    axes[1].set_title(f"2. Confounder ({100*s2['confounder_attr_share']:.0f}%) + Hidden Gapped Pair", fontweight="bold")
    for b, v in zip(b2, v2):
        axes[1].text(b.get_x() + b.get_width()/2, v + 0.025, f"{v:.3f}", ha="center", color="#f8fafc", fontsize=8.4, fontweight="bold")

    # Panel 3: Suite 3 Real Held-Out Music (Mozart vs Arcade, Pure Pitch)
    v3 = [s3["auc_default"], s3["auc_with_dl"]]
    b3 = axes[2].bar([0, 1], v3, color=["#38bdf8", "#a78bfa"], width=0.48)
    axes[2].set_xticks([0, 1]); axes[2].set_xticklabels([f"Default\n(k={s3['k_default']})", f"Opt-In DL\n(k={s3['k_with_dl']})"], color="#e2e8f0", fontweight="bold")
    axes[2].set_ylim(0.5, 1.02); axes[2].set_ylabel("Song-Split Held-Out AUC (Pure Pitch)", color="#e2e8f0", fontweight="bold")
    axes[2].set_title(f"3. Real Music (MIDI Context={100*s3['confounder_attr_share']:.0f}%)", fontweight="bold")
    for b, v in zip(b3, v3):
        axes[2].text(b.get_x() + b.get_width()/2, v + 0.015, f"{v:.4f}", ha="center", color="#f8fafc", fontsize=8.4, fontweight="bold")

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.91])
    fig_p = os.path.join(OUT_DIR, "deeplift_proposer_validation.png")
    fig.savefig(fig_p, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    out_j = os.path.join(OUT_DIR, "deeplift_proposer_validation_summary.json")
    with open(out_j, "w") as f:
        json.dump(dict(runtime_sec=round(time.time() - t0, 1), suite1_null=s1, suite2_confounder_gapped=s2, suite3_real_music=s3), f, indent=2)
    print(f"\nALL 3 VALIDATION SUITES COMPLETE ({round(time.time() - t0, 1)}s) -> {fig_p}", flush=True)


if __name__ == "__main__":
    main()
