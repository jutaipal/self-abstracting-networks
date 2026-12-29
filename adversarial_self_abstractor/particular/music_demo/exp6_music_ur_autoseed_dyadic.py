"""Experiment 6: Music Ur-Autoseed v3 — Isometric Dyadic Beat-Time Gapped Constellations
+ Homophily-Fixed `autoseed_graph` Discovery + Soft Log-Time RBF Prediction-Guided Readout
+ Automated Wormhole Discovery on Mozart & Haydn String Quartets.

Directly mirrors the sibling Vision branch (`autoseed-graph-ur-autoseed/ur_autoseed_v3_dyadic_gapped.py`)
in the 1D musical domain, obeying exact null exchangeability for `autoseed_graph.permuted_labels`:
  - FIXED EDGES  = Pure isometric dyadic beat-time shells log2(Delta_beat / 0.5) in {0, 1, 2, 3, 4}
                   ({0.5, 1.0, 2.0, 4.0, 8.0} beats: 8th, quarter, half-bar, 1-bar, 2-bar!).
                   Passing-note ornamentation subdivides INSIDE a beat shell without breaking
                   beat-time isometry!
  - PERMUTED NODES = Compact 12-state musical role `(harm_cls in 0..5, is_chord_tone in 0..1)`
                   so `permuted_labels` destroys harmonic syntax, passing-tone resolution, and
                   multi-bar tonal returns—letting `autoseed_graph` discover them at FWER <= 0.05!

Compares head-to-head on identical strict whole-quartet splits (Mozart & Haydn) with explicit
lossless bit accounting (11 bits per k=2 rule + Elias-gamma quantized weights):
  - [A]  Local-1hop Ur-Autoseed (adjacent note edges only, like Vision v2 k_near=4)
  - [B1] Dyadic-BeatTime-Gapped Ur-Autoseed v3 (Compact top-8 FWER-sig peaks+shoulders -> low-K wormhole!)
  - [B2] Dyadic-BeatTime-Gapped Ur-Autoseed v3 (Full top-16 FWER-sig peaks+shoulders)
  - [C]  Matched-Size Random Dyadic-Motif Control (same feature count, random observed keys)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
from scipy.optimize import minimize

AUTOSEED_GRAPH_DIR = "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph"
if AUTOSEED_GRAPH_DIR not in sys.path:
    sys.path.insert(0, AUTOSEED_GRAPH_DIR)
import autoseed_graph as ag  # noqa: E402
from autoseed_graph import fastmotifs as fm  # noqa: E402
from autoseed_graph.shoulders import StreamingNullStats, screen_motifs  # noqa: E402

from common import (
    DUR_BINS,
    N_HARM,
    N_IV,
    MovementScore,
    find_local_minima,
    load_curated_pd_corpus,
)
from exp1_feature_lattice import (
    N_FACTORS,
    QUANT_STEP,
    FactorLibrary,
    _stream_nll_bits,
    assemble_full_lattice,
    concat_split,
    fit_stream_subsets,
    make_null_movements,
    quantize_table,
)
from exp5a_lattice_wormholes import eval_11th_bridge_fast

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 20261229

# 5 isometric log2(beat-time / 0.5) dyadic shells: {0.5, 1.0, 2.0, 4.0, 8.0} beats!
SHELL_BEATS = np.array([0.5, 1.0, 2.0, 4.0, 8.0], dtype=np.float64)
SHELL_LOG2 = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)
N_SHELLS = len(SHELL_BEATS)

# Chord-tone LUT (mode in {0: maj, 1: min}, harm in 0..5, pc in 0..11) -> 0/1
CHORD_LUT = np.zeros((2, N_HARM, 12), dtype=np.int32)
_MAJ_SETS = [{0, 4, 7}, {7, 11, 2, 5}, {5, 9, 0}, {2, 5, 9, 0}, {1, 3, 6, 8, 10}, {0, 4, 7}]
_MIN_SETS = [{0, 3, 7}, {7, 11, 2, 5}, {5, 8, 0}, {2, 5, 8, 0}, {1, 4, 6, 9}, {0, 3, 7}]
for _h in range(N_HARM):
    for _p in _MAJ_SETS[_h]:
        CHORD_LUT[0, _h, _p] = 1
    for _p in _MIN_SETS[_h]:
        CHORD_LUT[1, _h, _p] = 1


def causal_beat_times(dur_q: np.ndarray) -> np.ndarray:
    """Strictly causal cumulative beat time b_t = sum_{j < t} DUR_BINS[dur_q[j]]."""
    L = len(dur_q)
    bt = np.zeros(L, dtype=np.float64)
    cum = 0.0
    for t in range(L):
        bt[t] = cum
        cum += float(DUR_BINS[int(dur_q[t])])
    return bt


def movement_node_labels(mv: MovementScore) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes strictly causal (pc, beat_times, 12-state node_label = harm*2 + is_chord_tone)."""
    L = len(mv.iv)
    mode = 1 if mv.is_minor else 0
    bt = causal_beat_times(mv.dur_q)
    pc = np.zeros(L, dtype=np.int32)
    pc[0] = int(mv.pc[0]) % 12
    for t in range(1, L):
        pc[t] = (pc[t - 1] + int(mv.iv[t])) % 12
    labs = np.array([
        int(mv.harm[t]) * 2 + int(CHORD_LUT[mode, int(mv.harm[t]), int(pc[t])])
        for t in range(L)
    ], dtype=np.int32)
    return pc, bt, labs


def build_music_discovery_graph(mv: MovementScore, mode: str = "dyadic") -> nx.DiGraph:
    """Builds a causal directed music graph for actual `autoseed_graph` C-core discovery.

    Edges carry PURE isometric dyadic beat-time shell IDs (1..5):
      - mode == 'local_1hop': adjacent note u = t-1 -> t (elabel = 1 only!)
      - mode == 'dyadic'    : closest causal anchor u < t in each of the 5 isometric log2(beat)
                              shells {0.5, 1, 2, 4, 8} beats (elabel = 1 + shell in 1..5!)
    """
    _, bt, labs = movement_node_labels(mv)
    L = len(labs)
    G = nx.DiGraph()
    for t in range(L):
        G.add_node(t, label=int(labs[t]))

    if mode == "local_1hop":
        for t in range(1, L):
            G.add_edge(t - 1, t, elabel=1)
        return G

    for t in range(1, L):
        bt_t = bt[t]
        best_for_shell: Dict[int, Tuple[float, int]] = {}
        for u in range(t - 1, max(-1, t - 49), -1):
            db = bt_t - bt[u]
            if db < 0.25:
                continue
            if db > 11.0:
                break
            lr = math.log2(db / 0.5)
            sh = int(round(lr))
            if 0 <= sh < N_SHELLS and abs(lr - sh) <= 0.42:
                err = abs(lr - sh)
                if sh not in best_for_shell or err < best_for_shell[sh][0]:
                    best_for_shell[sh] = (err, u)
        for sh, (_, u) in best_for_shell.items():
            G.add_edge(u, t, elabel=1 + sh)  # 1 = 0.5b, 2 = 1b, 3 = 2b, 4 = 4b (1-bar), 5 = 8b (2-bar)!
    return G


def is_trivial_homotypic_local(key) -> bool:
    """Homophily filter matching sibling Vision branch (`ur_autoseed_v3_dyadic_gapped.py`):
    drops trivial 1-hop/shell-0 identical-label smoothness repeats while keeping ALL heterotypic
    constellations and ALL gapped multi-beat shell constellations (elabel >= 2)!"""
    labs, adj = key
    if len(set(labs)) > 1:
        return False
    active_edges = [e for e in adj if e > 0]
    if any(e >= 2 for e in active_edges):
        return False
    return True


def discover_music_ur_autoseed(
    train_mvs: List[MovementScore],
    mode: str = "dyadic",
    n_null: int = 19,
    min_count: int = 8,
    max_motifs: int = 16,
    max_disc_mvs: int = 20,
    seed: int = SEED,
) -> dict:
    """Runs ACTUAL `autoseed_graph` C core (`fm.count_fragments` + `permuted_labels` + `screen_motifs`)
    on Train movement graphs to discover FWER-significant k=2 peaks + calibrated shoulders."""
    if len(train_mvs) > max_disc_mvs:
        step = len(train_mvs) / float(max_disc_mvs)
        disc_mvs = [train_mvs[int(i * step)] for i in range(max_disc_mvs)]
    else:
        disc_mvs = train_mvs

    U_obs = nx.DiGraph()
    offset = 0
    for mid, mv in enumerate(disc_mvs):
        G = build_music_discovery_graph(mv, mode=mode)
        for n, data in G.nodes(data=True):
            U_obs.add_node(n + offset, label=data["label"], mv_id=mid)
        for u, v, data in G.edges(data=True):
            U_obs.add_edge(u + offset, v + offset, elabel=data["elabel"])
        offset += G.number_of_nodes()

    obs_c, _ = fm.count_fragments(U_obs, k=2, label="label", edge_label="elabel", min_count=min_count)
    st = StreamingNullStats(n_null, strata_cuts=(16,))
    st.add_row(0, obs_c)
    stratum_fn = lambda u: U_obs.nodes[u]["mv_id"]
    for r in range(1, n_null + 1):
        G_null = ag.permuted_labels(
            U_obs, swaps_per_node=2, tol=None, seed=seed + r,
            label="label", stratum=stratum_fn,
        )
        nc, _ = fm.count_fragments(G_null, k=2, label="label", edge_label="elabel", min_count=1)
        st.add_row(r, nc)
    stats = st.finalize()
    res = screen_motifs(
        obs_c, stats=stats, alpha=0.05, min_count=min_count,
        include_shoulders=True, neighbourhood="autoseed",
    )

    # Sort FWER-significant selected motifs by excess count (strongest real musical laws first!)
    sig_rows = sorted(
        [r for r in res["selected"] if not is_trivial_homotypic_local(r["key"])],
        key=lambda r: -r.get("excess", r.get("residual", 0.0)),
    )
    sig_keys = [r["key"] for r in sig_rows]
    peaks_extra = sorted(
        [r for r in res["peaks"] if r["excess"] > 0 and not is_trivial_homotypic_local(r["key"])],
        key=lambda r: -r["excess"],
    )
    sh_extra = sorted(
        [r for r in res["shoulders"] if r["residual"] > 0 and not is_trivial_homotypic_local(r["key"])],
        key=lambda r: -r["residual"],
    )
    selected = list(dict.fromkeys(
        sig_keys + [r["key"] for r in peaks_extra[:max_motifs]] + [r["key"] for r in sh_extra[:max_motifs]]
    ))[:max_motifs]

    def parse_k2_keys(keys):
        rules = []
        seen = set()
        for labs, adj in keys:
            # For k=2 directed fragment, adj is flattened 2x2 matrix (e00, e01, e10, e11)
            e01, e10 = adj[1], adj[2]
            if e01 > 0:
                rule = (int(labs[0]), int(labs[1]), int(e01 - 1))  # (src_lab, dst_lab, shell)
                if rule not in seen:
                    seen.add(rule)
                    rules.append(rule)
            if e10 > 0:
                rule = (int(labs[1]), int(labs[0]), int(e10 - 1))
                if rule not in seen:
                    seen.add(rule)
                    rules.append(rule)
        return rules

    rules = parse_k2_keys(selected)
    all_het = [k for k in obs_c.keys() if not is_trivial_homotypic_local(k)]
    rng = np.random.default_rng(seed + 777)
    rand_idx = rng.choice(len(all_het), size=min(len(selected), len(all_het)), replace=False)
    rand_rules = parse_k2_keys([all_het[int(i)] for i in rand_idx])[:len(rules)]

    n_homotypic_dropped = sum(1 for r in res["selected"] if is_trivial_homotypic_local(r["key"]))
    n_gapped_rules = sum(1 for r in rules if r[2] >= 1)
    shell_hist = Counter(r[2] for r in rules)

    return dict(
        mode=mode,
        n_nodes=U_obs.number_of_nodes(),
        n_edges=U_obs.number_of_edges(),
        observed_k2_keys=len(obs_c),
        n_fwer_sig_raw=len(res["selected"]),
        n_fwer_sig_het_or_gapped=len(sig_keys),
        n_homotypic_1hop_dropped=n_homotypic_dropped,
        n_selected_rules=len(rules),
        n_gapped_rules=n_gapped_rules,
        shell_histogram={str(k): int(v) for k, v in sorted(shell_hist.items())},
        rules=rules,
        random_control_rules=rand_rules,
    )


def precompute_soft_ur_autoseed_features(
    mvs: List[MovementScore],
    rules: List[Tuple[int, int, int]],
    log_sigma: float = 0.42,
    mode: str = "dyadic",
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal ADDITIVE Soft Graph-PWM features for discovered k=2 dyadic constellations.

    For each rule m = (src_lab, dst_lab, shell_m):
      - Harmony activation over candidate h in 0..5: fires on h = dst_lab // 2 weighted by soft
        log2(beat-time) RBF over earlier notes u < t with label == src_lab!
      - Melody activation over candidate iv in 0..24 (given known causal harm_t & pc_{t-1}):
        candidate iv gives pc_cand -> is_chord_tone(mode, harm_t, pc_cand) -> dst_lab_cand = harm_t*2 + ct!
        Fires when dst_lab_cand == dst_lab_m, weighted by the SAME causal soft RBF over u < t!
    """
    M = len(rules)
    iv_vals = np.arange(N_IV, dtype=np.int32) - 12
    by_src_sh: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
    for mi, (sl, dl, sh) in enumerate(rules):
        by_src_sh[(sl, sh)].append((mi, dl))

    inv_2s2 = 1.0 / (2.0 * (log_sigma ** 2))
    out_iv_list, out_h_list = [], []

    for mv in mvs:
        pc, bt, labs = movement_node_labels(mv)
        L = len(labs)
        m_idx = 1 if mv.is_minor else 0

        X_iv = np.zeros((L - 1, M, N_IV), dtype=np.float32)
        X_h = np.zeros((L - 1, M, N_HARM), dtype=np.float32)

        for t in range(1, L):
            bt_t = bt[t]
            h_t = int(mv.harm[t])
            pc_cands = (int(pc[t - 1]) + iv_vals) % 12
            ct_cands = CHORD_LUT[m_idx, h_t, pc_cands]  # (25,)
            dst_labs_iv = h_t * 2 + ct_cands            # (25,)

            u_lo = (t - 1) if mode == "local_1hop" else max(0, t - 36)
            for u in range(t - 1, u_lo - 1, -1):
                if mode == "local_1hop":
                    sh_cands = [(0, 1.0)]
                else:
                    db = bt_t - bt[u]
                    if db < 0.20:
                        continue
                    if db > 11.5:
                        break
                    lr = math.log2(db / 0.5)
                    sh_cands = []
                    for sh in range(N_SHELLS):
                        d_lr = lr - SHELL_LOG2[sh]
                        if abs(d_lr) <= 1.25:
                            w_rbf = math.exp(-(d_lr * d_lr) * inv_2s2)
                            if w_rbf > 0.05:
                                sh_cands.append((sh, w_rbf))
                sl_u = int(labs[u])
                for sh, w_rbf in sh_cands:
                    hit_rules = by_src_sh.get((sl_u, sh))
                    if not hit_rules:
                        continue
                    for mi, dl_m in hit_rules:
                        X_h[t - 1, mi, dl_m // 2] += w_rbf
                        if (dl_m // 2) == h_t:
                            X_iv[t - 1, mi, dst_labs_iv == dl_m] += w_rbf

        out_iv_list.append(np.log1p(X_iv))
        out_h_list.append(np.log1p(X_h))

    return np.concatenate(out_iv_list, axis=0), np.concatenate(out_h_list, axis=0)


def fit_ur_autoseed_readout(
    base_tr: np.ndarray,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    eval_Xs: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, Dict[str, np.ndarray], float, List[float]]:
    """Unfactorized direct linear readout (Spring.lean-safe) with explicit quantized bit pricing:
      11 bits per active k=2 rule (src_lab 4b + dst_lab 4b + dyadic shell 3b) + Elias-gamma weights + 6b sigma.
    """
    N_tr, M, V = X_tr.shape
    ar_tr = np.arange(N_tr)
    X_tr_c = (X_tr - X_tr.mean(axis=2, keepdims=True)).astype(np.float64)

    def fg(w: np.ndarray):
        lg = base_tr + np.tensordot(X_tr_c, w, axes=([1], [0]))
        mx = np.max(lg, axis=1, keepdims=True)
        ex = np.exp(lg - mx)
        s = np.sum(ex, axis=1, keepdims=True)
        p = ex / s
        nll = float(np.sum(mx[:, 0] + np.log(s[:, 0]) - lg[ar_tr, y_tr])) / N_tr + 1e-3 * float(np.sum(w * w))
        exp_x = np.einsum("nv,nmv->nm", p, X_tr_c)
        obs_x = X_tr_c[ar_tr, :, y_tr]
        grad = np.mean(exp_x - obs_x, axis=0) + 2e-3 * w
        return nll, grad

    opt = minimize(fg, np.zeros(M), jac=True, method="L-BFGS-B",
                   bounds=[(-4.0, 4.0)] * M, options={"maxiter": 30})
    w_q, param_bits = quantize_table(opt.x, step=QUANT_STEP)
    n_active = int(np.sum(np.abs(w_q) > 1e-9))
    total_bits = float(n_active * 11.0 + param_bits + 6.0)

    delta_tr = np.tensordot(X_tr_c, w_q, axes=([1], [0]))
    delta_tr -= delta_tr.mean(axis=1, keepdims=True)

    deltas_ev = {}
    for name, X_ev in eval_Xs.items():
        X_c = (X_ev - X_ev.mean(axis=2, keepdims=True)).astype(np.float64)
        de = np.tensordot(X_c, w_q, axes=([1], [0]))
        de -= de.mean(axis=1, keepdims=True)
        deltas_ev[name] = de

    return delta_tr, deltas_ev, total_bits, [round(float(x), 4) for x in w_q]


def run_composer(composer: str) -> dict:
    t0 = time.time()
    print(f"\n================ EXPERIMENT 6 (MUSIC UR-AUTOSEED v3 DYADIC): {composer} ================", flush=True)
    splits, _ = load_curated_pd_corpus(composer)
    tr_mvs, va_mvs, te_mvs = splits["train"], splits["val"], splits["test"]
    te_bar_mvs = make_null_movements(te_mvs, "bar_shuffle", seed=2026)

    tr = concat_split(tr_mvs)
    va = concat_split(va_mvs)
    te = concat_split(te_mvs)
    te_bn = concat_split(te_bar_mvs)

    lib = FactorLibrary(tr, alpha=2.0)
    tr_lg, va_lg, te_lg, bn_lg = (
        lib.eval_factor_logits(tr), lib.eval_factor_logits(va),
        lib.eval_factor_logits(te), lib.eval_factor_logits(te_bn),
    )

    base_stream_res = {}
    for st, y_key in (("harm", "harm"), ("dur", "dur"), ("iv", "iv")):
        ev_map = {
            "val": (va_lg[st][0], va_lg[st][1], va[y_key]),
            "test": (te_lg[st][0], te_lg[st][1], te[y_key]),
        }
        base_stream_res[st], _ = fit_stream_subsets(tr_lg[st][0], tr_lg[st][1], tr[y_key], ev_map)

    base_m, base_r = assemble_full_lattice(lib, base_stream_res, ["train", "val", "test"])
    base_tot = base_m + base_r["test"]
    g_orig = int(np.argmin(base_tot))
    mins_orig = find_local_minima(base_tot, N_FACTORS, radius=1)
    trapped_orig = [m for m in mins_orig if float(base_tot[m]) > float(base_tot[g_orig]) + 1e-6]

    # 1. Run ACTUAL `autoseed_graph` discovery on BOTH Local-1hop AND Dyadic-BeatTime-Gapped graphs!
    #    Use n_null=25 so min empirical p = 1/26 = 0.0385 < alpha=0.05!
    disc_local = discover_music_ur_autoseed(tr_mvs, mode="local_1hop", n_null=25, min_count=8, max_motifs=16)
    disc_dyadic = discover_music_ur_autoseed(tr_mvs, mode="dyadic", n_null=25, min_count=8, max_motifs=16)
    print(f"  [Discovery Local-1hop ] obs_k2={disc_local['observed_k2_keys']}, FWER_sig={disc_local['n_fwer_sig_raw']} "
          f"(dropped {disc_local['n_homotypic_1hop_dropped']} homotypic), selected={disc_local['n_selected_rules']}", flush=True)
    print(f"  [Discovery Dyadic-v3  ] obs_k2={disc_dyadic['observed_k2_keys']}, FWER_sig={disc_dyadic['n_fwer_sig_raw']} "
          f"(het/gap_sig={disc_dyadic['n_fwer_sig_het_or_gapped']}, dropped {disc_dyadic['n_homotypic_1hop_dropped']} homotypic), "
          f"selected={disc_dyadic['n_selected_rules']} (gapped={disc_dyadic['n_gapped_rules']}, shells={disc_dyadic['shell_histogram']})", flush=True)

    arms = [
        ("A_UrAutoseed_Local1hop_16", disc_local["rules"], "local_1hop", 0.35),
        ("B1_UrAutoseed_Dyadic_Compact8", disc_dyadic["rules"][:8], "dyadic", 0.42),
        ("B2_UrAutoseed_Dyadic_Full16", disc_dyadic["rules"], "dyadic", 0.42),
        ("C_RandomDyadic_Control_16", disc_dyadic["random_control_rules"], "dyadic", 0.42),
    ]

    arm_results = {}
    base_r_te_hv = _stream_nll_bits(te_lg["harm"][0], te["harm"]) + _stream_nll_bits(te_lg["iv"][0], te["iv"])
    base_r_bn_hv = _stream_nll_bits(bn_lg["harm"][0], te_bn["harm"]) + _stream_nll_bits(bn_lg["iv"][0], te_bn["iv"])

    for arm_name, rules, mode, sigma in arms:
        X_iv_tr, X_h_tr = precompute_soft_ur_autoseed_features(tr_mvs, rules, log_sigma=sigma, mode=mode)
        X_iv_va, X_h_va = precompute_soft_ur_autoseed_features(va_mvs, rules, log_sigma=sigma, mode=mode)
        X_iv_te, X_h_te = precompute_soft_ur_autoseed_features(te_mvs, rules, log_sigma=sigma, mode=mode)
        X_iv_bn, X_h_bn = precompute_soft_ur_autoseed_features(te_bar_mvs, rules, log_sigma=sigma, mode=mode)

        dh_tr, dh_ev, bh_bits, wh = fit_ur_autoseed_readout(
            tr_lg["harm"][0], X_h_tr, tr["harm"],
            {"val": X_h_va, "test": X_h_te, "bar_null": X_h_bn},
        )
        dv_tr, dv_ev, bv_bits, wv = fit_ur_autoseed_readout(
            tr_lg["iv"][0], X_iv_tr, tr["iv"],
            {"val": X_iv_va, "test": X_iv_te, "bar_null": X_iv_bn},
        )

        # Shared rule keys are transmitted ONCE across harm+iv (not double-counted!); charge union of active rules!
        active_union = sum(1 for a, b in zip(wh, wv) if abs(a) > 1e-9 or abs(b) > 1e-9)
        _, pb_h = quantize_table(np.array(wh), step=QUANT_STEP)
        _, pb_v = quantize_table(np.array(wv), step=QUANT_STEP)
        m_arm_bits = float(active_union * 11.0 + pb_h + pb_v + 6.0)

        arm_r_te_hv = _stream_nll_bits(te_lg["harm"][0] + dh_ev["test"], te["harm"]) + _stream_nll_bits(te_lg["iv"][0] + dv_ev["test"], te["iv"])
        standalone_gain_te = base_r_te_hv - (arm_r_te_hv + m_arm_bits)
        arm_r_bn_hv = _stream_nll_bits(bn_lg["harm"][0] + dh_ev["bar_null"], te_bn["harm"]) + _stream_nll_bits(bn_lg["iv"][0] + dv_ev["bar_null"], te_bn["iv"])
        standalone_gain_bn = base_r_bn_hv - (arm_r_bn_hv + m_arm_bits)

        w_res = eval_11th_bridge_fast(
            lib, base_stream_res, base_m, base_r["val"], base_r["test"],
            tr_lg, va_lg, te_lg, tr, va, te,
            arm_name, m_arm_bits,
            {"harm": dh_tr, "iv": dv_tr},
            {"harm": dh_ev["val"], "iv": dv_ev["val"]},
            {"harm": dh_ev["test"], "iv": dv_ev["test"]},
            trapped_orig, g_orig,
        )
        w_res.pop("_arrays", None)
        w_res["standalone_mdl_gain_over_unigram_test"] = round(float(standalone_gain_te), 2)
        w_res["standalone_mdl_gain_bar_shuffle_null"] = round(float(standalone_gain_bn), 2)
        w_res["n_active_rules_union"] = int(active_union)
        arm_results[arm_name] = w_res

        print(
            f"  [{arm_name:29s}] m(W)={m_arm_bits:5.1f}b | "
            f"Standalone={standalone_gain_te:+8.1f}b (BarNull={standalone_gain_bn:+8.1f}b) | "
            f"LatticeGain={w_res['new_global_gain_bits']:+7.1f}b (ValSel={w_res['val_selected_gain_bits']:+7.1f}b) | "
            f"H1_bar: {w_res['mean_barrier_before']:5.1f}b→{w_res['mean_barrier_after_to_new_global']:5.1f}b "
            f"(-{w_res['mean_barrier_reduction_pct']:5.1f}%, 0b={w_res['n_lms_zero_barrier']}/{w_res['n_lms_total']}) | "
            f"Trapped={w_res['n_trapped_r1_after']}", flush=True
        )

    return dict(
        composer=composer,
        baseline_global_bits=round(float(base_tot[g_orig]), 2),
        baseline_n_trapped_r1=len(trapped_orig),
        discovery_local_1hop={k: v for k, v in disc_local.items() if k not in ("rules", "random_control_rules")},
        discovery_dyadic_v3={k: v for k, v in disc_dyadic.items() if k not in ("rules", "random_control_rules")},
        top_dyadic_rules_discovered=disc_dyadic["rules"][:12],
        arms=arm_results,
        runtime_sec=round(time.time() - t0, 2),
    )


def main():
    out = {}
    for comp in ("Mozart", "Haydn"):
        out[comp] = run_composer(comp)
    path = os.path.join(OUT_DIR, "exp6_music_ur_autoseed_dyadic_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Experiment 6 results to {path}", flush=True)


if __name__ == "__main__":
    main()
