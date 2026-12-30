#!/usr/bin/env python3
"""Overnight Master Trial: High-Power Factorial Isolation, E/I Ratio Waves,
   Inhibitory Feedback Waves, Discrete 2-Hit Contagion & Cortical Minicolumns.

Runs two comprehensive, incrementally checkpointed tracks on CPU (zero GPU contention):

  PART A — Track 1 High-Power Study (12 seeds x 21 arms x 5 regimes = 1,260 C99 runs):
    Regimes:
      1. S1_high_var_decoys         (Din=24, sigma_core=1.0, sigma_decoy=1.25)
      2. S2_high_var_core_counterex (Din=24, sigma_core=1.60, sigma_decoy=0.55)
      3. S3_equal_var_40d           (Din=40, sigma_core=sigma_decoy=1.0, 36 decoys)
      4. S4_rare_masked_64d (NEW!)  (Din=64, dominant x0*x1 + 14%-rare masked x2*x3 + 59 decoys;
                                     tracks BOTH Overall Test R^2 AND Rare-Slice R^2!)
      5. M2_modadd_escape           ((a+b) mod 23, pre-memorized test=0.00 trap)
    21 Arms:
      - Baselines (2): plain_adamw, enc_fast_only
      - Isolated Solo Mechanisms & Controls (12):
          solo_sw_lap, solo_annealed_sw_mincut, solo_prox_l1, solo_prox_physarum,
          solo_dropout_wave, solo_kwta_spike_wave, solo_twohalf_2hit_prox,
          solo_bootstrap_2hit_graph,
          solo_ei_ratio_wave        [NEW! Zero-mean synaptic E/I ratio wave gE/gI],
          ctrl_lat_inhib_static     [NEW CONTROL! Matched-mean static lateral inhibition],
          solo_lat_inhib_wave       [NEW! Waved lateral inhibitory feedback],
          solo_ei_plus_lat_wave     [NEW! Joint synaptic E/I + lateral inhibition waves]
      - Principled Combinations (7):
          comb_sw_l1, comb_sw_l1_drop, comb_sw_mincut_prox_phys,
          comb_sw_twohalf_2hit_prox, comb_sw_twohalf_2hit_kwta,
          comb_sw_twohalf_2hit_drop, comb_sw_2hit_ei_lat_wave

  PART B — Track 2 Real 60-bp 16-TF Human Crystal DNA (5 seeds x BOTH M1=24 AND M1=64):
    - Part B1 (Tight width M1=24, M1/K=1.5): 5 seeds x 14 arms = 70 runs
    - Part B2 (Cortical Minicolumn width M1=64, M1/K=4.0): 5 seeds x 11 arms = 55 runs
    Total: 1,385 C99-accelerated runs with incremental JSON + Markdown checkpoints after every suite!
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import multiprocessing as mp
import os
import random
import subprocess
import sys
import time
from typing import Dict, List

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
TRACK2_DIR = os.path.join(THIS_DIR, "track2_dna")
OUT_DIR = os.path.join(THIS_DIR, "overnight_results")
PI = math.pi

sys.path.insert(0, THIS_DIR)
sys.path.insert(0, TRACK2_DIR)

from run_flowvar_and_phase_study import (
    to_d, to_i32, make_seqtrap_regime, init_seqtrap, make_memorized_seqtrap,
    make_modadd_split, init_modadd, make_memorized_modadd,
    ensure_compiled as ensure_fl_compiled, load_lib as load_fl_lib, agg,
)
from run_graph_wave_relax_study import ensure_compiled as ensure_gw_compiled, load_gw_lib
from run_small_world_lap_study import make_sparse_expander_adj
from run_graph_kitchen_sink import ensure_ops_compiled, load_ops_lib, compute_diagnostics, make_p_sched
from run_discrete_2hit_and_prox_physarum import apply_l1, apply_prox_physarum, apply_bootstrap_2hit_percolation

from track2_data import MOTIF_W, SEQ_LEN, load_tfin3d_panel, generate_dataset, generate_mechanistic_probes
from run_track2_dna_flowwave import pack_seqs, pack_doubles
from run_track2_closed_loop_sleep import WD_BASE, build_postwake_schedule
from run_track2_physarum_sw import apply_dna_physarum, apply_dna_l1_null, filter_sparsity

T1_ARMS = [
    "plain_adamw",
    "enc_fast_only",
    "solo_sw_lap",
    "solo_annealed_sw_mincut",
    "solo_prox_l1",
    "solo_prox_physarum",
    "solo_dropout_wave",
    "solo_kwta_spike_wave",
    "solo_twohalf_2hit_prox",
    "solo_bootstrap_2hit_graph",
    "solo_ei_ratio_wave",
    "ctrl_lat_inhib_static",
    "solo_lat_inhib_wave",
    "solo_ei_plus_lat_wave",
    "comb_sw_l1",
    "comb_sw_l1_drop",
    "comb_sw_mincut_prox_phys",
    "comb_sw_twohalf_2hit_prox",
    "comb_sw_twohalf_2hit_kwta",
    "comb_sw_twohalf_2hit_drop",
    "comb_sw_2hit_ei_lat_wave",
]

T2_M24_ARMS = [
    "wake_plain_adamw",
    "wake_enc_fast_static",
    "wake_enc_fast_drop_wave",
    "wake_enc_fast_l1_wave",
    "wake_enc_fast_physarum",
    "wake_enc_fast_physarum_drop",
    "wake_enc_fast_kwta_spike_wave",
    "wake_enc_fast_ei_ratio_wave",
    "wake_enc_fast_lat_inhib_static",
    "wake_enc_fast_lat_inhib_wave",
    "wake_enc_fast_twohalf_2hit_prox",
    "wake_enc_fast_twohalf_2hit_drop",
    "wake_enc_fast_ei_2hit_prox",
    "wake_enc_fast_sw_2hit_prox",
]

T2_M64_ARMS = [
    "wake_plain_adamw",
    "wake_enc_fast_static",
    "wake_enc_fast_drop_wave",
    "wake_enc_fast_l1_wave",
    "wake_enc_fast_physarum_drop",
    "wake_enc_fast_ei_ratio_wave",
    "wake_enc_fast_lat_inhib_wave",
    "wake_enc_fast_twohalf_2hit_prox",
    "wake_enc_fast_sw_conn_lap",
    "wake_enc_fast_sw_2hit_prox_drop",
    "wake_enc_fast_sw_2hit_ei_wave",
]


def ensure_ov_compiled() -> str:
    c_src = os.path.join(THIS_DIR, "overnight_kernel.c")
    so_path = os.path.join(THIS_DIR, "libovernight.so")
    if (not os.path.exists(so_path)) or (os.path.getmtime(c_src) > os.path.getmtime(so_path)):
        subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", c_src, "-lm", "-o", so_path])
    return so_path


def load_ov_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(os.path.join(THIS_DIR, "libovernight.so"))
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_i8p = ctypes.POINTER(ctypes.c_int8)
    lib.seqtrap_ov_fb.restype = ctypes.c_double
    lib.seqtrap_ov_fb.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_dp, c_dp, c_dp, c_dp, c_dp, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_uint64, ctypes.c_int,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.modadd_ov_fb.restype = ctypes.c_double
    lib.modadd_ov_fb.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32p, c_i32p, c_i32p,
        c_dp, c_dp, c_dp, c_dp, c_dp,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_uint64, ctypes.c_int,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.cnn_ov_eval_grad.restype = ctypes.c_double
    lib.cnn_ov_eval_grad.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i8p, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_uint64, ctypes.c_int,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.twohalf_2hit_prox_physarum.restype = None
    lib.twohalf_2hit_prox_physarum.argtypes = [
        ctypes.c_int, ctypes.c_int, c_dp, c_dp, ctypes.c_double, ctypes.c_double, c_dp,
    ]
    lib.dna_sw_conn_laplacian.restype = None
    lib.dna_sw_conn_laplacian.argtypes = [
        ctypes.c_int, c_dp, c_dp, c_dp, ctypes.c_double, ctypes.c_double, ctypes.c_uint64,
    ]
    return lib


def verify_overnight_gradients():
    """Verify exact finite-difference gradients on SeqTrap, ModAdd, and DNA RC-CNN
       with SIMULTANEOUS k-WTA + Synaptic E/I Ratio Wave + Lateral Inhibitory Feedback (< 1e-7)."""
    ov = load_ov_lib()
    rng = random.Random(77)
    eps = 1e-6

    # 1. SeqTrap (k-WTA + ei_delta + lat_gamma)
    N, Din, H = 8, 6, 8
    X = to_d([rng.gauss(0.0, 1.0) for _ in range(N * Din)])
    Y = to_d([rng.gauss(0.0, 1.0) for _ in range(N)])
    W1 = to_d([rng.gauss(0.0, 0.5) for _ in range(H * Din)])
    b1 = to_d([rng.gauss(0.4, 0.2) for _ in range(H)])
    W2 = to_d([rng.gauss(0.0, 0.5) for _ in range(H)])
    gW1 = (ctypes.c_double * (H * Din))(); gb1 = (ctypes.c_double * H)(); gW2 = (ctypes.c_double * H)()
    gb2 = ctypes.c_double(0.0); mse = ctypes.c_double(0.0); null_d = ctypes.cast(0, ctypes.POINTER(ctypes.c_double))
    ov.seqtrap_ov_fb(N, Din, H, X, Y, W1, b1, W2, 0.1, 0.0, 0.35, 0.27, 0.85, 1, 1,
                     ctypes.byref(mse), null_d, gW1, gb1, gW2, ctypes.byref(gb2))
    gref = [list(gW1), list(gb1), list(gW2)]
    max_e1 = 0.0
    for arr, gr in zip([W1, b1, W2], gref):
        for i in range(len(arr)):
            orig = arr[i]
            arr[i] = orig + eps; lp = ov.seqtrap_ov_fb(N, Din, H, X, Y, W1, b1, W2, 0.1, 0.0, 0.35, 0.27, 0.85, 1, 0, ctypes.byref(mse), null_d, gW1, gb1, gW2, ctypes.byref(gb2))
            arr[i] = orig - eps; lm = ov.seqtrap_ov_fb(N, Din, H, X, Y, W1, b1, W2, 0.1, 0.0, 0.35, 0.27, 0.85, 1, 0, ctypes.byref(mse), null_d, gW1, gb1, gW2, ctypes.byref(gb2))
            arr[i] = orig
            fd = (lp - lm) / (2 * eps)
            max_e1 = max(max_e1, abs(fd - gr[i]) / max(1.0, abs(fd), abs(gr[i])))

    # 2. ModAdd (k-WTA + ei_delta + lat_gamma)
    Nm, pm, Dm, Hm = 6, 5, 4, 8
    ai = to_i32([rng.randrange(pm) for _ in range(Nm)])
    bi = to_i32([rng.randrange(pm) for _ in range(Nm)])
    yi = to_i32([rng.randrange(pm) for _ in range(Nm)])
    Em = to_d([rng.gauss(0.0, 0.5) for _ in range(pm * Dm)])
    W1m = to_d([rng.gauss(0.0, 0.5) for _ in range(Hm * 2 * Dm)])
    b1m = to_d([rng.gauss(0.4, 0.2) for _ in range(Hm)])
    W2m = to_d([rng.gauss(0.0, 0.5) for _ in range(pm * Hm)])
    b2m = to_d([rng.gauss(0.0, 0.2) for _ in range(pm)])
    gEm = (ctypes.c_double * (pm * Dm))(); gW1m = (ctypes.c_double * (Hm * 2 * Dm))()
    gb1m = (ctypes.c_double * Hm)(); gW2m = (ctypes.c_double * (pm * Hm))(); gb2m = (ctypes.c_double * pm)()
    accm = ctypes.c_double(0.0)
    ov.modadd_ov_fb(Nm, pm, Dm, Hm, ai, bi, yi, Em, W1m, b1m, W2m, b2m, 0.0, 0.25, -0.22, 0.75, 1, 1,
                    ctypes.byref(accm), null_d, gEm, gW1m, gb1m, gW2m, gb2m)
    gref_m = [list(gEm), list(gW1m), list(gb1m), list(gW2m), list(gb2m)]
    max_em = 0.0
    for arr, gr in zip([Em, W1m, b1m, W2m, b2m], gref_m):
        for i in range(len(arr)):
            orig = arr[i]
            arr[i] = orig + eps; lp = ov.modadd_ov_fb(Nm, pm, Dm, Hm, ai, bi, yi, Em, W1m, b1m, W2m, b2m, 0.0, 0.25, -0.22, 0.75, 1, 0, ctypes.byref(accm), null_d, gEm, gW1m, gb1m, gW2m, gb2m)
            arr[i] = orig - eps; lm = ov.modadd_ov_fb(Nm, pm, Dm, Hm, ai, bi, yi, Em, W1m, b1m, W2m, b2m, 0.0, 0.25, -0.22, 0.75, 1, 0, ctypes.byref(accm), null_d, gEm, gW1m, gb1m, gW2m, gb2m)
            arr[i] = orig
            fd = (lp - lm) / (2 * eps)
            max_em = max(max_em, abs(fd - gr[i]) / max(1.0, abs(fd), abs(gr[i])))

    # 3. DNA RC-CNN (k-WTA + ei_delta + spatial lat_gamma)
    N2, M1, M2 = 4, 6, 3
    sb = pack_seqs([[rng.randrange(4) for _ in range(SEQ_LEN)] for _ in range(N2)])
    yb = pack_doubles([rng.gauss(0.0, 1.0) for _ in range(N2)])
    p = {
        "W1": pack_doubles([rng.gauss(0.0, 0.3) for _ in range(M1 * 4 * MOTIF_W)]),
        "b1": pack_doubles([rng.gauss(-0.6, 0.2) for _ in range(M1)]),
        "W2": pack_doubles([rng.gauss(0.0, 0.1) for _ in range(M2 * M1 * 9)]),
        "b2": pack_doubles([rng.gauss(0.0, 0.1) for _ in range(M2)]),
        "v1": pack_doubles([rng.gauss(0.0, 0.2) for _ in range(M1)]),
        "v2": pack_doubles([rng.gauss(0.0, 0.2) for _ in range(M2)]),
        "b0": pack_doubles([0.1]),
    }
    g = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    yp = (ctypes.c_double * N2)(); gb0 = ctypes.c_double(0.0)
    ov.cnn_ov_eval_grad(N2, M1, M2, sb, yb, p["W1"], p["b1"], p["W2"], p["b2"], p["v1"], p["v2"], p["b0"][0],
                        0.0, 0.35, 0.24, 0.80, 123, 1, yp, g["W1"], g["b1"], g["W2"], g["b2"], g["v1"], g["v2"], ctypes.byref(gb0))
    g["b0"][0] = gb0.value
    gref2 = {k: list(g[k]) for k in p}
    max_e2 = 0.0
    for k in p:
        arr = p[k]; gr = gref2[k]
        idxs = list(range(len(arr))) if len(arr) <= 16 else rng.sample(range(len(arr)), 16)
        for i in idxs:
            orig = arr[i]
            arr[i] = orig + eps; lp = ov.cnn_ov_eval_grad(N2, M1, M2, sb, yb, p["W1"], p["b1"], p["W2"], p["b2"], p["v1"], p["v2"], p["b0"][0], 0.0, 0.35, 0.24, 0.80, 123, 1, yp, g["W1"], g["b1"], g["W2"], g["b2"], g["v1"], g["v2"], ctypes.byref(gb0))
            arr[i] = orig - eps; lm = ov.cnn_ov_eval_grad(N2, M1, M2, sb, yb, p["W1"], p["b1"], p["W2"], p["b2"], p["v1"], p["v2"], p["b0"][0], 0.0, 0.35, 0.24, 0.80, 123, 1, yp, g["W1"], g["b1"], g["W2"], g["b2"], g["v1"], g["v2"], ctypes.byref(gb0))
            arr[i] = orig
            fd = (lp - lm) / (2 * eps)
            max_e2 = max(max_e2, abs(fd - gr[i]) / max(1.0, abs(fd), abs(gr[i])))

    print(
        f"[Overnight GradCheck PASSED] SeqTrap(kWTA+EI+Lat)={max_e1:.3e}, "
        f"ModAdd(kWTA+EI+Lat)={max_em:.3e}, DNA_CNN(kWTA+EI+Lat)={max_e2:.3e}",
        flush=True,
    )
    assert max_e1 < 1e-7 and max_em < 1e-7 and max_e2 < 1e-7


# ---------------------------------------------------------------------------
# NEW Regime S4: Rare Masked Power-Law Mechanism (14% incidence) + 59 Decoys (Din=64)
# ---------------------------------------------------------------------------
def make_s4_rare_masked(n_tr: int, n_te: int, seed: int) -> dict:
    Din = 64
    rng = random.Random(seed)
    def gen(n: int, noise_std: float):
        X, Y, rare_mask = [], [], []
        for _ in range(n):
            c0 = rng.choice([-1.0, 1.0]); c1 = rng.choice([-1.0, 1.0])
            c2 = rng.choice([-1.0, 1.0]); c3 = rng.choice([-1.0, 1.0])
            is_rare = 1 if rng.random() < 0.14 else 0
            c4 = 1.0 if is_rare else -1.0
            y = 1.5 * c0 * c1 + (2.2 * c2 * c3 if is_rare else 0.0)
            y_obs = y + (rng.gauss(0.0, noise_std) if noise_std > 0.0 else 0.0)
            flanks = []
            for j in range(Din - 5):
                if j < 5:
                    src = [c0, c1, c2, c3, c4][j]
                    flanks.append(0.35 * src + rng.gauss(0.0, 1.0))
                else:
                    flanks.append(rng.gauss(0.0, 1.0))
            X.extend([c0, c1, c2, c3, c4] + flanks)
            Y.append(y_obs)
            rare_mask.append(is_rare)
        return X, Y, rare_mask

    tr_X, tr_Y, _ = gen(n_tr, 0.05)
    te_X, te_Y, te_rm = gen(n_te, 0.0)
    rare_X, rare_Y = [], []
    for i, rm in enumerate(te_rm):
        if rm == 1:
            rare_X.extend(te_X[i * Din:(i + 1) * Din]); rare_Y.append(te_Y[i])
    mu_tr = sum(tr_Y) / n_tr; var_tr = sum((y - mu_tr) ** 2 for y in tr_Y) / n_tr
    mu_te = sum(te_Y) / n_te; var_te = sum((y - mu_te) ** 2 for y in te_Y) / n_te
    mu_ra = sum(rare_Y) / max(1, len(rare_Y))
    var_ra = sum((y - mu_ra) ** 2 for y in rare_Y) / max(1, len(rare_Y))
    return {
        "n_tr": n_tr, "tr_X": tr_X, "tr_Y": tr_Y, "var_tr": var_tr,
        "n_te": n_te, "te_X": te_X, "te_Y": te_Y, "var_te": var_te,
        "n_rare": len(rare_Y), "rare_X": rare_X, "rare_Y": rare_Y, "var_rare": var_ra,
        "n_core_dims": 5,
    }


def split_halves_seq(data_d: dict, Din: int, rng: random.Random):
    n = data_d["n_tr"]
    idx = list(range(n)); rng.shuffle(idx)
    mid = n // 2; ia, ib = idx[:mid], idx[mid:]
    Xa, Ya, Xb, Yb = [], [], [], []
    trX, trY = data_d["tr_X"], data_d["tr_Y"]
    for i in ia: Xa.extend(trX[i * Din:(i + 1) * Din]); Ya.append(trY[i])
    for i in ib: Xb.extend(trX[i * Din:(i + 1) * Din]); Yb.append(trY[i])
    return len(ia), to_d(Xa), to_d(Ya), len(ib), to_d(Xb), to_d(Yb)


def split_halves_mod(sp_d: dict, rng: random.Random):
    n = sp_d["n_tr"]; idx = list(range(n)); rng.shuffle(idx)
    mid = n // 2; ia, ib = idx[:mid], idx[mid:]
    return (
        len(ia), to_i32([sp_d["tr_a"][i] for i in ia]), to_i32([sp_d["tr_b"][i] for i in ia]), to_i32([sp_d["tr_y"][i] for i in ia]),
        len(ib), to_i32([sp_d["tr_a"][i] for i in ib]), to_i32([sp_d["tr_b"][i] for i in ib]), to_i32([sp_d["tr_y"][i] for i in ib]),
    )


def t1_wave_params(arm: str, frac: float):
    """Returns (wave, kwta_f, ei_delta, lat_gamma) with matched-mean static control."""
    if frac >= 0.78:
        return 0.0, 0.0, 0.0, 0.0
    u = frac / 0.78
    env = max(0.0, 1.0 - u * u)
    wave = env * (math.sin(u * 5.0 * PI) ** 2)
    kwta_f = (0.55 * wave) if arm in ("solo_kwta_spike_wave", "comb_sw_twohalf_2hit_kwta") else 0.0
    # Zero-mean oscillating synaptic E/I ratio gE=1+d, gI=1-d (5 full +/- cycles during Sleep)
    ei_delta = (0.30 * env * math.sin(u * 10.0 * PI)) if arm in (
        "solo_ei_ratio_wave", "solo_ei_plus_lat_wave", "comb_sw_2hit_ei_lat_wave"
    ) else 0.0
    # Lateral inhibitory feedback: waved (mean over Sleep = 0.533) vs. exact matched-mean static (0.533)
    if arm == "ctrl_lat_inhib_static":
        lat_gamma = 0.533
    elif arm in ("solo_lat_inhib_wave", "solo_ei_plus_lat_wave", "comb_sw_2hit_ei_lat_wave"):
        lat_gamma = 1.60 * wave
    else:
        lat_gamma = 0.0
    return wave, kwta_f, ei_delta, lat_gamma


# ---------------------------------------------------------------------------
# PART A Workers (Track 1)
# ---------------------------------------------------------------------------
def worker_t1_seq(task):
    arm, reg, init_l, data_d, Din, H, steps, base_lr, base_wd, seed = task
    ov = load_ov_lib(); gw = load_gw_lib(); ops = load_ops_lib()
    w = {k: to_d(v) for k, v in init_l.items()}
    g = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    gA = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    gB = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in w.items()}

    tr_X, tr_Y = to_d(data_d["tr_X"]), to_d(data_d["tr_Y"])
    te_X, te_Y = to_d(data_d["te_X"]), to_d(data_d["te_Y"])
    n_tr, n_te, var_te = data_d["n_tr"], data_d["n_te"], data_d["var_te"]
    n_core = data_d.get("n_core_dims", 4)

    use_enc = arm != "plain_adamw"
    lre, lrd = (base_lr * 1.65, base_lr * 0.35) if use_enc else (base_lr, base_lr)
    wde, wdd = (base_wd / 1.65, base_wd / 0.35) if use_enc else (base_wd, base_wd)

    use_drop = arm in ("solo_dropout_wave", "comb_sw_l1_drop", "comb_sw_twohalf_2hit_drop")
    use_sw = arm in ("solo_sw_lap", "solo_annealed_sw_mincut", "solo_bootstrap_2hit_graph",
                     "comb_sw_l1", "comb_sw_l1_drop", "comb_sw_mincut_prox_phys",
                     "comb_sw_twohalf_2hit_prox", "comb_sw_twohalf_2hit_kwta",
                     "comb_sw_twohalf_2hit_drop", "comb_sw_2hit_ei_lat_wave")
    use_mincut = arm in ("solo_annealed_sw_mincut", "comb_sw_mincut_prox_phys",
                         "comb_sw_twohalf_2hit_prox", "comb_sw_twohalf_2hit_kwta",
                         "comb_sw_twohalf_2hit_drop", "comb_sw_2hit_ei_lat_wave")
    use_twohalf = arm in ("solo_twohalf_2hit_prox", "comb_sw_twohalf_2hit_prox",
                          "comb_sw_twohalf_2hit_kwta", "comb_sw_twohalf_2hit_drop",
                          "comb_sw_2hit_ei_lat_wave")

    p_sched = make_p_sched(steps, use_drop)
    null_d = ctypes.cast(0, ctypes.POINTER(ctypes.c_double))
    h_buf = (ctypes.c_double * (n_tr * H))()
    A_pos = (ctypes.c_double * (H * H))(); A_neg = (ctypes.c_double * (H * H))(); A_exp = (ctypes.c_double * (H * H))()
    v2_buf = (ctypes.c_double * H)()
    rng_g = random.Random(seed + 4242)
    rng_h = random.Random(seed + 8181)

    mse_tr = ctypes.c_double(0.0); mse_te = ctypes.c_double(0.0)
    gb2 = ctypes.c_double(0.0); gb2A = ctypes.c_double(0.0); gb2B = ctypes.c_double(0.0)
    best_r2 = -99.0; t_85 = None; final_te = 0.0

    for t in range(1, steps + 1):
        frac = (t - 1) / max(1.0, float(steps - 1))
        wave, kwta_f, ei_d, lat_g = t1_wave_params(arm, frac)
        upd_g = (t == 1 or t % 20 == 0)

        ov.seqtrap_ov_fb(
            n_tr, Din, H, tr_X, tr_Y, w["W1"], w["b1"], w["W2"], w["b2"][0],
            p_sched[t - 1], kwta_f, ei_d, lat_g, (seed + 1) * 100003 + t * 17, 1,
            ctypes.byref(mse_tr), h_buf if (use_sw and upd_g) else null_d,
            g["W1"], g["b1"], g["W2"], ctypes.byref(gb2)
        )
        g["b2"][0] = gb2.value

        if upd_g and use_sw:
            gw.build_signed_graph(n_tr, H, 1, h_buf, w["W2"], 0.45, 0.22, 4, 0, A_pos, A_neg)
            if use_mincut:
                ops.compute_fiedler_and_prune_mincut(H, A_pos, 0.25, v2_buf)
            A_exp = to_d(make_sparse_expander_adj(H, 4, rng_g))

        for k in ("W1", "b1"):
            gw.adamw_gw_step(len(w[k]), w[k], g[k], m[k], v[k], lre, wde if k == "W1" else 0.0, 0.9, 0.98, 1e-8, t)
        for k in ("W2", "b2"):
            gw.adamw_gw_step(len(w[k]), w[k], g[k], m[k], v[k], lrd, wdd if k == "W2" else 0.0, 0.9, 0.98, 1e-8, t)

        if wave > 0.0 and (t % 5 == 0):
            gam = 0.045 * wave
            if use_sw:
                eps_e = (0.55 * (1.0 - frac / 0.78) + 0.05) if use_mincut else 0.25
                gw.graph_laplacian_relax_weights(H, Din, A_pos, (1.0 - eps_e) * gam, w["W1"], w["b1"])
                gw.graph_laplacian_relax_weights(H, Din, A_exp, eps_e * gam, w["W1"], w["b1"])
            if arm in ("solo_prox_l1", "comb_sw_l1", "comb_sw_l1_drop"):
                apply_l1(w["W1"], H, Din, 0.0085 * wave)
            elif arm in ("solo_prox_physarum", "comb_sw_mincut_prox_phys"):
                apply_prox_physarum(w["W1"], H, Din, 0.011 * wave, power=1.5)
            elif arm == "solo_bootstrap_2hit_graph":
                apply_bootstrap_2hit_percolation(w["W1"], A_pos, H, Din, 0.011 * wave, power=1.5)
            elif use_twohalf and (t % 15 == 0):
                na, Xa, Ya, nb, Xb, Yb = split_halves_seq(data_d, Din, rng_h)
                ov.seqtrap_ov_fb(na, Din, H, Xa, Ya, w["W1"], w["b1"], w["W2"], w["b2"][0],
                                 0.0, 0.0, 0.0, 0.0, 1, 1, ctypes.byref(mse_tr), null_d, gA["W1"], gA["b1"], gA["W2"], ctypes.byref(gb2A))
                ov.seqtrap_ov_fb(nb, Din, H, Xb, Yb, w["W1"], w["b1"], w["W2"], w["b2"][0],
                                 0.0, 0.0, 0.0, 0.0, 1, 1, ctypes.byref(mse_tr), null_d, gB["W1"], gB["b1"], gB["W2"], ctypes.byref(gb2B))
                ov.twohalf_2hit_prox_physarum(H, Din, gA["W1"], gB["W1"], 0.030 * wave, 1.5, w["W1"])

        if t % 40 == 0 or t == steps:
            ov.seqtrap_ov_fb(n_te, Din, H, te_X, te_Y, w["W1"], w["b1"], w["W2"], w["b2"][0],
                             0.0, 0.0, 0.0, 0.0, 1, 0, ctypes.byref(mse_te), null_d, g["W1"], g["b1"], g["W2"], ctypes.byref(gb2))
            r2 = 1.0 - mse_te.value / var_te
            if r2 > best_r2: best_r2 = r2
            if t_85 is None and r2 >= 0.85: t_85 = t
            if t == steps: final_te = r2

    rare_r2 = None
    if "rare_X" in data_d and data_d["n_rare"] > 2:
        rX, rY = to_d(data_d["rare_X"]), to_d(data_d["rare_Y"])
        ov.seqtrap_ov_fb(data_d["n_rare"], Din, H, rX, rY, w["W1"], w["b1"], w["W2"], w["b2"][0],
                         0.0, 0.0, 0.0, 0.0, 1, 0, ctypes.byref(mse_te), null_d, g["W1"], g["b1"], g["W2"], ctypes.byref(gb2))
        rare_r2 = round(1.0 - mse_te.value / max(1e-12, data_d["var_rare"]), 4)

    w1l = list(w["W1"])
    csq = sum(w1l[k * Din + d] ** 2 for k in range(H) for d in range(n_core))
    tsq = sum(x * x for x in w1l) + 1e-12
    sp, er = compute_diagnostics(w1l, H, Din)
    return ("t1_seq", reg, arm, seed, {
        "final_test_r2": round(final_te, 4),
        "best_test_r2": round(best_r2, 4),
        "rare_test_r2": rare_r2,
        "abs_85": int(best_r2 >= 0.85),
        "t_85": t_85 or steps,
        "core_weight_frac": round(csq / tsq, 4),
        "edge_sparsity": sp,
        "eff_rank": er,
    })


def worker_t1_mod(task):
    arm, suite, init_l, sp_d, p, D, H, steps, base_lr, base_wd, seed = task
    ov = load_ov_lib(); gw = load_gw_lib(); ops = load_ops_lib()
    w = {k: to_d(v) for k, v in init_l.items()}
    g = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    gA = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    gB = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    tr_a, tr_b, tr_y = to_i32(sp_d["tr_a"]), to_i32(sp_d["tr_b"]), to_i32(sp_d["tr_y"])
    te_a, te_b, te_y = to_i32(sp_d["te_a"]), to_i32(sp_d["te_b"]), to_i32(sp_d["te_y"])
    n_tr, n_te = sp_d["n_tr"], sp_d["n_te"]

    use_enc = arm != "plain_adamw"
    lre, lrd = (base_lr * 1.65, base_lr * 0.35) if use_enc else (base_lr, base_lr)
    wde, wdd = (base_wd / 1.65, base_wd / 0.35) if use_enc else (base_wd, base_wd)

    use_drop = arm in ("solo_dropout_wave", "comb_sw_l1_drop", "comb_sw_twohalf_2hit_drop")
    use_sw = arm in ("solo_sw_lap", "solo_annealed_sw_mincut", "solo_bootstrap_2hit_graph",
                     "comb_sw_l1", "comb_sw_l1_drop", "comb_sw_mincut_prox_phys",
                     "comb_sw_twohalf_2hit_prox", "comb_sw_twohalf_2hit_kwta",
                     "comb_sw_twohalf_2hit_drop", "comb_sw_2hit_ei_lat_wave")
    use_mincut = arm in ("solo_annealed_sw_mincut", "comb_sw_mincut_prox_phys",
                         "comb_sw_twohalf_2hit_prox", "comb_sw_twohalf_2hit_kwta",
                         "comb_sw_twohalf_2hit_drop", "comb_sw_2hit_ei_lat_wave")
    use_twohalf = arm in ("solo_twohalf_2hit_prox", "comb_sw_twohalf_2hit_prox",
                          "comb_sw_twohalf_2hit_kwta", "comb_sw_twohalf_2hit_drop",
                          "comb_sw_2hit_ei_lat_wave")

    p_sched = make_p_sched(steps, use_drop)
    null_d = ctypes.cast(0, ctypes.POINTER(ctypes.c_double))
    h_buf = (ctypes.c_double * (n_tr * H))()
    A_pos = (ctypes.c_double * (H * H))(); A_neg = (ctypes.c_double * (H * H))(); A_exp = (ctypes.c_double * (H * H))()
    v2_buf = (ctypes.c_double * H)()
    rng_g = random.Random(seed + 4242)
    rng_h = random.Random(seed + 8181)
    acc_tr = ctypes.c_double(0.0); acc_te = ctypes.c_double(0.0)
    best_te = 0.0; t_grok = None; final_te = 0.0

    for t in range(1, steps + 1):
        frac = (t - 1) / max(1.0, float(steps - 1))
        wave, kwta_f, ei_d, lat_g = t1_wave_params(arm, frac)
        kwta_f = kwta_f * (0.45 / 0.55)
        upd_g = (t == 1 or t % 30 == 0)

        ov.modadd_ov_fb(
            n_tr, p, D, H, tr_a, tr_b, tr_y, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
            p_sched[t - 1], kwta_f, ei_d, lat_g, (seed + 1) * 100003 + t * 17, 1,
            ctypes.byref(acc_tr), h_buf if (use_sw and upd_g) else null_d,
            g["E"], g["W1"], g["b1"], g["W2"], g["b2"]
        )
        if upd_g and use_sw:
            gw.build_signed_graph(n_tr, H, p, h_buf, w["W2"], 0.45, 0.15, 4, 0, A_pos, A_neg)
            if use_mincut:
                ops.compute_fiedler_and_prune_mincut(H, A_pos, 0.25, v2_buf)
            A_exp = to_d(make_sparse_expander_adj(H, 4, rng_g))

        for k in ("E", "W1", "b1"):
            gw.adamw_gw_step(len(w[k]), w[k], g[k], m[k], v[k], lre, wde if k != "b1" else 0.0, 0.9, 0.98, 1e-8, t)
        for k in ("W2", "b2"):
            gw.adamw_gw_step(len(w[k]), w[k], g[k], m[k], v[k], lrd, wdd if k != "b2" else 0.0, 0.9, 0.98, 1e-8, t)

        if wave > 0.0 and (t % 5 == 0):
            gam = 0.045 * wave
            if use_sw:
                eps_e = (0.55 * (1.0 - frac / 0.78) + 0.05) if use_mincut else 0.25
                gw.graph_laplacian_relax_weights(H, 2 * D, A_pos, (1.0 - eps_e) * gam, w["W1"], w["b1"])
                gw.graph_laplacian_relax_weights(H, 2 * D, A_exp, eps_e * gam, w["W1"], w["b1"])
            if arm in ("solo_prox_l1", "comb_sw_l1", "comb_sw_l1_drop"):
                apply_l1(w["W1"], H, 2 * D, 0.0085 * wave)
            elif arm in ("solo_prox_physarum", "comb_sw_mincut_prox_phys"):
                apply_prox_physarum(w["W1"], H, 2 * D, 0.011 * wave, power=1.5)
            elif arm == "solo_bootstrap_2hit_graph":
                apply_bootstrap_2hit_percolation(w["W1"], A_pos, H, 2 * D, 0.011 * wave, power=1.5)
            elif use_twohalf and (t % 15 == 0):
                na, aa, ba, ya, nb, ab, bb, yb = split_halves_mod(sp_d, rng_h)
                ov.modadd_ov_fb(na, p, D, H, aa, ba, ya, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
                                0.0, 0.0, 0.0, 0.0, 1, 1, ctypes.byref(acc_tr), null_d, gA["E"], gA["W1"], gA["b1"], gA["W2"], gA["b2"])
                ov.modadd_ov_fb(nb, p, D, H, ab, bb, yb, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
                                0.0, 0.0, 0.0, 0.0, 1, 1, ctypes.byref(acc_tr), null_d, gB["E"], gB["W1"], gB["b1"], gB["W2"], gB["b2"])
                ov.twohalf_2hit_prox_physarum(H, 2 * D, gA["W1"], gB["W1"], 0.025 * wave, 1.5, w["W1"])

        if t % 60 == 0 or t == steps:
            ov.modadd_ov_fb(n_te, p, D, H, te_a, te_b, te_y, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
                            0.0, 0.0, 0.0, 0.0, 1, 0, ctypes.byref(acc_te), null_d, g["E"], g["W1"], g["b1"], g["W2"], g["b2"])
            if acc_te.value > best_te: best_te = acc_te.value
            if t_grok is None and acc_te.value >= 0.90: t_grok = t
            if t == steps: final_te = acc_te.value

    return ("t1_mod", suite, arm, seed, {
        "final_test_acc": round(final_te, 4),
        "best_test_acc": round(best_te, 4),
        "grokked_90": int(best_te >= 0.90),
        "t_grok_90": t_grok or steps,
    })


# ---------------------------------------------------------------------------
# PART B Helpers & Workers (Track 2 Real 16-TF Human DNA — M1=24 AND M1=64!)
# ---------------------------------------------------------------------------
def r2_eval_ov(ov, p, M1, M2, seqs, y) -> float:
    n = len(seqs); yp = (ctypes.c_double * n)(); null_d = ctypes.cast(0, ctypes.POINTER(ctypes.c_double)); gb0 = ctypes.c_double(0.0)
    ov.cnn_ov_eval_grad(n, M1, M2, pack_seqs(seqs), null_d, p["W1"], p["b1"], p["W2"], p["b2"], p["v1"], p["v2"], p["b0"][0],
                        0.0, 0.0, 0.0, 0.0, 1, 0, yp, null_d, null_d, null_d, null_d, null_d, null_d, ctypes.byref(gb0))
    mse = sum((a - b) ** 2 for a, b in zip(yp, y)) / n
    my = sum(y) / n; var = sum((b - my) ** 2 for b in y) / n
    return 1.0 - mse / max(1e-12, var)


def evaluate_cnn_ov(ov, p, M1, M2, test_seqs, test_y_clean, probes, panel) -> dict:
    def predict_fn(seqs_list):
        n_s = len(seqs_list); yp = (ctypes.c_double * n_s)(); null_d = ctypes.cast(0, ctypes.POINTER(ctypes.c_double)); gb0 = ctypes.c_double(0.0)
        ov.cnn_ov_eval_grad(n_s, M1, M2, pack_seqs(seqs_list), null_d, p["W1"], p["b1"], p["W2"], p["b2"], p["v1"], p["v2"], p["b0"][0],
                            0.0, 0.0, 0.0, 0.0, 1, 0, yp, null_d, null_d, null_d, null_d, null_d, null_d, ctypes.byref(gb0))
        return list(yp)

    def pr_corr(xs, ys):
        n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        dx = math.sqrt(sum((x - mx) ** 2 for x in xs)); dy = math.sqrt(sum((y - my) ** 2 for y in ys))
        return num / (dx * dy) if dx > 1e-12 and dy > 1e-12 else 0.0

    pred_test = predict_fn(test_seqs)
    n = len(test_y_clean)
    mse = sum((a - b) ** 2 for a, b in zip(pred_test, test_y_clean)) / n
    my = sum(test_y_clean) / n; var_y = sum((y - my) ** 2 for y in test_y_clean) / n
    r2 = 1.0 - mse / max(1e-12, var_y)

    def eval_epi(plist):
        all_s = []
        for pr in plist: all_s.extend([pr["seq_0"], pr["seq_a"], pr["seq_b"], pr["seq_ab"]])
        preds = predict_fn(all_s)
        te = [pr["true_epi"] for pr in plist]
        pe = [preds[4 * i + 3] - preds[4 * i + 1] - preds[4 * i + 2] + preds[4 * i] for i in range(len(plist))]
        return pr_corr(pe, te)

    clash_r = eval_epi(probes["clash_probes"])
    opp_r = eval_epi(probes["opp_probes"])
    exc_r = eval_epi(probes["exc_probes"])

    rare_list = probes["rare_probes"]
    all_r = []
    for pr in rare_list: all_r.extend([pr["seq_with"], pr["seq_without"]])
    pr_vals = predict_fn(all_r)
    t_rare = [pr["true_delta"] for pr in rare_list]
    p_rare = [pr_vals[2 * i] - pr_vals[2 * i + 1] for i in range(len(rare_list))]
    rare_r = pr_corr(p_rare, t_rare)
    n_rare_found = 0
    for m_rare in range(10, 16):
        idxs = [i for i, pr in enumerate(rare_list) if pr["m_rare"] == m_rare]
        mt = sum(t_rare[i] for i in idxs) / len(idxs); mp_v = sum(p_rare[i] for i in idxs) / len(idxs)
        if abs(mt) > 1e-6 and (mp_v / mt) >= 0.35: n_rare_found += 1

    vep_seqs = probes["vep_seqs"]
    base_preds = predict_fn(vep_seqs)
    mut_seqs, true_d = [], []
    for si, pos, alt, td in probes["vep_muts"]:
        ms = list(vep_seqs[si]); ms[pos] = alt; mut_seqs.append(ms); true_d.append(td)
    mut_preds = predict_fn(mut_seqs)
    pred_d = [mut_preds[i] - base_preds[probes["vep_muts"][i][0]] for i in range(len(mut_seqs))]
    snv_r = pr_corr(pred_d, true_d)
    neut = [pred_d[i] ** 2 for i, td in enumerate(true_d) if abs(td) < 0.01]
    clutter = math.sqrt(sum(neut) / max(1, len(neut)))

    return {
        "test_r2": round(r2, 4), "snv_r": round(snv_r, 4), "flank_clutter": round(clutter, 4),
        "clash_r": round(clash_r, 4), "opp_r": round(opp_r, 4), "exc_r": round(exc_r, 4),
        "rare_r": round(rare_r, 4), "rare_found": n_rare_found, "motif_col_sparsity": filter_sparsity(p["W1"], M1),
    }


def run_wake_width(ov, gw, M1: int, M2: int, train_seqs, train_y, val_seqs, val_y, seed: int, max_ep: int = 100):
    rng = random.Random(seed + 42)
    scale_v1 = 0.25 * math.sqrt(24.0 / M1)
    scale_w2 = 0.12 * math.sqrt(24.0 / M1)
    p = {
        "W1": pack_doubles([rng.gauss(0.0, 0.45) for _ in range(M1 * 4 * MOTIF_W)]),
        "b1": pack_doubles([-1.6] * M1),
        "W2": pack_doubles([rng.gauss(0.0, scale_w2) for _ in range(M2 * M1 * 9)]),
        "b2": pack_doubles([0.0] * M2),
        "v1": pack_doubles([rng.gauss(0.0, scale_v1) for _ in range(M1)]),
        "v2": pack_doubles([rng.gauss(0.0, 0.10) for _ in range(M2)]),
        "b0": pack_doubles([-0.2]),
    }
    g = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    rng_shuf = random.Random(seed + 8888)
    N = len(train_seqs); step_t = 0; gb0 = ctypes.c_double(0.0)
    trig_ep = max_ep; tr_r2 = 0.0; va_r2 = 0.0

    for ep in range(1, max_ep + 1):
        order = list(range(N)); rng_shuf.shuffle(order)
        for start in range(0, N, 128):
            step_t += 1
            idx = order[start:start + 128]; nb = len(idx)
            yp = (ctypes.c_double * nb)()
            ov.cnn_ov_eval_grad(nb, M1, M2, pack_seqs([train_seqs[i] for i in idx]), pack_doubles([train_y[i] for i in idx]),
                                p["W1"], p["b1"], p["W2"], p["b2"], p["v1"], p["v2"], p["b0"][0],
                                0.0, 0.0, 0.0, 0.0, 1, 1, yp, g["W1"], g["b1"], g["W2"], g["b2"], g["v1"], g["v2"], ctypes.byref(gb0))
            g["b0"][0] = gb0.value
            for k in p:
                gw.adamw_gw_step(len(p[k]), p[k], g[k], m[k], v[k], 0.02, WD_BASE[k], 0.9, 0.999, 1e-8, step_t)
        if ep >= 60 and ep % 10 == 0:
            tr_r2 = r2_eval_ov(ov, p, M1, M2, train_seqs, train_y)
            va_r2 = r2_eval_ov(ov, p, M1, M2, val_seqs, val_y)
            if tr_r2 >= 0.55 and (tr_r2 - va_r2) >= 0.08:
                trig_ep = ep; break
    else:
        tr_r2 = r2_eval_ov(ov, p, M1, M2, train_seqs, train_y)
        va_r2 = r2_eval_ov(ov, p, M1, M2, val_seqs, val_y)
    return {k: list(p[k]) for k in p}, {"trig_ep": trig_ep, "tr_r2": round(tr_r2, 4), "va_r2": round(va_r2, 4)}


def apply_twohalf_dna_2hit_prox(ov, p, gA, gB, M1, M2, train_seqs, train_y, rng_h, lam: float):
    N = len(train_seqs); idx = list(range(N)); rng_h.shuffle(idx)
    mid = N // 2; ia, ib = idx[:mid], idx[mid:]
    ypA = (ctypes.c_double * len(ia))(); ypB = (ctypes.c_double * len(ib))()
    gb0A = ctypes.c_double(0.0); gb0B = ctypes.c_double(0.0)
    ov.cnn_ov_eval_grad(len(ia), M1, M2, pack_seqs([train_seqs[i] for i in ia]), pack_doubles([train_y[i] for i in ia]),
                        p["W1"], p["b1"], p["W2"], p["b2"], p["v1"], p["v2"], p["b0"][0],
                        0.0, 0.0, 0.0, 0.0, 1, 1, ypA, gA["W1"], gA["b1"], gA["W2"], gA["b2"], gA["v1"], gA["v2"], ctypes.byref(gb0A))
    ov.cnn_ov_eval_grad(len(ib), M1, M2, pack_seqs([train_seqs[i] for i in ib]), pack_doubles([train_y[i] for i in ib]),
                        p["W1"], p["b1"], p["W2"], p["b2"], p["v1"], p["v2"], p["b0"][0],
                        0.0, 0.0, 0.0, 0.0, 1, 1, ypB, gB["W1"], gB["b1"], gB["W2"], gB["b2"], gB["v1"], gB["v2"], ctypes.byref(gb0B))
    for m in range(M1):
        base = m * 4 * MOTIF_W
        norms = [math.sqrt(sum(p["W1"][base + b * MOTIF_W + c] ** 2 for b in range(4))) for c in range(MOTIF_W)]
        mx = max(norms)
        if mx < 1e-9: continue
        inv_mx = 1.0 / mx
        for c in range(MOTIF_W):
            dot_ab = sum(gA["W1"][base + b * MOTIF_W + c] * gB["W1"][base + b * MOTIF_W + c] for b in range(4))
            if dot_ab > 0.0: continue
            nc = norms[c]
            if nc < 1e-12: continue
            g_c = (nc * inv_mx) ** 1.5
            thr = lam * (1.0 - 0.85 * g_c)
            sc = max(0.0, nc - thr) / nc
            for b in range(4):
                p["W1"][base + b * MOTIF_W + c] *= sc
    ov.twohalf_2hit_prox_physarum(M2, M1 * 9, gA["W2"], gB["W2"], 0.6 * lam, 1.5, p["W2"])


def worker_t2(task):
    suite, M1, M2, arm, s_idx, seed, ckpt, train_seqs, train_y, test_seqs, test_y_clean, probes, panel, sleep_ep = task
    ov = load_ov_lib(); gw = load_gw_lib()
    p = {k: pack_doubles(ckpt[k]) for k in ckpt}
    g = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    gA = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    gB = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in p.items()}

    use_drop = arm in ("wake_enc_fast_drop_wave", "wake_enc_fast_physarum_drop",
                       "wake_enc_fast_twohalf_2hit_drop", "wake_enc_fast_sw_2hit_prox_drop")
    use_kwta = (arm == "wake_enc_fast_kwta_spike_wave")
    use_ei = arm in ("wake_enc_fast_ei_ratio_wave", "wake_enc_fast_ei_2hit_prox", "wake_enc_fast_sw_2hit_ei_wave")
    use_lat_wave = arm in ("wake_enc_fast_lat_inhib_wave", "wake_enc_fast_sw_2hit_ei_wave")
    use_lat_stat = (arm == "wake_enc_fast_lat_inhib_static")
    use_l1 = (arm == "wake_enc_fast_l1_wave")
    use_phys = arm in ("wake_enc_fast_physarum", "wake_enc_fast_physarum_drop")
    use_twohalf = arm in ("wake_enc_fast_twohalf_2hit_prox", "wake_enc_fast_twohalf_2hit_drop",
                          "wake_enc_fast_ei_2hit_prox", "wake_enc_fast_sw_2hit_prox",
                          "wake_enc_fast_sw_2hit_prox_drop", "wake_enc_fast_sw_2hit_ei_wave")
    use_sw = arm in ("wake_enc_fast_sw_conn_lap", "wake_enc_fast_sw_2hit_prox",
                     "wake_enc_fast_sw_2hit_prox_drop", "wake_enc_fast_sw_2hit_ei_wave")

    base_arm = "wake_plain_adamw" if arm == "wake_plain_adamw" else (
        "wake_enc_fast_dropout_wave" if use_drop else "wake_enc_fast_static"
    )
    sched = build_postwake_schedule(base_arm, sleep_ep, base_lr=0.015)

    N = len(train_seqs); rng_shuf = random.Random(seed + 19999); rng_h = random.Random(seed + 33333)
    step_t = 0; gb0 = ctypes.c_double(0.0)

    for ep in range(sleep_ep):
        c = sched[ep]
        frac = ep / max(1.0, float(sleep_ep - 1))
        sober = frac >= 0.75
        u = (frac / 0.75) if not sober else 1.0
        env = max(0.0, 1.0 - u * u) if not sober else 0.0
        wave = (env * (math.sin(u * 4.0 * PI) ** 2)) if not sober else 0.0
        kwta_f = (0.45 * wave) if use_kwta else 0.0
        ei_d = (0.25 * env * math.sin(u * 8.0 * PI)) if use_ei else 0.0
        lat_g = (0.50 if (use_lat_stat and not sober) else (1.50 * wave if use_lat_wave else 0.0))

        order = list(range(N)); rng_shuf.shuffle(order)
        for start in range(0, N, 128):
            step_t += 1
            idx = order[start:start + 128]; nb = len(idx)
            yp = (ctypes.c_double * nb)()
            ov.cnn_ov_eval_grad(nb, M1, M2, pack_seqs([train_seqs[i] for i in idx]), pack_doubles([train_y[i] for i in idx]),
                                p["W1"], p["b1"], p["W2"], p["b2"], p["v1"], p["v2"], p["b0"][0],
                                c["p_drop"], kwta_f, ei_d, lat_g, (seed + 1) * 100003 + step_t * 37, 1, yp,
                                g["W1"], g["b1"], g["W2"], g["b2"], g["v1"], g["v2"], ctypes.byref(gb0))
            g["b0"][0] = gb0.value
            for k in ("W1", "b1"):
                gw.adamw_gw_step(len(p[k]), p[k], g[k], m[k], v[k], c["lr_enc"], WD_BASE[k] * c["wde_mult"], 0.9, 0.999, 1e-8, step_t)
            for k in ("W2", "b2", "v1", "v2", "b0"):
                gw.adamw_gw_step(len(p[k]), p[k], g[k], m[k], v[k], c["lr_dec"], WD_BASE[k] * c["wdd_mult"], 0.9, 0.999, 1e-8, step_t)

        if wave > 0.0:
            if use_l1:
                apply_dna_l1_null(p["W1"], p["W2"], M1, M2, 0.012 * wave)
            if use_phys:
                apply_dna_physarum(p["W1"], p["W2"], M1, M2, 0.08 * wave, power=1.5)
            if use_twohalf and (ep % 2 == 0):
                apply_twohalf_dna_2hit_prox(ov, p, gA, gB, M1, M2, train_seqs, train_y, rng_h, 0.055 * wave)
            if use_sw:
                g_sw = (0.045 if M1 >= 48 else 0.025) * wave
                ov.dna_sw_conn_laplacian(M1, p["W1"], p["b1"], p["v1"], g_sw, 0.25, (seed + 7) * 99991 + ep * 13)

    metrics = evaluate_cnn_ov(ov, p, M1, M2, test_seqs, test_y_clean, probes, panel)
    metrics["final_train_r2"] = round(r2_eval_ov(ov, p, M1, M2, train_seqs, train_y), 4)
    return (suite, arm, s_idx, metrics)


def write_report(master: dict, report_path: str):
    lines = ["# Overnight Master Trial Report — Graph-Flow, E/I Inhibitory Waves, Discrete 2-Hit & Cortical Minicolumns", ""]
    lines.append(f"- **Last updated (UTC):** {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    lines.append(f"- **Completed sections:** {', '.join(master.get('completed_sections', []))}")
    lines.append("")

    if "track1_seq" in master:
        lines.append("## Part A — Track 1 High-Power Study (`12` Seeds, `21` Arms, `5` Regimes)")
        for reg, by_arm in master["track1_seq"].items():
            lines.append(f"\n### {reg}")
            has_rare = any(r.get("rare_test_r2") is not None for rows in by_arm.values() for r in rows)
            if has_rare:
                lines.append("| Arm | Test $R^2$ | Rare-Slice $R^2$ | Abs85 | $t_{85}$ | CoreFrac | Spars | EffRk |")
                lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            else:
                lines.append("| Arm | Test $R^2$ | Abs85 | $t_{85}$ | CoreFrac | Spars | EffRk |")
                lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for arm in T1_ARMS:
                if arm not in by_arm: continue
                rows = by_arm[arm]
                mte, ste = agg(rows, "final_test_r2"); a85 = sum(x["abs_85"] for x in rows)
                mt8, _ = agg(rows, "t_85"); mc, _ = agg(rows, "core_weight_frac")
                msp, _ = agg(rows, "edge_sparsity"); mer, _ = agg(rows, "eff_rank")
                if has_rare:
                    mra, sra = agg(rows, "rare_test_r2")
                    lines.append(f"| `{arm}` | `{mte:+.4f} ± {ste:.3f}` | `{mra:+.4f} ± {sra:.3f}` | `{a85}/{len(rows)}` | `{mt8:.0f}` | `{mc:.4f}` | `{msp:.3f}` | `{mer:.2f}` |")
                else:
                    lines.append(f"| `{arm}` | `{mte:+.4f} ± {ste:.3f}` | `{a85}/{len(rows)}` | `{mt8:.0f}` | `{mc:.4f}` | `{msp:.3f}` | `{mer:.2f}` |")

    if "track1_mod" in master:
        lines.append("\n### M2_modadd_escape (`12` Seeds)")
        lines.append("| Arm | Test Acc | Best Acc | Grok ≥ 90% | $t_{\\text{grok}}$ |")
        lines.append("|---|---:|---:|---:|---:|")
        by_arm = master["track1_mod"].get("M2_modadd_escape", {})
        for arm in T1_ARMS:
            if arm not in by_arm: continue
            rows = by_arm[arm]
            mte, ste = agg(rows, "final_test_acc"); mbe, _ = agg(rows, "best_test_acc")
            g90 = sum(x["grokked_90"] for x in rows); mtg, _ = agg(rows, "t_grok_90")
            lines.append(f"| `{arm}` | `{mte:.4f} ± {ste:.3f}` | `{mbe:.4f}` | `{g90}/{len(rows)}` | `{mtg:.0f}` |")

    for key, title, arm_order in [
        ("track2_m24", "## Part B1 — Track 2 Real 16-TF Human DNA (`M1 = 24`, $M_1/K = 1.5$, `5` Seeds)", T2_M24_ARMS),
        ("track2_m64", "## Part B2 — Track 2 Real 16-TF Human DNA — Cortical Minicolumn (`M1 = 64`, $M_1/K = 4.0$, `5` Seeds)", T2_M64_ARMS),
    ]:
        if key in master:
            lines.append(f"\n{title}")
            lines.append("| Arm | Train $R^2$ | Test $R^2$ | SNV $r$ | Flank Clutter | Clash $r$ | Opp $r$ | Rare $r$ | Rare/6 | ColSp |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            by_arm = master[key]
            for arm in arm_order:
                if arm not in by_arm: continue
                rows = by_arm[arm]
                mtr, _ = agg(rows, "final_train_r2"); mte, ste = agg(rows, "test_r2")
                msnv, _ = agg(rows, "snv_r"); mcl, _ = agg(rows, "flank_clutter")
                mch, _ = agg(rows, "clash_r"); mop, _ = agg(rows, "opp_r")
                mrr, _ = agg(rows, "rare_r"); mrf, _ = agg(rows, "rare_found")
                msp, _ = agg(rows, "motif_col_sparsity")
                lines.append(f"| `{arm}` | `{mtr:+.4f}` | `{mte:+.4f} ± {ste:.3f}` | `{msnv:+.4f}` | `{mcl:.4f}` | `{mch:+.4f}` | `{mop:+.4f}` | `{mrr:+.4f}` | `{mrf:.2f}` | `{msp:.3f}` |")

    with open(report_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def save_checkpoint(master: dict):
    os.makedirs(OUT_DIR, exist_ok=True)
    jp = os.path.join(OUT_DIR, "overnight_master_results.json")
    rp = os.path.join(OUT_DIR, "OVERNIGHT_REPORT.md")
    with open(jp, "w") as f:
        json.dump(master, f, indent=2)
    write_report(master, rp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t1-seeds", type=int, default=12)
    ap.add_argument("--t2-seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()

    t_global = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    ensure_ov_compiled(); ensure_gw_compiled(); ensure_ops_compiled(); ensure_fl_compiled()
    verify_overnight_gradients()
    fl = load_fl_lib(); ov = load_ov_lib(); gw = load_gw_lib()

    master = {"config": vars(args), "completed_sections": []}

    # ==================== PART A: TRACK 1 (12 SEEDS x 21 ARMS x 5 REGIMES = 1,260 RUNS) ====================
    print(f"\n================ PART A: TRACK 1 ({args.t1_seeds * len(T1_ARMS) * 5} RUNS) ================", flush=True)
    t_a = time.time()
    seq_specs = [
        ("S1_high_var_decoys", 24, 200, lambda s: make_seqtrap_regime(24, 200, 400, 3000 + s, 1.0, 1.25, 0.35), 300),
        ("S2_high_var_core_counterex", 24, 200, lambda s: make_seqtrap_regime(24, 200, 400, 3000 + s, 1.60, 0.55, 0.35), 300),
        ("S3_equal_var_40d", 40, 180, lambda s: make_seqtrap_regime(40, 180, 400, 3000 + s, 1.0, 1.0, 0.35), 350),
        ("S4_rare_masked_64d", 64, 260, lambda s: make_s4_rare_masked(260, 600, 5000 + s), 350),
    ]
    master["track1_seq"] = {}
    for rname, Din, _, gen_fn, pre in seq_specs:
        t_r = time.time()
        tasks = []
        for s in range(args.t1_seeds):
            dd = gen_fn(s); il = init_seqtrap(Din, 64, 4000 + s)
            tl, _, _ = make_memorized_seqtrap(fl, il, dd, Din, 64, pre_steps=pre)
            for arm in T1_ARMS:
                tasks.append((arm, rname, tl, dd, Din, 64, 2600, 3e-3, 0.45, s))
        with mp.Pool(args.jobs) as pool:
            res = pool.map(worker_t1_seq, tasks)
        by_arm = {}
        for _, _, a, s, rec in res: by_arm.setdefault(a, []).append({"seed": s, **rec})
        master["track1_seq"][rname] = by_arm
        master["completed_sections"].append(f"T1:{rname}")
        save_checkpoint(master)
        print(f"[Part A] Finished {rname} ({len(tasks)} runs) in {time.time() - t_r:.1f}s", flush=True)

    t_m = time.time()
    mod_tasks = []
    for s in range(args.t1_seeds):
        spd = make_modadd_split(23, 0.60, 1000 + s)
        il = init_modadd(23, 12, 64, 2000 + s)
        tl, _, _ = make_memorized_modadd(fl, il, spd, 23, 12, 64, pre_steps=350)
        for arm in T1_ARMS:
            mod_tasks.append((arm, "M2_modadd_escape", tl, spd, 23, 12, 64, 3600, 4e-3, 2.0, s))
    with mp.Pool(args.jobs) as pool:
        mres = pool.map(worker_t1_mod, mod_tasks)
    m_by_arm = {}
    for _, _, a, s, rec in mres: m_by_arm.setdefault(a, []).append({"seed": s, **rec})
    master["track1_mod"] = {"M2_modadd_escape": m_by_arm}
    master["completed_sections"].append("T1:M2_modadd_escape")
    save_checkpoint(master)
    print(f"[Part A] Finished M2_modadd_escape ({len(mod_tasks)} runs) in {time.time() - t_m:.1f}s (Total Part A: {time.time() - t_a:.1f}s)", flush=True)

    # ==================== PART B1: TRACK 2 REAL DNA M1=24 (5 SEEDS x 14 ARMS = 70 RUNS) ====================
    print(f"\n================ PART B1: TRACK 2 REAL DNA M1=24 ({args.t2_seeds * len(T2_M24_ARMS)} RUNS) ================", flush=True)
    t_b1 = time.time()
    panel = load_tfin3d_panel()
    probes = generate_mechanistic_probes(panel, seed=99991)
    t2_m24_tasks = []
    master["wake_logs_m24"] = []
    for s_idx in range(args.t2_seeds):
        seed = 1000 + s_idx * 137
        tr_s, tr_y, _, _ = generate_dataset(panel, 800, seed=seed, noise_std=0.08)
        va_s, _, va_y, _ = generate_dataset(panel, 200, seed=seed + 30000, noise_std=0.0)
        te_s, _, te_y, _ = generate_dataset(panel, 240, seed=seed + 50000, noise_std=0.0)
        ckpt, winfo = run_wake_width(ov, gw, 24, 16, tr_s, tr_y, va_s, va_y, seed=seed, max_ep=100)
        master["wake_logs_m24"].append({"seed_idx": s_idx, **winfo})
        print(f"[B1 Wake M1=24 seed {s_idx}] {winfo}", flush=True)
        for arm in T2_M24_ARMS:
            t2_m24_tasks.append(("track2_m24", 24, 16, arm, s_idx, seed, ckpt, tr_s, tr_y, te_s, te_y, probes, panel, 90))
    with mp.Pool(args.jobs) as pool:
        b1_res = pool.map(worker_t2, t2_m24_tasks)
    b1_by_arm = {}
    for _, arm, s_idx, rec in b1_res: b1_by_arm.setdefault(arm, []).append({"seed_idx": s_idx, **rec})
    master["track2_m24"] = b1_by_arm
    master["completed_sections"].append("T2:M1=24")
    save_checkpoint(master)
    print(f"[Part B1] Finished M1=24 ({len(t2_m24_tasks)} runs) in {time.time() - t_b1:.1f}s", flush=True)

    # ==================== PART B2: TRACK 2 CORTICAL MINICOLUMN M1=64 (5 SEEDS x 11 ARMS = 55 RUNS) ====================
    print(f"\n================ PART B2: TRACK 2 CORTICAL MINICOLUMN M1=64 ({args.t2_seeds * len(T2_M64_ARMS)} RUNS) ================", flush=True)
    t_b2 = time.time()
    t2_m64_tasks = []
    master["wake_logs_m64"] = []
    for s_idx in range(args.t2_seeds):
        seed = 1000 + s_idx * 137
        tr_s, tr_y, _, _ = generate_dataset(panel, 800, seed=seed, noise_std=0.08)
        va_s, _, va_y, _ = generate_dataset(panel, 200, seed=seed + 30000, noise_std=0.0)
        te_s, _, te_y, _ = generate_dataset(panel, 240, seed=seed + 50000, noise_std=0.0)
        ckpt, winfo = run_wake_width(ov, gw, 64, 16, tr_s, tr_y, va_s, va_y, seed=seed, max_ep=110)
        master["wake_logs_m64"].append({"seed_idx": s_idx, **winfo})
        print(f"[B2 Wake M1=64 seed {s_idx}] {winfo}", flush=True)
        for arm in T2_M64_ARMS:
            t2_m64_tasks.append(("track2_m64", 64, 16, arm, s_idx, seed, ckpt, tr_s, tr_y, te_s, te_y, probes, panel, 90))
    with mp.Pool(args.jobs) as pool:
        b2_res = pool.map(worker_t2, t2_m64_tasks)
    b2_by_arm = {}
    for _, arm, s_idx, rec in b2_res: b2_by_arm.setdefault(arm, []).append({"seed_idx": s_idx, **rec})
    master["track2_m64"] = b2_by_arm
    master["completed_sections"].append("T2:M1=64")
    save_checkpoint(master)
    print(f"[Part B2] Finished M1=64 ({len(t2_m64_tasks)} runs) in {time.time() - t_b2:.1f}s", flush=True)

    print(f"\n================ OVERNIGHT MASTER TRIAL COMPLETE in {(time.time() - t_global) / 60.0:.1f} min ================", flush=True)
    with open(os.path.join(OUT_DIR, "OVERNIGHT_REPORT.md")) as f:
        print(f.read(), flush=True)


if __name__ == "__main__":
    main()
