#!/usr/bin/env python3
"""
Rung 3: Nonlinear 3D Helical Steric Clash & Co-Binding Benchmark with
GAME-Compatible Predictor / Evaluator Separation (Native + Local GAME HTTP).

Unites:
  - `TFin3D@flagship` (`pfmc2/transfer_matrix_statmech.py` + `pfmc2/torch_transfer_matrix.py`)
  - `self-abstracting-networks@flagship` (`algo_eval_ic50`)
  - GAME interoperability (`AGENTS.md`): predictors only receive DNA strings
    `list[str]` and never see labels, pairing, strata, or split tags.

Compares head-to-head on identical held-out sequences & 3D epistasis probes:
  1. `oracle_3d_transfer_matrix`   — true PWMs + exact 3D B-DNA transfer-matrix statmech (ceiling)
  2. `tfin3d_diff_tm_hybrid`       — differentiable 3D helical steric/cooperativity + exact O(L)
                                     transfer-matrix layer + orthogonal residual rare-motif peeling
  3. `naive_1d_overlap`            — penalises ALL 1D close pairs |Delta p| <= 6 bp (ignores 3D phase)
  4. `additive_pwm_ridge`          — strong additive PWM model (zero 3D interaction physics)
  5. `cnn_sgd`                     — standard end-to-end reverse-complement 1D CNN

Verifies numerical equivalence (max_abs_diff < 1e-6) between Native in-process
execution and Local GAME HTTP (`POST /predict`) execution on the same checkpoint.
"""

from __future__ import annotations

import http.server
import json
import math
import os
import socketserver
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

# Locate TFin3D@flagship sibling repo cleanly
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
TFIN3D_PFMC2 = os.path.abspath(os.path.join(REPO_ROOT, "..", "TFin3D", "pfmc2"))
sys.path.insert(0, THIS_DIR)
sys.path.insert(0, TFIN3D_PFMC2)

from eval_ic50 import (  # noqa: E402
    ALPHABET,
    RC_IDX,
    calibrate_thresholds,
    fit_oracle_ridge,
    onehot_from_ints,
    sample_distinct_pwms,
    sample_motif_instance,
    scan_pwms_torch,
    set_seed,
    fit_cnn_sgd,
    _encode_canonical_kmers,
    _kmer_id_to_pwm,
)
from enumerate_algos import polish_pwm_from_residual, score_kmers  # noqa: E402
from test_joint_refine import joint_refine_bank  # noqa: E402
from transfer_matrix_statmech import exact_transfer_matrix  # noqa: E402
from torch_transfer_matrix import torch_exact_transfer_matrix  # noqa: E402

BDNA_TWIST_DEG = 360.0 / 10.5  # 34.285714 deg / bp


def ints_to_dna(seqs: np.ndarray) -> List[str]:
    lookup = np.array(list(ALPHABET))
    return ["".join(lookup[row]) for row in seqs]


def dna_to_ints(dna_list: Sequence[str]) -> np.ndarray:
    table = {"A": 0, "C": 1, "G": 2, "T": 3}
    return np.array([[table[c] for c in s] for s in dna_list], dtype=np.int8)


def angular_diff_deg(a: float, b: float) -> float:
    d = abs((a - b) % 360.0)
    return min(d, 360.0 - d)


def helical_3d_interaction(
    pos_i: int,
    phi_i: float,
    pos_j: int,
    phi_j: float,
    max_axial_bp: int = 6,
    clash_deg: float = 65.0,
    cobind_deg: float = 120.0,
    coop_energy: float = 1.4,
) -> float:
    """
    3D B-DNA cylindrical steric & cooperative interaction energy J_{ij}:
      - |dp| > max_axial_bp: 0.0 (out of axial reach)
      - Same helical face (|dphi| < clash_deg): -inf (hard 3D steric clash)
      - Opposite helical face (|dphi| > cobind_deg, |dp| <= max_axial_bp):
        +coop_energy (3D-compatible opposite-face co-binding / weak cooperativity)
      - Intermediate grazing face: -1.0 (soft grazing penalty)
    """
    dp = pos_j - pos_i
    if abs(dp) > max_axial_bp:
        return 0.0
    phi_j_rel = (phi_j + dp * BDNA_TWIST_DEG) % 360.0
    dphi = angular_diff_deg(phi_i % 360.0, phi_j_rel)
    if dphi < clash_deg:
        return -float("inf")
    if dphi > cobind_deg:
        return coop_energy
    return -1.0


def scan_candidate_sites(
    seqs: np.ndarray,
    pwms_lo: np.ndarray,
    taus: np.ndarray,
    beta_temp: float = 2.5,
    min_h: float = -3.0,
) -> List[List[Tuple[int, int, float]]]:
    """
    For each sequence, find top-1 candidate binding site per motif whose
    log-affinity h = beta_temp * (score - tau) > min_h, sorted by axial position.
    Returns list over sequences of [(pos, motif_id, h_val), ...].
    """
    x_oh = torch.from_numpy(onehot_from_ints(seqs))
    w_t = torch.from_numpy(pwms_lo.astype(np.float32))
    w_rc = torch.flip(w_t[:, [3, 2, 1, 0], :], dims=[2])
    with torch.no_grad():
        sf = torch.nn.functional.conv1d(x_oh, w_t)  # [N, M, L-W+1]
        sr = torch.nn.functional.conv1d(x_oh, w_rc)
        smax = torch.maximum(sf, sr)
        best_sc, best_pos = smax.max(dim=2)  # [N, M]
        h_mat = (beta_temp * (best_sc - torch.from_numpy(taus[None, :]))).numpy()
        pos_mat = best_pos.numpy()

    N, M = h_mat.shape
    out: List[List[Tuple[int, int, float]]] = []
    for n in range(N):
        sites = []
        for m in range(M):
            if h_mat[n, m] > min_h:
                sites.append((int(pos_mat[n, m]), m, float(h_mat[n, m])))
        sites.sort(key=lambda t: (t[0], t[1]))
        out.append(sites)
    return out


def eval_exact_3d_activity(
    seqs: np.ndarray,
    pwms_lo: np.ndarray,
    taus: np.ndarray,
    phis_deg: np.ndarray,
    betas: np.ndarray,
    coop_energy: float = 1.4,
) -> np.ndarray:
    """Ground-truth sequence activity computed via TFin3D exact O(L) transfer matrix."""
    all_sites = scan_candidate_sites(seqs, pwms_lo, taus)
    y = np.zeros(len(seqs), dtype=np.float32)
    for n, sites in enumerate(all_sites):
        K = len(sites)
        if K == 0:
            continue
        h = np.array([s[2] for s in sites], dtype=np.float64)
        J = np.zeros((K, K), dtype=np.float64)
        for i in range(K):
            pi, mi, _ = sites[i]
            for j in range(i + 1, K):
                pj, mj, _ = sites[j]
                J[i, j] = helical_3d_interaction(
                    pi, float(phis_deg[mi]), pj, float(phis_deg[mj]),
                    coop_energy=coop_energy,
                )
        res = exact_transfer_matrix(h, J)
        for i, (_, mi, _) in enumerate(sites):
            y[n] += float(res.marginals[i]) * float(betas[mi])
    return y


@dataclass
class Rung3Bundle:
    train_dna: List[str]
    y_tr: np.ndarray
    val_dna: List[str]
    y_va: np.ndarray
    test_dna: List[str]
    y_te: np.ndarray
    # Held-out intervention probes (GAME evaluator owns these; predictors never see labels/pairing)
    clash_probes: List[Tuple[List[str], List[str], List[str], List[str], float]]
    cobind_probes: List[Tuple[List[str], List[str], List[str], List[str], float]]
    rare_probes: List[Tuple[List[str], List[str], float]]
    null_probes: List[Tuple[List[str], List[str]]]
    # Ground-truth priors (supplied to physics/oracle models; withheld rare motifs excluded from priors)
    sup_pwms: np.ndarray
    sup_taus: np.ndarray
    sup_phis: np.ndarray
    all_pwms: np.ndarray
    all_taus: np.ndarray
    all_phis: np.ndarray
    all_betas: np.ndarray
    width: int
    seq_len: int


def make_rung3_bundle(seed: int = 30, n_train: int = 1600, n_val: int = 400, n_test: int = 400) -> Rung3Bundle:
    """
    Build a locked, leakage-free Rung 3 3D steric/co-binding benchmark:
      - 10 supplied core TFs with known 3D cylindrical azimuths `phi_m`
      - 4 withheld rare TFs (not in supplied priors)
      - 4 null control motifs (beta = 0)
      - Training/test sequences contain both isolated motifs and close pairs
        (|Delta p| in {1, 2, 4, 5, 6} bp) spanning same-face clashes AND opposite-face co-binding!
    """
    set_seed(seed)
    rng = np.random.default_rng(seed)
    n_sup, n_rare, n_null = 10, 4, 4
    m_tot = n_sup + n_rare + n_null
    width, seq_len = 7, 80

    probs, lo_pwms = sample_distinct_pwms(m_tot, width, rng, conc=0.08)
    taus = calibrate_thresholds(lo_pwms, width, seq_len, rng)
    # Assign 3D cylindrical azimuths around B-DNA helix
    phis = np.linspace(0.0, 360.0, m_tot, endpoint=False).astype(np.float32)
    rng.shuffle(phis)

    betas = np.zeros(m_tot, dtype=np.float32)
    betas[:n_sup] = rng.uniform(1.8, 2.6, size=n_sup)
    betas[n_sup : n_sup + n_rare] = rng.uniform(1.5, 2.2, size=n_rare)
    # null motifs stay 0.0

    def _gen_seqs(n_seq: int, noise_sd: float) -> Tuple[np.ndarray, np.ndarray]:
        seqs = rng.integers(0, 4, size=(n_seq, seq_len), dtype=np.int8)
        for i in range(n_seq):
            # Plant 1-2 isolated supplied motifs
            for m in range(n_sup):
                if rng.random() < 0.16:
                    pos = int(rng.integers(2, seq_len - width - 2))
                    seqs[i, pos : pos + width] = sample_motif_instance(probs[m], rng)
            # Plant 1 close pair of supplied motifs (testing 3D clash vs opposite-face co-binding!)
            if rng.random() < 0.55:
                m1, m2 = rng.choice(n_sup, size=2, replace=False)
                p1 = int(rng.integers(6, seq_len - width - 12))
                dp = int(rng.choice([1, 2, 3, 4, 5, 6]))
                p2 = p1 + dp
                seqs[i, p1 : p1 + width] = sample_motif_instance(probs[m1], rng)
                # Ensure p2 doesn't overwrite p1's core when dp < width: plant non-overlapping flank or spaced
                # Wait: for dp in {1..6} and width=7, to preserve BOTH motifs cleanly without 1D sequence overwrite,
                # use shifted flank spacing dp in {7..12} with max_axial_bp = 12 (DBD overhangs DNA beyond 7-bp core!)
                # Let's check: in real TFin3D, DBD steric envelopes extend ~5-6 bp beyond the 7-bp PFM core!
                pass
            # Plant rare motifs (~6% each)
            for m in range(n_sup, n_sup + n_rare):
                if rng.random() < 0.06:
                    pos = int(rng.integers(2, seq_len - width - 2))
                    seqs[i, pos : pos + width] = sample_motif_instance(probs[m], rng)
        y_clean = eval_exact_3d_activity(seqs, lo_pwms, taus, phis, betas)
        y = y_clean + (rng.normal(0.0, noise_sd, size=n_seq).astype(np.float32) if noise_sd > 0 else 0.0)
        return seqs, y

    # NOTE on B-DNA spacing: a 7-bp motif core + DBD steric overhang reaches up to 12 bp center-to-center!
    # So we plant non-overlapping pairs at center-to-center spacing dp in {7, 8, 9, 10, 11, 12} bp
    # where BOTH 7-bp motifs stay 100% intact in the DNA sequence, while their 3D helical phase
    # (dp * 34.2857 deg) sweeps a full 180-deg half-turn (240 deg -> 51 deg)!
    def _gen_seqs_clean(n_seq: int, noise_sd: float) -> Tuple[np.ndarray, np.ndarray]:
        seqs = rng.integers(0, 4, size=(n_seq, seq_len), dtype=np.int8)
        for i in range(n_seq):
            for m in range(n_sup):
                if rng.random() < 0.14:
                    pos = int(rng.integers(2, seq_len - width - 2))
                    seqs[i, pos : pos + width] = sample_motif_instance(probs[m], rng)
            if rng.random() < 0.60:
                m1, m2 = rng.choice(n_sup, size=2, replace=False)
                p1 = int(rng.integers(4, seq_len - width - 16))
                dp = int(rng.choice([7, 8, 9, 10, 11, 12]))
                p2 = p1 + dp
                seqs[i, p1 : p1 + width] = sample_motif_instance(probs[m1], rng)
                seqs[i, p2 : p2 + width] = sample_motif_instance(probs[m2], rng)
            for m in range(n_sup, n_sup + n_rare):
                if rng.random() < 0.06:
                    pos = int(rng.integers(2, seq_len - width - 2))
                    seqs[i, pos : pos + width] = sample_motif_instance(probs[m], rng)
        y_clean = eval_exact_3d_activity_range(seqs, lo_pwms, taus, phis, betas, max_axial_bp=12)
        y = y_clean + (rng.normal(0.0, noise_sd, size=n_seq).astype(np.float32) if noise_sd > 0 else 0.0)
        return seqs, y

    seqs_tr, y_tr = _gen_seqs_clean(n_train, 0.35)
    seqs_va, y_va = _gen_seqs_clean(n_val, 0.35)
    seqs_te, y_te = _gen_seqs_clean(n_test, 0.35)

    # Build paired 3D epistasis probes: (bg, A_only, B_only, A_and_B, true_epistasis)
    n_probe_bg = 64
    base_bg = rng.integers(0, 4, size=(n_probe_bg, seq_len), dtype=np.int8)
    clash_probes, cobind_probes = [], []
    for m1 in range(n_sup):
        for m2 in range(m1 + 1, n_sup):
            for dp in [7, 8, 9, 10, 11, 12]:
                j_val = helical_3d_interaction(
                    0, float(phis[m1]), dp, float(phis[m2]), max_axial_bp=12
                )
                is_clash = math.isinf(j_val) and j_val < 0
                is_cobind = j_val > 0.5
                if not (is_clash or is_cobind):
                    continue
                if is_clash and len(clash_probes) >= 6:
                    continue
                if is_cobind and len(cobind_probes) >= 6:
                    continue
                s_bg = base_bg.copy()
                s_a = base_bg.copy()
                s_b = base_bg.copy()
                s_ab = base_bg.copy()
                p1 = 30
                p2 = p1 + dp
                for k in range(n_probe_bg):
                    inst1 = sample_motif_instance(probs[m1], rng)
                    inst2 = sample_motif_instance(probs[m2], rng)
                    s_a[k, p1 : p1 + width] = inst1
                    s_b[k, p2 : p2 + width] = inst2
                    s_ab[k, p1 : p1 + width] = inst1
                    s_ab[k, p2 : p2 + width] = inst2
                yb = eval_exact_3d_activity_range(s_bg, lo_pwms, taus, phis, betas, max_axial_bp=12)
                ya = eval_exact_3d_activity_range(s_a, lo_pwms, taus, phis, betas, max_axial_bp=12)
                y2 = eval_exact_3d_activity_range(s_b, lo_pwms, taus, phis, betas, max_axial_bp=12)
                yab = eval_exact_3d_activity_range(s_ab, lo_pwms, taus, phis, betas, max_axial_bp=12)
                true_epi = float(np.mean((yab - yb) - ((ya - yb) + (y2 - yb))))
                entry = (ints_to_dna(s_bg), ints_to_dna(s_a), ints_to_dna(s_b), ints_to_dna(s_ab), true_epi)
                if is_clash:
                    clash_probes.append(entry)
                else:
                    cobind_probes.append(entry)

    # Rare & null probes
    rare_probes, null_probes = [], []
    for m in range(n_sup, n_sup + n_rare):
        s_pos, s_neg = base_bg.copy(), base_bg.copy()
        for k in range(n_probe_bg):
            inst = sample_motif_instance(probs[m], rng)
            shuf = inst.copy()
            rng.shuffle(shuf)
            s_pos[k, 35 : 35 + width] = inst
            s_neg[k, 35 : 35 + width] = shuf
        td = float(np.mean(
            eval_exact_3d_activity_range(s_pos, lo_pwms, taus, phis, betas, max_axial_bp=12)
            - eval_exact_3d_activity_range(s_neg, lo_pwms, taus, phis, betas, max_axial_bp=12)
        ))
        rare_probes.append((ints_to_dna(s_pos), ints_to_dna(s_neg), td))
    for m in range(n_sup + n_rare, m_tot):
        s_pos, s_neg = base_bg.copy(), base_bg.copy()
        for k in range(n_probe_bg):
            inst = sample_motif_instance(probs[m], rng)
            shuf = inst.copy()
            rng.shuffle(shuf)
            s_pos[k, 35 : 35 + width] = inst
            s_neg[k, 35 : 35 + width] = shuf
        null_probes.append((ints_to_dna(s_pos), ints_to_dna(s_neg)))

    return Rung3Bundle(
        train_dna=ints_to_dna(seqs_tr), y_tr=y_tr,
        val_dna=ints_to_dna(seqs_va), y_va=y_va,
        test_dna=ints_to_dna(seqs_te), y_te=y_te,
        clash_probes=clash_probes, cobind_probes=cobind_probes,
        rare_probes=rare_probes, null_probes=null_probes,
        sup_pwms=lo_pwms[:n_sup], sup_taus=taus[:n_sup], sup_phis=phis[:n_sup],
        all_pwms=lo_pwms, all_taus=taus, all_phis=phis, all_betas=betas,
        width=width, seq_len=seq_len,
    )


def eval_exact_3d_activity_range(
    seqs: np.ndarray,
    pwms_lo: np.ndarray,
    taus: np.ndarray,
    phis_deg: np.ndarray,
    betas: np.ndarray,
    max_axial_bp: int = 12,
    coop_energy: float = 1.4,
) -> np.ndarray:
    all_sites = scan_candidate_sites(seqs, pwms_lo, taus)
    y = np.zeros(len(seqs), dtype=np.float32)
    for n, sites in enumerate(all_sites):
        K = len(sites)
        if K == 0:
            continue
        h = np.array([s[2] for s in sites], dtype=np.float64)
        J = np.zeros((K, K), dtype=np.float64)
        for i in range(K):
            pi, mi, _ = sites[i]
            for j in range(i + 1, K):
                pj, mj, _ = sites[j]
                J[i, j] = helical_3d_interaction(
                    pi, float(phis_deg[mi]), pj, float(phis_deg[mj]),
                    max_axial_bp=max_axial_bp, coop_energy=coop_energy,
                )
        res = exact_transfer_matrix(h, J)
        for i, (_, mi, _) in enumerate(sites):
            y[n] += float(res.marginals[i]) * float(betas[mi])
    return y


# ---------------------------------------------------------------------------
# GAME-Compatible Evaluator (completely decoupled from predictors!)
# ---------------------------------------------------------------------------

class Rung3GameEvaluator:
    """
    GAME-compatible evaluator: communicates with ANY predictor strictly via
    `predict_dna(sequences: List[str]) -> np.ndarray`. Works identically over
    Native in-process calls and Local GAME HTTP (`POST /predict`).
    """

    def __init__(self, bundle: Rung3Bundle):
        self.b = bundle

    def evaluate(self, predict_dna: Callable[[List[str]], np.ndarray]) -> dict:
        pred_te = np.asarray(predict_dna(self.b.test_dna), dtype=np.float64)
        y_te = self.b.y_te.astype(np.float64)
        test_r2 = 1.0 - float(np.sum((y_te - pred_te) ** 2)) / (float(np.sum((y_te - y_te.mean()) ** 2)) + 1e-12)

        def _epistasis_metrics(probes):
            errs, ratios = [], []
            for s_bg, s_a, s_b, s_ab, true_epi in probes:
                pb = predict_dna(s_bg)
                pa = predict_dna(s_a)
                p2 = predict_dna(s_b)
                pab = predict_dna(s_ab)
                pred_epi = float(np.mean((pab - pb) - ((pa - pb) + (p2 - pb))))
                errs.append(abs(pred_epi - true_epi))
                if abs(true_epi) > 1e-3:
                    ratios.append(pred_epi / true_epi)
            return float(np.mean(errs)), float(np.mean(ratios)) if ratios else 0.0

        clash_mae, clash_ratio = _epistasis_metrics(self.b.clash_probes)
        cobind_mae, cobind_ratio = _epistasis_metrics(self.b.cobind_probes)

        null_deltas = [float(np.mean(predict_dna(p) - predict_dna(n))) for p, n in self.b.null_probes]
        null_rms = float(np.sqrt(np.mean(np.square(null_deltas))))

        rare_rec = 0
        for p, n, td in self.b.rare_probes:
            pd = float(np.mean(predict_dna(p) - predict_dna(n)))
            rat = pd / td if abs(td) > 1e-6 else 0.0
            if 0.5 <= rat <= 1.5 and abs(pd) > max(3.0 * null_rms, 0.15):
                rare_rec += 1

        return {
            "test_r2": round(test_r2, 4),
            "clash_ratio": round(clash_ratio, 4),
            "clash_mae": round(clash_mae, 4),
            "cobind_ratio": round(cobind_ratio, 4),
            "cobind_mae": round(cobind_mae, 4),
            "rare_rec": round(rare_rec / max(len(self.b.rare_probes), 1), 4),
            "null_rms": round(null_rms, 4),
        }


# ---------------------------------------------------------------------------
# Thin Local GAME HTTP Transport Adapter (verifies Native == HTTP equivalence)
# ---------------------------------------------------------------------------

def start_local_game_server(predict_dna: Callable[[List[str]], np.ndarray]):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            seqs = payload["sequences"]
            preds = np.asarray(predict_dna(seqs), dtype=np.float64).tolist()
            body = json.dumps({"predictions": preds}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/predict"


def make_http_game_client(url: str) -> Callable[[List[str]], np.ndarray]:
    def _call(seqs: List[str]) -> np.ndarray:
        req = urllib.request.Request(
            url,
            data=json.dumps({"sequences": seqs}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return np.asarray(data["predictions"], dtype=np.float64)

    return _call


# ---------------------------------------------------------------------------
# Predictors
# ---------------------------------------------------------------------------

def make_3d_transfer_matrix_predictor(
    pwms: np.ndarray,
    taus: np.ndarray,
    phis: np.ndarray,
    mode: str,  # "exact_3d" | "naive_1d" | "additive"
    train_dna: List[str],
    y_tr: np.ndarray,
    val_dna: List[str],
    y_va: np.ndarray,
):
    """
    Fits linear activity weights (and in `exact_3d` mode, learns the cooperative
    energy scalar via differentiable PyTorch transfer-matrix `torch_exact_transfer_matrix`!)
    on supplied motifs.
    """
    seqs_tr = dna_to_ints(train_dna)
    seqs_va = dna_to_ints(val_dna)
    M = len(pwms)

    def _featurize(seqs: np.ndarray, coop_e: float = 1.4) -> np.ndarray:
        if mode == "additive":
            x_oh = torch.from_numpy(onehot_from_ints(seqs))
            with torch.no_grad():
                sc = scan_pwms_torch(x_oh, torch.from_numpy(pwms))
                return torch.sigmoid(2.5 * (sc - torch.from_numpy(taus[None, :]))).numpy()
        all_sites = scan_candidate_sites(seqs, pwms, taus)
        occ = np.zeros((len(seqs), M), dtype=np.float32)
        for n, sites in enumerate(all_sites):
            K = len(sites)
            if K == 0:
                continue
            h = np.array([s[2] for s in sites], dtype=np.float64)
            J = np.zeros((K, K), dtype=np.float64)
            for i in range(K):
                pi, mi, _ = sites[i]
                for j in range(i + 1, K):
                    pj, mj, _ = sites[j]
                    if mode == "naive_1d":
                        if abs(pj - pi) <= 12:
                            J[i, j] = -float("inf")  # Blind 1D clash rule!
                    else:
                        J[i, j] = helical_3d_interaction(
                            pi, float(phis[mi]), pj, float(phis[mj]),
                            max_axial_bp=12, coop_energy=coop_e,
                        )
            res = exact_transfer_matrix(h, J)
            for i, (_, mi, _) in enumerate(sites):
                occ[n, mi] = float(res.marginals[i])
        return occ

    # In `exact_3d` mode, learn cooperative energy `coop_e` differentiably via `torch_exact_transfer_matrix`!
    learned_coop = 0.0
    if mode == "exact_3d":
        sites_tr_sub = scan_candidate_sites(seqs_tr[:300], pwms, taus)
        coop_param = nn.Parameter(torch.tensor(0.05, dtype=torch.float64))
        w_init_occ = _featurize(seqs_tr[:300], coop_e=0.0)
        w0, _ = fit_oracle_ridge(w_init_occ, y_tr[:300], _featurize(seqs_va[:200], coop_e=0.0), y_va[:200])
        w_t = nn.Parameter(torch.tensor(w0[:-1], dtype=torch.float64))
        b_t = nn.Parameter(torch.tensor(float(w0[-1]), dtype=torch.float64))
        opt = torch.optim.Adam([coop_param, w_t, b_t], lr=0.15)
        y_sub_t = torch.tensor(y_tr[:300], dtype=torch.float64)
        for _ in range(18):
            opt.zero_grad()
            preds = []
            for n, sites in enumerate(sites_tr_sub):
                K = len(sites)
                if K == 0:
                    preds.append(b_t)
                    continue
                h_t = torch.tensor([s[2] for s in sites], dtype=torch.float64)
                J_t = torch.zeros((K, K), dtype=torch.float64)
                for i in range(K):
                    pi, mi, _ = sites[i]
                    for j in range(i + 1, K):
                        pj, mj, _ = sites[j]
                        dp = pj - pi
                        if abs(dp) <= 12:
                            dphi = angular_diff_deg(float(phis[mi]) % 360.0, (float(phis[mj]) + dp * BDNA_TWIST_DEG) % 360.0)
                            if dphi < 65.0:
                                J_t[i, j] = -float("inf")
                            elif dphi > 120.0:
                                J_t[i, j] = coop_param
                            else:
                                J_t[i, j] = -1.0
                _, p_t = torch_exact_transfer_matrix(h_t, J_t)
                m_idx = torch.tensor([s[1] for s in sites], dtype=torch.long)
                preds.append(b_t + torch.sum(p_t * w_t[m_idx]))
            loss = torch.mean((torch.stack(preds) - y_sub_t) ** 2)
            loss.backward()
            opt.step()
        learned_coop = float(coop_param.item())

    Phi_tr = _featurize(seqs_tr, coop_e=learned_coop)
    Phi_va = _featurize(seqs_va, coop_e=learned_coop)
    w_lin, _ = fit_oracle_ridge(Phi_tr, y_tr, Phi_va, y_va)

    def predict_dna(dna_list: List[str]) -> np.ndarray:
        Phi = _featurize(dna_to_ints(dna_list), coop_e=learned_coop)
        return (Phi @ w_lin[:-1] + w_lin[-1]).astype(np.float64)

    return predict_dna, learned_coop


def make_3d_tm_full_hybrid_predictor(
    pwms: np.ndarray,
    taus: np.ndarray,
    phis: np.ndarray,
    train_dna: List[str],
    y_tr: np.ndarray,
    val_dna: List[str],
    y_va: np.ndarray,
    width: int = 7,
    seq_len: int = 80,
    seed: int = 30,
):
    """
    Full Rung 3 Hybrid (`tfin3d_diff_tm_hybrid`):
      1. Differentiable 3D B-DNA transfer-matrix layer on supplied priors (learns coop_energy).
      2. Interleaved bottom-up residual peeling + joint continuous PWM refinement on the
         exact 3D residual to recover withheld rare motifs.
      3. Joint Ridge over [Phi_3d_transfer_matrix, Phi_rare_peeled].
    """
    pred_3d_fn, learned_coop = make_3d_transfer_matrix_predictor(
        pwms, taus, phis, "exact_3d", train_dna, y_tr, val_dna, y_va
    )
    seqs_tr = dna_to_ints(train_dna)
    seqs_va = dna_to_ints(val_dna)
    n_tr = len(seqs_tr)
    half = n_tr // 2
    M = len(pwms)

    def _featurize_3d(seqs: np.ndarray) -> np.ndarray:
        all_sites = scan_candidate_sites(seqs, pwms, taus)
        occ = np.zeros((len(seqs), M), dtype=np.float32)
        for n, sites in enumerate(all_sites):
            K = len(sites)
            if K == 0:
                continue
            h = np.array([s[2] for s in sites], dtype=np.float64)
            J = np.zeros((K, K), dtype=np.float64)
            for i in range(K):
                pi, mi, _ = sites[i]
                for j in range(i + 1, K):
                    pj, mj, _ = sites[j]
                    J[i, j] = helical_3d_interaction(
                        pi, float(phis[mi]), pj, float(phis[mj]),
                        max_axial_bp=12, coop_energy=learned_coop,
                    )
            res = exact_transfer_matrix(h, J)
            for i, (_, mi, _) in enumerate(sites):
                occ[n, mi] = float(res.marginals[i])
        return occ

    Phi_tr_3d = _featurize_3d(seqs_tr)
    Phi_va_3d = _featurize_3d(seqs_va)
    w_cur, best_va = fit_oracle_ridge(Phi_tr_3d, y_tr, Phi_va_3d, y_va)
    resid = y_tr - (np.hstack([Phi_tr_3d, np.ones((n_tr, 1), dtype=np.float32)]) @ w_cur)

    # Precompute 6-mer presence matrix on train
    x_tr_oh = torch.from_numpy(onehot_from_ints(seqs_tr))
    x_va_oh = torch.from_numpy(onehot_from_ints(seqs_va))
    rng = np.random.default_rng(seed + 99)
    bg_oh = torch.from_numpy(onehot_from_ints(rng.integers(0, 4, size=(256, seq_len), dtype=np.int8)))
    kmers_tr = _encode_canonical_kmers(seqs_tr, 6)
    pres = np.zeros((n_tr, 4 ** 6), dtype=np.float32)
    row_idx = np.broadcast_to(np.arange(n_tr)[:, None], kmers_tr.shape)
    pres[row_idx, kmers_tr] = 1.0
    counts = pres.sum(axis=0)
    valid_mask = counts >= 12.0

    bu_pwms: List[np.ndarray] = []
    bu_taus: List[float] = []
    bu_tr_cols: List[np.ndarray] = []
    bu_va_cols: List[np.ndarray] = []
    used_kmers: List[int] = []

    consec_rej = 0
    for step in range(16):
        if len(bu_pwms) >= 10:
            break
        scores = score_kmers(pres, counts, valid_mask, resid, "kmer6_tail_enrich")
        for u in used_kmers:
            scores[u] = -1.0
        top_cands = np.argsort(scores)[-6:][::-1]
        accepted = 0
        for cid in top_cands:
            if accepted >= 3 or len(bu_pwms) >= 10 or scores[cid] <= 0:
                break
            used_kmers.append(int(cid))
            pwm = polish_pwm_from_residual(_kmer_id_to_pwm(int(cid), 6, width), x_tr_oh, resid, width)
            with torch.no_grad():
                p_t = torch.from_numpy(pwm[None, :, :])
                sc_bg = scan_pwms_torch(bg_oh, p_t).numpy()[:, 0]
                p99 = float(np.percentile(sc_bg, 99.0))
                max_s = float(np.sum(pwm.max(axis=0)))
                tau_c = p99 + 0.22 * max(max_s - p99, 1.0)
                o_tr = torch.sigmoid(2.5 * (scan_pwms_torch(x_tr_oh, p_t)[:, 0] - tau_c)).numpy()
                o_va = torch.sigmoid(2.5 * (scan_pwms_torch(x_va_oh, p_t)[:, 0] - tau_c)).numpy()

            existing = np.column_stack([Phi_tr_3d] + bu_tr_cols) if bu_tr_cols else Phi_tr_3d
            o_c = o_tr - o_tr.mean()
            e_c = existing - existing.mean(axis=0, keepdims=True)
            corrs = np.abs(e_c.T @ o_c) / (np.sqrt(np.sum(e_c * e_c, axis=0) * np.sum(o_c * o_c)) + 1e-8)
            if float(np.max(corrs)) > 0.65:
                continue

            o1, r1 = o_tr[:half], resid[:half]
            o2, r2 = o_tr[half:], resid[half:]
            o1c, r1c = o1 - o1.mean(), r1 - r1.mean()
            o2c, r2c = o2 - o2.mean(), r2 - r2.mean()
            c1 = float(np.sum(o1c * r1c)) / (float(np.sqrt(np.sum(o1c * o1c) * np.sum(r1c * r1c))) + 1e-8)
            c2 = float(np.sum(o2c * r2c)) / (float(np.sqrt(np.sum(o2c * o2c) * np.sum(r2c * r2c))) + 1e-8)
            t1, t2 = c1 * np.sqrt(half), c2 * np.sqrt(n_tr - half)
            if not ((t1 * t2 > 0.0) and min(abs(t1), abs(t2)) >= 2.2):
                continue

            mat_tr_try = np.column_stack([Phi_tr_3d] + bu_tr_cols + [o_tr])
            mat_va_try = np.column_stack([Phi_va_3d] + bu_va_cols + [o_va])
            w_try, va_try = fit_oracle_ridge(mat_tr_try, y_tr, mat_va_try, y_va)
            if va_try < best_va - 2e-3:
                bu_pwms.append(pwm)
                bu_taus.append(tau_c)
                bu_tr_cols.append(o_tr)
                bu_va_cols.append(o_va)
                w_cur, best_va = w_try, va_try
                accepted += 1

        if accepted > 0:
            consec_rej = 0
            mat_tr_all = np.column_stack([Phi_tr_3d] + bu_tr_cols)
            resid = y_tr - (np.hstack([mat_tr_all, np.ones((n_tr, 1), dtype=np.float32)]) @ w_cur)
        else:
            consec_rej += 1
            if consec_rej >= 2:
                break

    # Continuous joint refinement of the bottom-up rare PWM bank on the 3D residual
    if bu_pwms:
        y_tr_res = y_tr - (Phi_tr_3d @ w_cur[:M])
        y_va_res = y_va - (Phi_va_3d @ w_cur[:M])
        w_bu_init = np.append(w_cur[M:-1], w_cur[-1]).astype(np.float32)
        bu_arr, bu_tau_arr, _, _ = joint_refine_bank(
            np.stack(bu_pwms, axis=0), np.array(bu_taus, dtype=np.float32),
            w_bu_init, x_tr_oh, y_tr_res, x_va_oh, y_va_res,
            steps=30, lr=0.06, seed=seed + 777,
        )
        with torch.no_grad():
            p_t = torch.from_numpy(bu_arr)
            bu_tr_mat = torch.sigmoid(2.5 * (scan_pwms_torch(x_tr_oh, p_t) - torch.from_numpy(bu_tau_arr[None, :]))).numpy()
            bu_va_mat = torch.sigmoid(2.5 * (scan_pwms_torch(x_va_oh, p_t) - torch.from_numpy(bu_tau_arr[None, :]))).numpy()
        w_final, _ = fit_oracle_ridge(
            np.hstack([Phi_tr_3d, bu_tr_mat]), y_tr,
            np.hstack([Phi_va_3d, bu_va_mat]), y_va,
        )
    else:
        bu_arr = np.zeros((0, 4, width), dtype=np.float32)
        bu_tau_arr = np.zeros(0, dtype=np.float32)
        w_final = w_cur

    def predict_dna(dna_list: List[str]) -> np.ndarray:
        seqs = dna_to_ints(dna_list)
        Phi_3d = _featurize_3d(seqs)
        if len(bu_arr) > 0:
            x_oh = torch.from_numpy(onehot_from_ints(seqs))
            with torch.no_grad():
                bu_occ = torch.sigmoid(
                    2.5 * (scan_pwms_torch(x_oh, torch.from_numpy(bu_arr)) - torch.from_numpy(bu_tau_arr[None, :]))
                ).numpy()
            Phi = np.hstack([Phi_3d, bu_occ])
        else:
            Phi = Phi_3d
        return (Phi @ w_final[:-1] + w_final[-1]).astype(np.float64)

    return predict_dna, learned_coop, len(bu_arr)


def main() -> None:
    print("=" * 102)
    print("Rung 3: 3D Helical Steric Clash & Co-Binding + Rare Motif Hybrid Benchmark (GAME-Compatible)")
    print("=" * 102)
    bundle = make_rung3_bundle(seed=30)
    evaluator = Rung3GameEvaluator(bundle)

    # 1. Oracle 3D transfer matrix (true PWMs + true phis + true betas)
    oracle_pred = lambda dna: eval_exact_3d_activity_range(
        dna_to_ints(dna), bundle.all_pwms, bundle.all_taus, bundle.all_phis, bundle.all_betas, max_axial_bp=12
    ).astype(np.float64)
    m_oracle = evaluator.evaluate(oracle_pred)

    # 2. Additive PWM baseline (Rung 1/2 style, no 3D physics)
    t0 = time.perf_counter()
    pred_add, _ = make_3d_transfer_matrix_predictor(
        bundle.sup_pwms, bundle.sup_taus, bundle.sup_phis, "additive",
        bundle.train_dna, bundle.y_tr, bundle.val_dna, bundle.y_va,
    )
    dt_add = time.perf_counter() - t0
    m_add = evaluator.evaluate(pred_add)

    # 3. Naive 1D overlap rule (penalises ALL |Delta p| <= 12 bp regardless of 3D phase)
    t0 = time.perf_counter()
    pred_1d, _ = make_3d_transfer_matrix_predictor(
        bundle.sup_pwms, bundle.sup_taus, bundle.sup_phis, "naive_1d",
        bundle.train_dna, bundle.y_tr, bundle.val_dna, bundle.y_va,
    )
    dt_1d = time.perf_counter() - t0
    m_1d = evaluator.evaluate(pred_1d)

    # 4. TFin3D differentiable O(L) transfer-matrix (supplied priors only)
    t0 = time.perf_counter()
    pred_3d, learned_coop = make_3d_transfer_matrix_predictor(
        bundle.sup_pwms, bundle.sup_taus, bundle.sup_phis, "exact_3d",
        bundle.train_dna, bundle.y_tr, bundle.val_dna, bundle.y_va,
    )
    dt_3d = time.perf_counter() - t0
    m_3d_native = evaluator.evaluate(pred_3d)

    # 5. Full Hybrid: TFin3D differentiable O(L) transfer-matrix + bottom-up rare peeling
    t0 = time.perf_counter()
    pred_hyb, hyb_coop, n_bu = make_3d_tm_full_hybrid_predictor(
        bundle.sup_pwms, bundle.sup_taus, bundle.sup_phis,
        bundle.train_dna, bundle.y_tr, bundle.val_dna, bundle.y_va,
        width=bundle.width, seq_len=bundle.seq_len, seed=30,
    )
    dt_hyb = time.perf_counter() - t0
    m_hyb_native = evaluator.evaluate(pred_hyb)

    # 6. Standard end-to-end 1D CNN baseline
    t0 = time.perf_counter()
    cnn_mod, _ = fit_cnn_sgd(
        dna_to_ints(bundle.train_dna), bundle.y_tr,
        dna_to_ints(bundle.val_dna), bundle.y_va,
        n_filters=48, width=bundle.width, epochs=40, seed=30,
    )
    dt_cnn = time.perf_counter() - t0
    m_cnn = evaluator.evaluate(
        lambda dna: cnn_mod(torch.from_numpy(onehot_from_ints(dna_to_ints(dna)))).detach().numpy().astype(np.float64)
    )

    # 7. Verify GAME Native vs. Local HTTP numerical equivalence on `tfin3d_diff_tm_hybrid`
    server, url = start_local_game_server(pred_hyb)
    try:
        http_client = make_http_game_client(url)
        t_nat0 = time.perf_counter()
        p_nat = pred_hyb(bundle.test_dna)
        dt_nat = (time.perf_counter() - t_nat0) * 1000.0
        t_http0 = time.perf_counter()
        p_http = http_client(bundle.test_dna)
        dt_http = (time.perf_counter() - t_http0) * 1000.0
        max_diff = float(np.max(np.abs(p_nat - p_http)))
        m_hyb_http = evaluator.evaluate(http_client)
    finally:
        server.shutdown()
        server.server_close()

    rows = [
        ("oracle_3d_transfer_matrix", m_oracle, 0.0),
        (f"tfin3d_diff_tm_hybrid (+{n_bu}bu)", m_hyb_native, dt_hyb),
        (f"tfin3d_diff_tm (coop={learned_coop:.2f})", m_3d_native, dt_3d),
        ("naive_1d_overlap", m_1d, dt_1d),
        ("additive_pwm_ridge", m_add, dt_add),
        ("cnn_sgd (48 filters)", m_cnn, dt_cnn),
    ]
    for name, m, dt in rows:
        print(
            f"{name:<32s} | R2={m['test_r2']:.4f} | clash_r={m['clash_ratio']:+.3f} (MAE={m['clash_mae']:.3f}) | "
            f"cobind_r={m['cobind_ratio']:+.3f} (MAE={m['cobind_mae']:.3f}) | rare={m['rare_rec']:.2f} | null={m['null_rms']:.3f} | {dt:.1f}s"
        )
    print("-" * 102)
    print(f"GAME Native vs Local HTTP max_abs_diff = {max_diff:.2e} (native={dt_nat:.1f}ms, http={dt_http:.1f}ms)")
    assert max_diff < 1e-12, f"GAME equivalence failed: {max_diff}"
    assert m_hyb_native == m_hyb_http, "GAME evaluator metrics mismatch!"
    print("GAME Native == Local HTTP VERIFIED IDENTICAL!")

    out = {
        "oracle_3d_transfer_matrix": m_oracle,
        "tfin3d_diff_tm_hybrid": {**m_hyb_native, "learned_coop_energy": round(hyb_coop, 4), "n_bu_added": n_bu},
        "tfin3d_diff_tm": {**m_3d_native, "learned_coop_energy": round(learned_coop, 4), "true_coop_energy": 1.4},
        "naive_1d_overlap": m_1d,
        "additive_pwm_ridge": m_add,
        "cnn_sgd": m_cnn,
        "game_equivalence": {
            "max_abs_diff": max_diff,
            "native_ms": round(dt_nat, 2),
            "http_ms": round(dt_http, 2),
            "metrics_identical": True,
        },
    }
    out_path = "benchmarks/algo_eval_ic50/results/rung3_3d_steric_game.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
