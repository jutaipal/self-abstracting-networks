"""Track 2: Sequence-to-Expression 1-bp VEP evaluation of sparse ADMC2 + ProBound NS + Multi-Scale 3D Steric.

Evaluates two complementary suites on CPU with exact same cached bundles and seeds as Track 1 / Track 2:
  - 2A (`admc2_3d_vep`): Controlled known-truth 3D-steric + sparse-dinucleotide 1-bp VEP benchmark
    (12 real human TFin3D PFMC2 motifs: 4 coupled-dinucleotide + 4 mono-only + 4 null decoys,
    exact double-centered dinucleotide free-energy couplings at 2 core steps per coupled motif,
    3D steric competitive occupancy, and stratified coupled-step / mono-step / flank-clash / distant SNVs).
  - 2B (Existing `vep-3d-steric-clutter` benchmarks, identical bundles & seeds):
      * `pfmc2_3d_vep` (mono-only 3D steric overfitting control, seeds 101-102)
      * `feature_kept_dream_m48` & `feature_kept_sahu_m48` (real yeast/human backgrounds, seeds 201-202)
      * `exp_dream_demo_m48` (real measured yeast promoters + 512 real-promoter 1-bp ISM stability, seeds 201-202,
        including capacity-matched multi-scale W=7+11 3D-steric banks).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
VEP_DIR = HERE.parent
BUILDERS_DIR = VEP_DIR / 'builders'
for d in (str(VEP_DIR), str(HERE), str(BUILDERS_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from build_pfmc2_3d_vep import select_diverse_panel  # noqa: E402
from evaluator import evaluate_native  # noqa: E402
from models_overlap import (  # noqa: E402
    DINUC_RC_PERM_LIST,
    DinucCompWrapper,
    MotifOccupancyNet,
    MultiScaleMotifOccupancyNet,
    ShortKmerCNN,
    _onehot_to_dinuc,
    predict_batched,
    predict_tensor_batched,
    resolve_device,
    seqs_to_onehot,
)
from pfmc2_geometry import build_3d_clash_kernel, competitive_occupancy_torch, load_tfin3d_clean_atlas  # noqa: E402
from run_track1 import compute_overlap_clutter_corr, train_one  # noqa: E402
from run_track2 import _load_split, _summarize_task  # noqa: E402
from run_track2_followup import _build_real_ism_panel, _compute_ism_stability  # noqa: E402
from schema import load_bundle  # noqa: E402
from vep_metrics import _pearson, evaluate_ensemble_stability  # noqa: E402

ALPHABET = 'ACGT'


# =====================================================================
# 2A: Controlled ADMC2-3D-VEP (Coupled Dinucleotide + 3D Steric Truth)
# =====================================================================

class Admc2StericTruth:
    """Exact sequence-defined 3D-steric + sparse adjacent-dinucleotide Boltzmann ground truth."""

    def __init__(self, seed: int = 7701):
        rng = np.random.default_rng(seed)
        all_motifs, _ = load_tfin3d_clean_atlas()
        motifs, pwms, probs = select_diverse_panel(all_motifs, n_motifs=12)
        self.motifs = motifs
        self.M = 12
        self.W = pwms.shape[2]  # 14
        self.pwms = pwms.astype(np.float32)  # (12, 4, 14)
        self.probs = probs.astype(np.float64)
        clash_np, _ = build_3d_clash_kernel(motifs, max_dp=8, radius_scale=0.85, soft_temp_A=2.0, use_groove_hb=True)
        self.clash = torch.as_tensor(clash_np, dtype=torch.float32)
        self.alpha = 0.85

        # 8 active motifs: 0..3 have strong sparse adjacent-dinucleotide couplings (2 core steps each);
        # 4..7 are pure mononucleotide motifs; 8..11 are null decoys (weight = 0).
        self.coupled_motifs = [0, 1, 2, 3]
        self.mono_motifs = [4, 5, 6, 7]
        self.null_motifs = [8, 9, 10, 11]

        # Build double-centered (12, 16, W-1) dinucleotide interaction matrices.
        dinuc = np.zeros((self.M, 16, self.W - 1), dtype=np.float32)
        self.coupled_steps: dict[int, list[tuple[int, np.ndarray]]] = {}
        # Two orthogonal XOR-like 4x4 interaction templates (zero row/col sums => zero mono distortion!)
        tpl_a = np.array([
            [+1.0, -1.0, +1.0, -1.0],
            [-1.0, +1.0, -1.0, +1.0],
            [+1.0, -1.0, +1.0, -1.0],
            [-1.0, +1.0, -1.0, +1.0],
        ], dtype=np.float32)
        tpl_b = np.array([
            [+1.0, +1.0, -1.0, -1.0],
            [+1.0, +1.0, -1.0, -1.0],
            [-1.0, -1.0, +1.0, +1.0],
            [-1.0, -1.0, +1.0, +1.0],
        ], dtype=np.float32)
        # Pick 2 high-IC core steps per coupled motif, soften mono PWM slightly at those 2 bases
        # so the dinucleotide interaction genuinely controls binding affinity (e.g. AA/GG vs AG/GA!).
        for m in self.coupled_motifs:
            ic_col = np.sum(self.probs[m] * np.log2(np.maximum(self.probs[m], 1e-9) / 0.25), axis=0)
            # Choose 2 non-adjacent core steps near the center
            c0 = int(np.argmax(ic_col[3:self.W - 4])) + 3
            s1 = max(2, min(self.W - 4, c0 - 1))
            s2 = min(self.W - 3, s1 + 2)
            # Make coupled positions moderately ambiguous in mono so coupled pairs govern binding
            for st, tpl in ((s1, tpl_a), (s2, tpl_b)):
                self.pwms[m, :, st] *= 0.35
                self.pwms[m, :, st + 1] *= 0.35
                mat = 2.0 * tpl
                dinuc[m, :, st] = mat.ravel()
                self.coupled_steps.setdefault(m, []).append((st, mat))
        self.dinuc = dinuc  # (M, 16, W-1)

        # Calibrate tau per motif using maximum achievable (mono + dinuc) score
        max_sc = np.zeros(self.M, dtype=np.float32)
        for m in range(self.M):
            # Approximate max score by DP over positions (exact for adjacent dinuc!)
            dp = self.pwms[m, :, 0].copy()
            for j in range(1, self.W):
                mat = self.dinuc[m, :, j - 1].reshape(4, 4)
                dp = self.pwms[m, :, j] + np.max(dp[:, None] + mat, axis=0)
            max_sc[m] = float(np.max(dp))
        self.tau = (0.62 * max_sc).astype(np.float32)

        # Output weights (12, 4): 0..7 active across 4 contexts, 8..11 null
        W_out = np.zeros((self.M, 4), dtype=np.float64)
        for m in range(8):
            w = rng.normal(0.0, 1.0, size=4)
            w = w / max(np.linalg.norm(w), 1e-6) * (2.2 if m in self.coupled_motifs else 1.8)
            W_out[m] = w
        self.weights = W_out

        # Precompute RC filters
        w_t = torch.as_tensor(self.pwms, dtype=torch.float32)
        self.filt_mono = torch.cat([w_t, w_t.flip((1, 2))], dim=0)
        wd_t = torch.as_tensor(self.dinuc, dtype=torch.float32)
        perm = torch.tensor(DINUC_RC_PERM_LIST, dtype=torch.long)
        self.filt_dinuc = torch.cat([wd_t, wd_t[:, perm, :].flip(2)], dim=0)
        self.tau_2m = torch.cat([torch.as_tensor(self.tau), torch.as_tensor(self.tau)], dim=0)

    def sample_site(self, m: int, rng: np.random.Generator, favorable_dinuc: bool = True) -> str:
        """Sample a realistic W-bp binding site for motif m using exact chain transition probabilities."""
        # Sample via forward Boltzmann DP over the adjacent-dinucleotide chain
        beta = 1.15 if favorable_dinuc else -0.3
        # Compute backward partition messages for exact sampling
        log_b = np.zeros((4, self.W), dtype=np.float64)
        for j in range(self.W - 2, -1, -1):
            mat = (beta if favorable_dinuc else -0.6) * self.dinuc[m, :, j].reshape(4, 4)
            # log sum_b exp(pwm[b, j+1] + mat[a, b] + log_b[b, j+1])
            e = self.pwms[m, :, j + 1][None, :] * 1.1 + mat + log_b[:, j + 1][None, :]
            mx = e.max(axis=1, keepdims=True)
            log_b[:, j] = mx[:, 0] + np.log(np.exp(e - mx).sum(axis=1))
        seq = []
        e0 = self.pwms[m, :, 0] * 1.1 + log_b[:, 0]
        p0 = np.exp(e0 - e0.max())
        p0 /= p0.sum()
        prev = int(rng.choice(4, p=p0))
        seq.append(ALPHABET[prev])
        for j in range(1, self.W):
            mat = (beta if favorable_dinuc else -0.6) * self.dinuc[m, :, j - 1].reshape(4, 4)
            ej = self.pwms[m, :, j] * 1.1 + mat[prev] + log_b[:, j]
            pj = np.exp(ej - ej.max())
            pj /= pj.sum()
            prev = int(rng.choice(4, p=pj))
            seq.append(ALPHABET[prev])
        return ''.join(seq)

    @torch.no_grad()
    def clean_expression(self, seqs: list[str], batch: int = 256) -> np.ndarray:
        out = np.zeros((len(seqs), 4), dtype=np.float64)
        for i in range(0, len(seqs), batch):
            x = seqs_to_onehot(seqs[i:i + batch])
            sc = F.conv1d(x, self.filt_mono) + F.conv1d(_onehot_to_dinuc(x), self.filt_dinuc)
            en = self.alpha * (sc - self.tau_2m[None, :, None])
            p = competitive_occupancy_torch(en, self.clash, n_iters=5).numpy()
            occ = p[:, :self.M, :].sum(axis=2) + p[:, self.M:, :].sum(axis=2)
            out[i:i + len(occ)] = occ @ self.weights
        return out


def build_admc2_3d_dataset(seed: int = 7701, n_train: int = 2048, n_val: int = 512, n_test: int = 512) -> dict:
    truth = Admc2StericTruth(seed=seed)
    rng = np.random.default_rng(seed + 100)
    L = 160
    W = truth.W

    def _gen_seq():
        arr = list(rng.choice(list(ALPHABET), size=L))
        n_sites = int(rng.integers(2, 6))
        planted = []
        used = np.zeros(L, dtype=bool)
        for _ in range(n_sites):
            m = int(rng.integers(0, truth.M))
            pos = int(rng.integers(4, L - W - 4))
            if used[max(0, pos - 2):min(L, pos + W + 2)].any():
                continue
            # For coupled motifs, plant 70% favorable coupled sites and 30% unfavorable mono-matched decoys!
            fav = (rng.random() < 0.72) if m in truth.coupled_motifs else True
            site = truth.sample_site(m, rng, favorable_dinuc=fav)
            if rng.random() < 0.5:
                comp = str.maketrans('ACGT', 'TGCA')
                site_use = site.translate(comp)[::-1]
                strand = 1
            else:
                site_use = site
                strand = 0
            arr[pos:pos + W] = list(site_use)
            used[pos:pos + W] = True
            planted.append((m, pos, strand, fav))
        # Also plant a weak 3D-clashing flank site next to one active site (testing steric flank clutter!)
        if planted and rng.random() < 0.5:
            m0, p0, _, _ = planted[0]
            flk = p0 + (3 if rng.random() < 0.5 else -3)
            if 0 <= flk <= L - W:
                m_alt = int(rng.integers(0, 8))
                site_f = truth.sample_site(m_alt, rng, favorable_dinuc=True)
                # Only overwrite the non-overlapping 3 bp edge so primary site stays intact
                if flk > p0:
                    arr[p0 + W:flk + W] = list(site_f[-(flk - p0):])
                else:
                    arr[flk:p0] = list(site_f[:p0 - flk])
        return ''.join(arr), planted

    n_tot = n_train + n_val + n_test
    seqs, meta = [], []
    for _ in range(n_tot):
        s, pl = _gen_seq()
        seqs.append(s)
        meta.append(pl)
    y_clean = truth.clean_expression(seqs)
    y_noisy = y_clean + rng.normal(0.0, 0.25, size=y_clean.shape)

    # Build stratified 1-bp test SNVs on held-out test sequences
    test_start = n_train + n_val
    var_refs, var_alts, var_kinds = [], [], []
    for idx in range(test_start, min(n_tot, test_start + 160)):
        s = seqs[idx]
        pl = meta[idx]
        occupied_mask = np.zeros(L, dtype=bool)
        for m, pos, strand, fav in pl:
            occupied_mask[pos:pos + W] = True
            if m in truth.coupled_motifs:
                # Mutate directly inside one of the coupled dinucleotide steps!
                for st, _ in truth.coupled_steps[m]:
                    rel = (st if strand == 0 else (W - 1 - st))
                    p_mut = pos + rel
                    rb = s[p_mut]
                    ab = ALPHABET[(ALPHABET.index(rb) + 1 + int(rng.integers(3))) % 4]
                    var_refs.append(s)
                    var_alts.append(s[:p_mut] + ab + s[p_mut + 1:])
                    var_kinds.append('coupled_step')
            elif m in truth.mono_motifs:
                p_mut = pos + W // 2
                rb = s[p_mut]
                ab = ALPHABET[(ALPHABET.index(rb) + 1 + int(rng.integers(3))) % 4]
                var_refs.append(s)
                var_alts.append(s[:p_mut] + ab + s[p_mut + 1:])
                var_kinds.append('mono_step')
            # Add flank-clash candidate 2 bp outside motif edge
            for flk_p in (pos - 2, pos + W + 1):
                if 0 <= flk_p < L and not occupied_mask[flk_p]:
                    rb = s[flk_p]
                    ab = ALPHABET[(ALPHABET.index(rb) + 1 + int(rng.integers(3))) % 4]
                    var_refs.append(s)
                    var_alts.append(s[:flk_p] + ab + s[flk_p + 1:])
                    var_kinds.append('flank_cand')
                    break
        # Add 2 distant neutral candidates
        dist_cands = [p for p in range(L) if not occupied_mask[max(0, p - W):min(L, p + W)].any()]
        if len(dist_cands) >= 2:
            for p_mut in rng.choice(dist_cands, size=2, replace=False):
                p_mut = int(p_mut)
                rb = s[p_mut]
                ab = ALPHABET[(ALPHABET.index(rb) + 1 + int(rng.integers(3))) % 4]
                var_refs.append(s)
                var_alts.append(s[:p_mut] + ab + s[p_mut + 1:])
                var_kinds.append('distant_cand')

    # Compute exact ground-truth deltas for all test SNVs and strictly filter neutrals (max|delta| < 0.03)
    uniq_refs = list(set(var_refs))
    ref_map = dict(zip(uniq_refs, truth.clean_expression(uniq_refs)))
    y_alt_true = truth.clean_expression(var_alts)
    y_ref_true = np.vstack([ref_map[s] for s in var_refs])
    d_true = y_alt_true - y_ref_true

    keep_r, keep_a, keep_k, keep_d = [], [], [], []
    for r, a, k, dt in zip(var_refs, var_alts, var_kinds, d_true):
        mx = float(np.max(np.abs(dt)))
        if k in ('coupled_step', 'mono_step'):
            if mx >= 0.08:
                keep_r.append(r); keep_a.append(a); keep_k.append(k); keep_d.append(dt)
        elif k == 'flank_cand':
            if mx < 0.03:
                keep_r.append(r); keep_a.append(a); keep_k.append('flank_clash'); keep_d.append(dt)
        elif k == 'distant_cand':
            if mx < 0.03:
                keep_r.append(r); keep_a.append(a); keep_k.append('distant'); keep_d.append(dt)

    return dict(
        x_tr=seqs_to_onehot(seqs[:n_train]),
        y_tr=torch.as_tensor(y_noisy[:n_train], dtype=torch.float32),
        x_va=seqs_to_onehot(seqs[n_train:n_train + n_val]),
        y_va=torch.as_tensor(y_noisy[n_train:n_train + n_val], dtype=torch.float32),
        x_te=seqs_to_onehot(seqs[test_start:]),
        y_te_clean=y_clean[test_start:],
        var_refs=keep_r,
        var_alts=keep_a,
        var_kinds=keep_k,
        var_d_true=np.vstack(keep_d),
    )


def _slope(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = y_true.ravel()
    yp = y_pred.ravel()
    v = float(np.var(yt))
    if v < 1e-12:
        return 0.0
    return float(np.cov(yt, yp, ddof=0)[0, 1] / v)


def _save_all(out_dir: Path, state: dict) -> None:
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    state['peak_rss_mb'] = round(peak_mb, 1)
    out_json = out_dir / 'admc2_probound_vep_results.json'
    out_json.write_text(json.dumps(state, indent=2))
    for key, fname in (('track_2a', 'admc2_3d_vep_results.tsv'), ('track_2b', 'admc2_track2b_results.tsv')):
        rows = state.get(key, [])
        if rows:
            fnames = []
            for r in rows:
                for k in r.keys():
                    if k not in fnames:
                        fnames.append(k)
            with (out_dir / fname).open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=fnames, delimiter='\t')
                w.writeheader()
                w.writerows(rows)


def run_2a_admc2_3d_vep(
    out_dir: Path,
    state: dict,
    seeds: list[int],
    epochs: int = 40,
    lr: float = 1.2e-2,
    resume: bool = True,
    device: torch.device | str = 'auto',
    eval_batch_size: int = 512,
) -> None:
    dev = resolve_device(device)
    print('\n=== 2A: ADMC2-3D-VEP (Coupled Dinucleotide + 3D Steric Ground Truth) ===', flush=True)
    ds = build_admc2_3d_dataset(seed=7701)
    kinds = np.array(ds['var_kinds'])
    print(
        f"  Variants: coupled_step={int((kinds == 'coupled_step').sum())}, "
        f"mono_step={int((kinds == 'mono_step').sum())}, "
        f"flank_clash={int((kinds == 'flank_clash').sum())}, "
        f"distant={int((kinds == 'distant').sum())}",
        flush=True,
    )
    y_mean = ds['y_tr'].mean(dim=0, keepdim=True)
    y_std = ds['y_tr'].std(dim=0, keepdim=True).clamp(min=1e-4)
    y_tr_n = (ds['y_tr'] - y_mean) / y_std
    y_va_n = (ds['y_va'] - y_mean) / y_std
    ym_np = y_mean.numpy().astype(np.float64)
    ys_np = y_std.numpy().astype(np.float64)

    model_names = [
        'short_kmer_cnn',
        'motif_3d_mono',
        'motif_3d_admc2_sparse',
        'motif_3d_admc2_dense',
        'motif_3d_admc2_probound',
    ]
    rows = state.setdefault('track_2a', [])
    done = {r['model'] for r in rows}
    uniq_refs = list(set(ds['var_refs']))
    x_uniq_r = seqs_to_onehot(uniq_refs)
    x_alts = seqs_to_onehot(ds['var_alts'])

    for mname in model_names:
        if resume and mname in done:
            print(f'  {mname:26s} | skipped (cached)', flush=True)
            continue
        per_seed = []
        n_params = 0
        for sd in seeds:
            torch.manual_seed(sd)
            if mname == 'short_kmer_cnn':
                model, staged = ShortKmerCNN(out_dim=4, channels=48, kernel_size=5), 'none'
            elif mname == 'motif_3d_mono':
                model, staged = MotifOccupancyNet(out_dim=4, n_motifs=16, width=14, mode='3d_learned', max_dp=8, n_iters=1), 'maxwarm'
            elif mname == 'motif_3d_admc2_sparse':
                model, staged = MotifOccupancyNet(
                    out_dim=4, n_motifs=16, width=14, mode='3d_learned', max_dp=8, n_iters=1,
                    use_admc2_dinuc=True, dinuc_sparse=True, dinuc_l1=2e-3, dinuc_l2=2e-3,
                ), 'maxwarm'
            elif mname == 'motif_3d_admc2_dense':
                model, staged = MotifOccupancyNet(
                    out_dim=4, n_motifs=16, width=14, mode='3d_learned', max_dp=8, n_iters=1,
                    use_admc2_dinuc=True, dinuc_sparse=False, dinuc_l1=0.0, dinuc_l2=0.0,
                ), 'maxwarm'
            elif mname == 'motif_3d_admc2_probound':
                model, staged = MotifOccupancyNet(
                    out_dim=4, n_motifs=16, width=14, mode='3d_learned', max_dp=8, n_iters=1,
                    use_admc2_dinuc=True, dinuc_sparse=True, dinuc_l1=2e-3, dinuc_l2=2e-3, use_probound_ns=True,
                ), 'maxwarm'
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            tr = train_one(
                model, ds['x_tr'], y_tr_n, ds['x_va'], y_va_n, seed=sd, epochs=epochs, lr=lr,
                staged_steric=staged, device=dev, eval_batch_size=eval_batch_size,
            )
            p_te = predict_tensor_batched(model, ds['x_te'], batch_size=eval_batch_size) * ys_np + ym_np
            p_ur = predict_tensor_batched(model, x_uniq_r, batch_size=eval_batch_size) * ys_np + ym_np
            p_al = predict_tensor_batched(model, x_alts, batch_size=eval_batch_size) * ys_np + ym_np
            with torch.no_grad():
                diag = model.overlap_diagnostics(ds['x_te'][:128].to(dev))
            rmap = dict(zip(uniq_refs, p_ur))
            p_rf = np.vstack([rmap[s] for s in ds['var_refs']])
            d_pred = p_al - p_rf
            d_true = ds['var_d_true']

            m_c = (kinds == 'coupled_step')
            m_m = (kinds == 'mono_step')
            m_ca = m_c | m_m
            m_fl = (kinds == 'flank_clash')
            m_di = (kinds == 'distant')
            m_nu = m_fl | m_di
            per_seed.append(dict(
                seq_r=_pearson(ds['y_te_clean'], p_te),
                snv_r_all=_pearson(d_true[m_ca], d_pred[m_ca]),
                snv_slope_all=_slope(d_true[m_ca], d_pred[m_ca]),
                snv_r_coupled=_pearson(d_true[m_c], d_pred[m_c]),
                snv_slope_coupled=_slope(d_true[m_c], d_pred[m_c]),
                snv_r_mono=_pearson(d_true[m_m], d_pred[m_m]),
                neut_rms=float(np.sqrt(np.mean(d_pred[m_nu] ** 2))),
                flank_rms=float(np.sqrt(np.mean(d_pred[m_fl] ** 2))),
                distant_rms=float(np.sqrt(np.mean(d_pred[m_di] ** 2))),
                base_mult=diag['mean_base_multiplicity'],
                dinuc_gate_active=diag.get('dinuc_gate_active_frac'),
                train_s=tr['train_s'],
            ))
        agg = dict(task='admc2_3d_vep', model=mname, n_params=n_params)
        for k in per_seed[0].keys():
            vals = [s[k] for s in per_seed if s[k] is not None]
            agg[k] = round(float(np.mean(vals)), 4) if vals else None
        rows.append(agg)
        _save_all(out_dir, state)
        print(
            f"  {mname:26s} (p={n_params:5d}) | seq_r={agg['seq_r']} snv_r={agg['snv_r_all']} "
            f"(coupled={agg['snv_r_coupled']} slope={agg['snv_slope_coupled']} | mono={agg['snv_r_mono']}) | "
            f"neut={agg['neut_rms']} (flk={agg['flank_rms']} dst={agg['distant_rms']}) "
            f"gate_act={agg['dinuc_gate_active']} t={agg['train_s']}s",
            flush=True,
        )


# =====================================================================
# 2B: Existing Track 1 / Track 2 Benchmarks (PFMC2, FK, Real Yeast DREAM)
# =====================================================================

def make_track2b_model(name: str, out_dim: int, n_motifs: int, width: int) -> tuple[nn.Module, str]:
    use_comp = name.endswith('+comp')
    base = name[:-5] if use_comp else name
    max_dp = min(6, max(4, width - 2)) if width <= 11 else 8
    n_iters = 1

    if base == 'motif_3d_mono':
        m = MotifOccupancyNet(out_dim, n_motifs, width, mode='3d_learned', max_dp=max_dp, n_iters=n_iters)
    elif base == 'motif_3d_admc2_sparse':
        m = MotifOccupancyNet(
            out_dim, n_motifs, width, mode='3d_learned', max_dp=max_dp, n_iters=n_iters,
            use_admc2_dinuc=True, dinuc_sparse=True, dinuc_l1=2e-3, dinuc_l2=2e-3,
        )
    elif base == 'motif_3d_admc2_dense':
        m = MotifOccupancyNet(
            out_dim, n_motifs, width, mode='3d_learned', max_dp=max_dp, n_iters=n_iters,
            use_admc2_dinuc=True, dinuc_sparse=False, dinuc_l1=0.0, dinuc_l2=0.0,
        )
    elif base == 'motif_3d_probound_ns':
        m = MotifOccupancyNet(
            out_dim, n_motifs, width, mode='3d_learned', max_dp=max_dp, n_iters=n_iters,
            use_admc2_dinuc=False, use_probound_ns=True,
        )
    elif base == 'motif_3d_admc2_probound':
        m = MotifOccupancyNet(
            out_dim, n_motifs, width, mode='3d_learned', max_dp=max_dp, n_iters=n_iters,
            use_admc2_dinuc=True, dinuc_sparse=True, dinuc_l1=2e-3, dinuc_l2=2e-3, use_probound_ns=True,
        )
    elif base == 'multiscale_3d_w7_11':
        m = MultiScaleMotifOccupancyNet(
            out_dim, widths=(7, 11), motifs_per_scale=(n_motifs // 2, n_motifs - n_motifs // 2),
            mode='3d_learned', n_iters=1, use_admc2_dinuc=False, use_probound_ns=False,
        )
    elif base == 'multiscale_3d_admc2_probound':
        m = MultiScaleMotifOccupancyNet(
            out_dim, widths=(7, 11), motifs_per_scale=(n_motifs // 2, n_motifs - n_motifs // 2),
            mode='3d_learned', n_iters=1, use_admc2_dinuc=True, dinuc_sparse=True, use_probound_ns=True,
        )
    else:
        raise ValueError(f'Unknown Track 2B model: {name}')
    if use_comp:
        m = DinucCompWrapper(m, out_dim)
    return m, 'maxwarm'


def run_2b_existing_bundles(
    out_dir: Path,
    state: dict,
    work_dir: Path,
    pfmc2_dir: Path,
    suites: list[str],
    lr: float = 1.2e-2,
    resume: bool = True,
    device: torch.device | str = 'auto',
    eval_batch_size: int = 512,
    seeds_override: list[int] | None = None,
    epochs_override: int | None = None,
    max_new_models: int = 0,
) -> None:
    dev = resolve_device(device)
    all_specs = {
        'pfmc2': dict(
            name='pfmc2_3d_vep',
            bundle_dir=pfmc2_dir,
            n_motifs=24, width=14, epochs=epochs_override or 45, seeds=seeds_override or [101, 102], run_ism=False,
            models=['motif_3d_mono', 'motif_3d_admc2_sparse', 'motif_3d_admc2_dense', 'motif_3d_probound_ns'],
        ),
        'fk_dream': dict(
            name='feature_kept_dream_m48',
            bundle_dir=work_dir / 'feature_kept_dream',
            n_motifs=48, width=7, epochs=epochs_override or 40, seeds=seeds_override or [201, 202], run_ism=False,
            models=['motif_3d_admc2_sparse+comp', 'motif_3d_probound_ns+comp', 'motif_3d_admc2_probound+comp'],
        ),
        'fk_sahu': dict(
            name='feature_kept_sahu_m48',
            bundle_dir=work_dir / 'feature_kept_sahu',
            n_motifs=48, width=7, epochs=epochs_override or 40, seeds=seeds_override or [201, 202], run_ism=False,
            models=['motif_3d_admc2_sparse+comp', 'motif_3d_probound_ns+comp', 'motif_3d_admc2_probound+comp'],
        ),
        'yeast': dict(
            name='exp_dream_demo_m48',
            bundle_dir=work_dir / 'exp_dream_demo',
            n_motifs=48, width=11, epochs=epochs_override or 40, seeds=seeds_override or [201, 202], run_ism=True,
            models=[
                'motif_3d_admc2_sparse+comp',
                'motif_3d_probound_ns+comp',
                'motif_3d_admc2_probound+comp',
                'multiscale_3d_w7_11+comp',
                'multiscale_3d_admc2_probound+comp',
            ],
        ),
    }
    rows = state.setdefault('track_2b', [])
    done = {(r['task'], r['model']) for r in rows}
    n_ran = 0

    for sk in suites:
        if max_new_models > 0 and n_ran >= max_new_models:
            break
        if sk not in all_specs:
            continue
        sp = all_specs[sk]
        tname = sp['name']
        print(f'\n=== 2B: {tname} ===', flush=True)
        bundle = load_bundle(sp['bundle_dir'])
        x_tr, y_tr = _load_split(bundle, 'train')
        x_va, y_va = _load_split(bundle, 'val')
        y_mean = y_tr.mean(dim=0, keepdim=True)
        y_std = y_tr.std(dim=0, keepdim=True).clamp(min=1e-4)
        y_tr_n = (y_tr - y_mean) / y_std
        y_va_n = (y_va - y_mean) / y_std
        ym_np = y_mean.numpy().astype(np.float64)
        ys_np = y_std.numpy().astype(np.float64)
        ism_refs, ism_alts = _build_real_ism_panel(bundle) if sp['run_ism'] else ([], [])

        for mname in sp['models']:
            if max_new_models > 0 and n_ran >= max_new_models:
                break
            if resume and (tname, mname) in done:
                print(f'  {mname:34s} | skipped (cached)', flush=True)
                continue
            per_seed = []
            s_seq, s_var, s_ins, ism_deltas = [], [], [], []
            n_params = 0
            for sd in sp['seeds']:
                torch.manual_seed(sd)
                model, staged = make_track2b_model(mname, bundle.output_dim, sp['n_motifs'], sp['width'])
                n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                tr = train_one(
                    model, x_tr, y_tr_n, x_va, y_va_n, seed=sd, epochs=sp['epochs'], lr=lr,
                    staged_steric=staged, device=dev, eval_batch_size=eval_batch_size,
                )

                def predict_fn(seqs: list[str], _m=model) -> np.ndarray:
                    raw = predict_batched(_m, seqs, batch_size=eval_batch_size)
                    return raw * ys_np + ym_np

                ev = evaluate_native(bundle, predict_fn, predictor_name=f'{tname}_{mname}_s{sd}')
                ov = compute_overlap_clutter_corr(model, bundle, ev['raw']['var_deltas'])
                per_seed.append(dict(seed=sd, train=tr, eval_s=round(ev['runtime_s'], 3), scores=ev['scores'], overlap=ov))
                s_seq.append(ev['raw']['seq_preds'])
                s_var.append(ev['raw']['var_deltas'])
                s_ins.append(ev['raw']['ins_deltas'])
                if sp['run_ism']:
                    uniq_r = list(set(ism_refs))
                    r_map = dict(zip(uniq_r, predict_fn(uniq_r)))
                    alt_p = predict_fn(ism_alts)
                    ref_p = np.vstack([r_map[s] for s in ism_refs])
                    ism_deltas.append(alt_p - ref_p)

            ens = evaluate_ensemble_stability(bundle, s_seq, s_var, s_ins)
            row = _summarize_task(tname, mname, per_seed, ens, n_params)
            if sp['run_ism']:
                row.update(_compute_ism_stability(ism_deltas))
                d_rs = [s['scores']['seq_total']['redraws'].get('dinuc_full', {}).get('delta_r') for s in per_seed]
                d_rs = [v for v in d_rs if v is not None]
                row['dinuc_full_delta_r'] = round(float(np.mean(d_rs)), 4) if d_rs else None
            rows.append(row)
            n_ran += 1
            _save_all(out_dir, state)
            extra = (
                f" dinuc_dr={row.get('dinuc_full_delta_r')} ism_r={row.get('ism_cross_seed_r')} "
                f"ism_flip={row.get('ism_sign_flip_all')} top20_flip={row.get('ism_sign_flip_top20')}"
                if sp['run_ism']
                else ''
            )
            print(
                f"  {mname:34s} (p={n_params:5d}) | seq_r={row['seq_r']} snv_r={row['snv_r']} "
                f"slope={row['snv_slope']} neut={row['neut_rms']} (flk={row['flank_rms']} dst={row['distant_rms']}) "
                f"clt={row['clt_ratio']} mult={row['base_mult']} t={row['train_s']}s{extra}",
                flush=True,
            )


def main() -> None:
    p = argparse.ArgumentParser(description='Track 2: Sparse ADMC2 + ProBound NS + Multi-scale 3D Steric VEP')
    p.add_argument('--work-dir', type=Path, default=HERE / 'work' / 'track2_bundles')
    p.add_argument('--pfmc2-dir', type=Path, default=HERE / 'work' / 'pfmc2_3d_vep')
    p.add_argument('--out-dir', type=Path, default=HERE)
    p.add_argument('--suites', nargs='+', default=['2a', 'pfmc2', 'fk_dream', 'fk_sahu', 'yeast'])
    p.add_argument('--seeds-2a', type=int, nargs='+', default=[301, 302])
    p.add_argument('--epochs-2a', type=int, default=40)
    p.add_argument('--seeds-2b', type=int, nargs='+', default=None)
    p.add_argument('--epochs-2b', type=int, default=None)
    p.add_argument('--device', type=str, default='auto')
    p.add_argument('--eval-batch-size', type=int, default=512)
    p.add_argument('--max-new-models', type=int, default=0)
    p.add_argument('--no-resume', action='store_true')
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(args.device)
    print(f'[run_admc2_probound_vep] device={dev}' + (f' ({torch.cuda.get_device_name(dev)})' if dev.type == 'cuda' else ''), flush=True)

    out_json = args.out_dir / 'admc2_probound_vep_results.json'
    state = json.loads(out_json.read_text()) if (not args.no_resume and out_json.exists()) else dict(track_2a=[], track_2b=[])
    t0 = time.perf_counter()
    if '2a' in args.suites:
        run_2a_admc2_3d_vep(
            args.out_dir, state, seeds=args.seeds_2a, epochs=args.epochs_2a,
            resume=(not args.no_resume), device=dev, eval_batch_size=args.eval_batch_size,
        )
    sub_2b = [s for s in args.suites if s != '2a']
    if sub_2b:
        run_2b_existing_bundles(
            args.out_dir, state, args.work_dir, args.pfmc2_dir, suites=sub_2b,
            resume=(not args.no_resume), device=dev, eval_batch_size=args.eval_batch_size,
            seeds_override=args.seeds_2b, epochs_override=args.epochs_2b,
            max_new_models=args.max_new_models,
        )
    print(f'\nCompleted suites {args.suites} in {time.perf_counter() - t0:.1f}s.', flush=True)


if __name__ == '__main__':
    main()
