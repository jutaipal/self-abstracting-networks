"""Priority 2B: Official DREAM 2022 Yeast Promoters & Measured Paired SNVs (Zenodo 10633252).

Evaluates 3D-steric occupancy, sparse `.admc2` dinucleotides, and RC-symmetric 2nd steric-syntax
layers against capacity-matched `short_kmer_cnn` on official DREAM 2022 training scales (e.g.
n_train=50k and n_train=500k+ intact 110-bp promoters) using the EXACT official private test split
from `Evaluation.ipynb`:
  - `final_all` (62,058 sequences), `final_random` (5,616), `final_yeast` (370),
    `final_challenging` (1,758), `final_high` (872), `final_low` (898)
  - `final_SNVs` (39,904 real measured 1-bp SNV pairs!)
  - `final_motif_perturbation` (2,959 measured motif perturbation pairs!)
  - `final_motif_tiling` (2,361 measured motif tiling pairs!)
  - Plus filter-overlap multiplicity (`base_mult`), dinucleotide-shuffle drop, and cross-seed SNV
    sign-flip stability!

Saves incremental JSON/TSV after every model and supports `--resume`.
"""
from __future__ import annotations

import argparse
import csv
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
VEP_DIR = HERE.parent
for d in (str(VEP_DIR), str(HERE)):
    if d not in sys.path:
        sys.path.insert(0, d)

from models_overlap import (  # noqa: E402
    DinucCompWrapper,
    MotifOccupancyNet,
    ShortKmerCNN,
    resolve_device,
)
from schema import dinucleotide_shuffle  # noqa: E402

LUT = np.full(128, 255, dtype=np.uint8)
LUT[ord('A')] = 0
LUT[ord('C')] = 1
LUT[ord('G')] = 2
LUT[ord('T')] = 3


def encode_seqs_u8(seqs: list[str], seq_len: int = 110) -> np.ndarray:
    arr = np.empty((len(seqs), seq_len), dtype=np.uint8)
    for i, s in enumerate(seqs):
        arr[i] = LUT[np.frombuffer(s.encode('ascii'), dtype=np.uint8)]
    return arr


def load_dream_split_u8(path: Path, max_seqs: int, seq_len: int = 110) -> tuple[np.ndarray, np.ndarray]:
    """Stream intact `seq_len`-bp ACGT sequences into compact uint8 array + float32 labels."""
    xs = np.empty((max_seqs, seq_len), dtype=np.uint8)
    ys = np.empty((max_seqs,), dtype=np.float32)
    n = 0
    with path.open('r') as f:
        for ln in f:
            parts = ln.rstrip('\r\n').split('\t')
            if len(parts) < 2:
                continue
            s = parts[0].strip().upper()
            if len(s) != seq_len:
                continue
            enc = LUT[np.frombuffer(s.encode('ascii'), dtype=np.uint8)]
            if (enc > 3).any():
                continue
            xs[n] = enc
            ys[n] = float(parts[1])
            n += 1
            if n >= max_seqs:
                break
    return xs[:n], ys[:n]


def load_official_test_and_subsets(dream_dir: Path) -> dict:
    """Load official DREAM 2022 private test set & pair indices matching Evaluation.ipynb."""
    test_path = dream_dir / 'filtered_test_data_with_MAUDE_expression.txt'
    seqs, exps = [], []
    with test_path.open('r') as f:
        for ln in f:
            parts = ln.rstrip('\r\n').split('\t')
            seqs.append(parts[0].strip().upper())
            exps.append(float(parts[1]))
    y_gt = np.asarray(exps, dtype=np.float64)
    x_test = encode_seqs_u8(seqs, seq_len=110)

    sub_dir = dream_dir / 'test_subset_ids'
    pub_dir = dream_dir / 'public_leaderboard_ids'

    def _read_single(fname: str) -> list[int]:
        with (sub_dir / fname).open('r', newline='') as f:
            return sorted({int(r['pos']) for r in csv.DictReader(f)})

    def _read_pairs(fname: str) -> list[tuple[int, int]]:
        with (sub_dir / fname).open('r', newline='') as f:
            return sorted({(int(r['alt_pos']), int(r['ref_pos'])) for r in csv.DictReader(f)})

    high = _read_single('high_exp_seqs.csv')
    low = _read_single('low_exp_seqs.csv')
    yeast = _read_single('yeast_seqs.csv')
    rand = _read_single('all_random_seqs.csv')
    chall = _read_single('challenging_seqs.csv')
    snvs = _read_pairs('all_SNVs_seqs.csv')
    mpert = _read_pairs('motif_perturbation.csv')
    mtile = _read_pairs('motif_tiling_seqs.csv')

    def _pub_single(fname: str) -> list[int]:
        return [int(k) for k in json.loads((pub_dir / fname).read_text()).keys()]

    def _pub_pairs(fname: str) -> set[tuple[int, int]]:
        return {
            (int(k.split(',')[0]), int(k.split(',')[1]))
            for k in json.loads((pub_dir / fname).read_text()).keys()
        }

    pub_singles = (
        _pub_single('high_exp_indices.json')
        + _pub_single('low_exp_indices.json')
        + _pub_single('yeast_exp_indices.json')
        + _pub_single('random_exp_indices.json')
        + _pub_single('challenging_exp_indices.json')
    )
    pub_snvs = _pub_pairs('SNVs_exp_indices.json')
    pub_mpert = _pub_pairs('motif_perturbation_exp_indices.json')
    pub_mtile = _pub_pairs('motif_tiling_exp_indices.json')
    pub_double_all = pub_snvs | pub_mpert | pub_mtile
    pub_idx = set(pub_singles)
    for a, b in pub_double_all:
        pub_idx.add(a)
        pub_idx.add(b)

    subsets = dict(
        final_all=[i for i in range(len(y_gt)) if i not in pub_idx],
        final_high=[i for i in high if i not in pub_idx],
        final_low=[i for i in low if i not in pub_idx],
        final_yeast=[i for i in yeast if i not in pub_idx],
        final_random=[i for i in rand if i not in pub_idx],
        final_challenging=[i for i in chall if i not in pub_idx],
        final_SNVs=[p for p in snvs if p not in pub_double_all],
        final_motif_perturbation=[p for p in mpert if p not in pub_double_all],
        final_motif_tiling=[p for p in mtile if p not in pub_double_all],
    )

    # Also prepare 512 dinucleotide-shuffled versions of final_random test sequences for specificity check.
    rng = np.random.default_rng(68229)
    rd_idx = subsets['final_random'][:512]
    rd_seqs = [dinucleotide_shuffle(seqs[i], rng) for i in rd_idx]
    x_rd = encode_seqs_u8(rd_seqs, seq_len=110)

    return dict(x_test=x_test, y_gt=y_gt, subsets=subsets, rd_idx=rd_idx, x_rd=x_rd)


def eval_dream_official(preds: np.ndarray, y_gt: np.ndarray, subsets: dict) -> dict:
    """Exact official DREAM 2022 private leaderboard scoring."""
    def _corr(idxs: list[int]) -> tuple[float, float]:
        yt = y_gt[idxs]
        yp = preds[idxs]
        return float(pearsonr(yt, yp)[0]), float(spearmanr(yt, yp)[0])

    def _dcorr(pairs: list[tuple[int, int]]) -> tuple[float, float, np.ndarray, np.ndarray]:
        a = np.array([p[0] for p in pairs], dtype=np.int64)
        b = np.array([p[1] for p in pairs], dtype=np.int64)
        dt = y_gt[b] - y_gt[a]
        dp = preds[b] - preds[a]
        return float(pearsonr(dt, dp)[0]), float(spearmanr(dt, dp)[0]), dt, dp

    r_all, rho_all = _corr(subsets['final_all'])
    r_hi, rho_hi = _corr(subsets['final_high'])
    r_lo, rho_lo = _corr(subsets['final_low'])
    r_ye, rho_ye = _corr(subsets['final_yeast'])
    r_ra, rho_ra = _corr(subsets['final_random'])
    r_ch, rho_ch = _corr(subsets['final_challenging'])
    r_snv, rho_snv, dt_snv, dp_snv = _dcorr(subsets['final_SNVs'])
    r_mp, rho_mp, _, _ = _dcorr(subsets['final_motif_perturbation'])
    r_mt, rho_mt, _, _ = _dcorr(subsets['final_motif_tiling'])

    pearson_score = (
        r_all**2 + 0.3 * r_hi**2 + 0.3 * r_lo**2 + 0.3 * r_ye**2
        + 0.3 * r_ra**2 + 0.5 * r_ch**2 + 1.25 * r_snv**2
        + 0.3 * r_mp**2 + 0.4 * r_mt**2
    ) / 4.65
    spearman_score = (
        rho_all + 0.3 * rho_hi + 0.3 * rho_lo + 0.3 * rho_ye
        + 0.3 * rho_ra + 0.5 * rho_ch + 1.25 * rho_snv
        + 0.3 * rho_mp + 0.4 * rho_mt
    ) / 4.65

    # Stratified SNV metrics: strong measured SNVs (|dt| >= p90) vs near-neutral SNVs (|dt| <= p25)
    abs_dt = np.abs(dt_snv)
    hi_mask = abs_dt >= np.percentile(abs_dt, 90)
    lo_mask = abs_dt <= np.percentile(abs_dt, 25)
    snv_top10_conc = float(np.mean(np.sign(dp_snv[hi_mask]) == np.sign(dt_snv[hi_mask])))
    snv_top10_r = float(pearsonr(dt_snv[hi_mask], dp_snv[hi_mask])[0])
    # Scale-normalized near-neutral clutter: RMS(dp on near-neutral) / RMS(dp on strong SNVs)
    snv_neut_to_strong = float(
        np.sqrt(np.mean(dp_snv[lo_mask] ** 2)) / max(np.sqrt(np.mean(dp_snv[hi_mask] ** 2)), 1e-9)
    )

    return dict(
        pearson_score=round(pearson_score, 4),
        spearman_score=round(spearman_score, 4),
        all_r=round(r_all, 4),
        all_rho=round(rho_all, 4),
        random_r=round(r_ra, 4),
        yeast_r=round(r_ye, 4),
        challenging_r=round(r_ch, 4),
        high_r=round(r_hi, 4),
        low_r=round(r_lo, 4),
        snv_r=round(r_snv, 4),
        snv_rho=round(rho_snv, 4),
        motif_pert_r=round(r_mp, 4),
        motif_tile_r=round(r_mt, 4),
        snv_top10_conc=round(snv_top10_conc, 4),
        snv_top10_r=round(snv_top10_r, 4),
        snv_neut_to_strong=round(snv_neut_to_strong, 4),
    ), dp_snv


def make_dream_model(name: str, n_motifs: int = 96) -> tuple[nn.Module, str]:
    use_comp = name.endswith('+comp')
    base = name[:-5] if use_comp else name
    if base == 'short_kmer_cnn_c48':
        m, st = ShortKmerCNN(out_dim=1, channels=48, kernel_size=5), 'none'
    elif base == 'short_kmer_cnn_c128':
        m, st = ShortKmerCNN(out_dim=1, channels=128, kernel_size=5), 'none'
    elif base == 'motif_within_max':
        m, st = MotifOccupancyNet(out_dim=1, n_motifs=n_motifs, width=11, mode='within_max'), 'none'
    elif base == 'motif_3d_learned':
        m, st = MotifOccupancyNet(out_dim=1, n_motifs=n_motifs, width=11, mode='3d_learned', max_dp=6, n_iters=1), 'maxwarm'
    elif base == 'motif_3d_admc2_sparse':
        m, st = MotifOccupancyNet(
            out_dim=1, n_motifs=n_motifs, width=11, mode='3d_learned', max_dp=6, n_iters=1,
            use_admc2_dinuc=True, dinuc_sparse=True, dinuc_l1=5e-3, dinuc_l2=5e-3,
        ), 'maxwarm'
    elif base == 'motif_3d_w7_steric_syntax':
        m, st = MotifOccupancyNet(
            out_dim=1, n_motifs=n_motifs, width=7, mode='3d_learned', max_dp=5, n_iters=1,
            use_steric_syntax=True, syntax_channels=64, syntax_kernel=9,
        ), 'maxwarm'
    elif base == 'motif_3d_w7_admc2_syntax':
        m, st = MotifOccupancyNet(
            out_dim=1, n_motifs=n_motifs, width=7, mode='3d_learned', max_dp=5, n_iters=1,
            use_admc2_dinuc=True, dinuc_sparse=True, dinuc_l1=5e-3, dinuc_l2=5e-3,
            use_steric_syntax=True, syntax_channels=64, syntax_kernel=9,
        ), 'maxwarm'
    else:
        raise ValueError(f'Unknown DREAM model: {name}')
    if use_comp:
        m = DinucCompWrapper(m, 1)
    return m, st


def u8_to_onehot(xb_u8: torch.Tensor) -> torch.Tensor:
    return F.one_hot(xb_u8.long(), num_classes=4).permute(0, 2, 1).to(torch.float32)


@torch.no_grad()
def predict_u8(model: nn.Module, x_u8: np.ndarray, dev: torch.device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(x_u8), batch_size):
        xb = u8_to_onehot(torch.as_tensor(x_u8[i:i + batch_size], device=dev))
        outs.append(model(xb).squeeze(-1).detach().cpu().numpy().astype(np.float64))
    return np.concatenate(outs, axis=0)


def train_dream_u8(
    model: nn.Module,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    staged_steric: str,
    dev: torch.device,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_val = float('inf')
    best_ep = 0
    best_state = None
    n = len(x_tr)
    warm_ep = max(2, epochs // 3)
    ramp_ep = max(2, epochs // 3)
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    x_tr_t = torch.from_numpy(x_tr)
    y_tr_t = torch.from_numpy(y_tr)

    for ep in range(1, epochs + 1):
        if staged_steric == 'maxwarm':
            if ep <= warm_ep:
                model.warmup_within_max = True
                model.clash_scale = 0.0
            else:
                model.warmup_within_max = False
                model.clash_scale = min(1.0, (ep - warm_ep) / float(ramp_ep))
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb = u8_to_onehot(x_tr_t[idx].to(dev, non_blocking=True))
            yb = y_tr_t[idx].to(dev, non_blocking=True).unsqueeze(-1)
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(xb), yb)
            if hasattr(model, 'regularization_loss'):
                loss = loss + model.regularization_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        if ep == epochs or ep % max(1, epochs // 10) == 0 or ep <= 4:
            vp = predict_u8(model, x_va, dev, batch_size=512)
            v_mse = float(np.mean((vp - y_va) ** 2))
            if v_mse < best_val:
                best_val = v_mse
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if staged_steric == 'maxwarm':
        model.warmup_within_max = False
        model.clash_scale = 1.0
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    return dict(
        train_s=round(time.perf_counter() - t0, 2),
        best_val_mse=round(best_val, 5),
        best_epoch=best_ep,
    )


def _save_state(out_dir: Path, meta: dict, rows: list[dict], details: dict) -> None:
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    (out_dir / 'p2_dream_official_results.json').write_text(json.dumps(dict(
        **meta, peak_rss_mb=round(peak_mb, 1), summary_table=rows, runs=details,
    ), indent=2))
    if rows:
        fnames: list[str] = []
        for r in rows:
            for k in r.keys():
                if k not in fnames:
                    fnames.append(k)
        with (out_dir / 'p2_dream_official_results.tsv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fnames, delimiter='\t')
            w.writeheader()
            w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description='Priority 2B: Official DREAM 2022 yeast + measured paired SNVs')
    p.add_argument('--dream-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--n-train-list', type=int, nargs='+', default=[50000, 500000])
    p.add_argument('--n-val', type=int, default=32768)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--lr', type=float, default=8e-3)
    p.add_argument('--n-motifs', type=int, default=96)
    p.add_argument('--seeds', type=int, nargs='+', default=[501, 502, 503])
    p.add_argument('--device', type=str, default='auto')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--models', nargs='+', default=[
        'short_kmer_cnn_c48',
        'short_kmer_cnn_c128',
        'motif_within_max+comp',
        'motif_3d_learned+comp',
        'motif_3d_admc2_sparse+comp',
        'motif_3d_w7_steric_syntax+comp',
        'motif_3d_w7_admc2_syntax+comp',
    ])
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(args.device)
    print(f'[run_p2_dream_official] device={dev}' + (f' ({torch.cuda.get_device_name(dev)})' if dev.type == 'cuda' else ''), flush=True)

    test_pack = load_official_test_and_subsets(args.dream_dir)
    print(
        f"Loaded official DREAM 2022 test: {len(test_pack['y_gt'])} seqs, "
        f"final_all={len(test_pack['subsets']['final_all'])}, "
        f"final_SNVs={len(test_pack['subsets']['final_SNVs'])}, "
        f"motif_pert={len(test_pack['subsets']['final_motif_perturbation'])}, "
        f"motif_tile={len(test_pack['subsets']['final_motif_tiling'])}",
        flush=True,
    )

    max_tr = max(args.n_train_list)
    print(f'Streaming up to {max_tr} train and {args.n_val} val intact 110-bp promoters...', flush=True)
    x_tr_all, y_tr_all = load_dream_split_u8(args.dream_dir / 'train.txt', max_tr)
    x_va, y_va = load_dream_split_u8(args.dream_dir / 'val.txt', args.n_val)
    print(f'Loaded train={len(x_tr_all)}, val={len(x_va)}', flush=True)

    meta = dict(
        n_train_list=args.n_train_list, n_val=len(x_va), epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, n_motifs=args.n_motifs,
        seeds=args.seeds, device=str(dev),
    )

    out_json = args.out_dir / 'p2_dream_official_results.json'
    details: dict = {}
    rows: list[dict] = []
    if args.resume and out_json.exists():
        prev = json.loads(out_json.read_text())
        details = prev.get('runs', {})
        rows = prev.get('summary_table', [])
    done_keys = {(r['scale'], r['model']) for r in rows}

    for n_tr in args.n_train_list:
        scale_tag = f'n{n_tr // 1000}k'
        x_tr = x_tr_all[:n_tr]
        y_tr = y_tr_all[:n_tr]
        ym = float(y_tr.mean())
        ys = max(float(y_tr.std()), 1e-4)
        y_tr_n = ((y_tr - ym) / ys).astype(np.float32)
        y_va_n = ((y_va - ym) / ys).astype(np.float32)
        ep_use = args.epochs if n_tr <= 100000 else max(10, args.epochs // 2)

        for mname in args.models:
            if args.resume and (scale_tag, mname) in done_keys:
                print(f'[{scale_tag:6s} | {mname:32s}] skipped (cached)', flush=True)
                continue
            per_seed = []
            snv_deltas_list = []
            n_params = 0
            for sd in args.seeds:
                model, staged = make_dream_model(mname, n_motifs=args.n_motifs)
                n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                tr_info = train_dream_u8(
                    model, x_tr, y_tr_n, x_va, y_va_n, seed=sd, epochs=ep_use,
                    batch_size=args.batch_size, lr=args.lr, staged_steric=staged, dev=dev,
                )
                preds = predict_u8(model, test_pack['x_test'], dev, batch_size=512) * ys + ym
                scores, dp_snv = eval_dream_official(preds, test_pack['y_gt'], test_pack['subsets'])
                snv_deltas_list.append(dp_snv)

                # Dinuc shuffle specificity drop on 512 final_random seqs
                rd_preds = predict_u8(model, test_pack['x_rd'], dev, batch_size=512) * ys + ym
                orig_r = float(pearsonr(test_pack['y_gt'][test_pack['rd_idx']], preds[test_pack['rd_idx']])[0])
                shuf_r = float(pearsonr(test_pack['y_gt'][test_pack['rd_idx']], rd_preds)[0])
                dinuc_dr = round(shuf_r - orig_r, 4)

                # Filter overlap multiplicity on 512 random test seqs
                with torch.no_grad():
                    x_diag = u8_to_onehot(torch.as_tensor(test_pack['x_test'][test_pack['rd_idx'][:256]], device=dev))
                    ov = model.overlap_diagnostics(x_diag)
                base_mult = round(float(ov['mean_base_multiplicity']), 3)
                gate_act = round(float(ov['dinuc_gate_active_frac']), 4) if 'dinuc_gate_active_frac' in ov else None

                per_seed.append(dict(
                    seed=sd, train=tr_info, scores=scores,
                    dinuc_full_delta_r=dinuc_dr, base_mult=base_mult, gate_act=gate_act,
                ))
                if dev.type == 'cuda':
                    del model
                    torch.cuda.empty_cache()

            # Cross-seed SNV correlation & sign flip on top-10% predicted SNVs
            pair_r = []
            for i in range(len(snv_deltas_list)):
                for j in range(i + 1, len(snv_deltas_list)):
                    pair_r.append(float(pearsonr(snv_deltas_list[i], snv_deltas_list[j])[0]))
            ens_dp = np.mean(snv_deltas_list, axis=0)
            top_n = max(1, len(ens_dp) // 10)
            top_idx = np.argsort(-np.abs(ens_dp))[:top_n]
            flips = sum(
                1 for k in top_idx
                if len({int(np.sign(d[k])) for d in snv_deltas_list if abs(d[k]) > 1e-12}) > 1
            )

            agg = dict(
                scale=scale_tag,
                n_train=n_tr,
                epochs=ep_use,
                model=mname,
                n_params=n_params,
            )
            for k in per_seed[0]['scores'].keys():
                agg[k] = round(float(np.mean([s['scores'][k] for s in per_seed])), 4)
            agg['dinuc_dr'] = round(float(np.mean([s['dinuc_full_delta_r'] for s in per_seed])), 4)
            agg['base_mult'] = round(float(np.mean([s['base_mult'] for s in per_seed])), 3)
            gvals = [s['gate_act'] for s in per_seed if s['gate_act'] is not None]
            agg['gate_act'] = round(float(np.mean(gvals)), 4) if gvals else None
            agg['snv_xseed_r'] = round(float(np.mean(pair_r)), 4) if pair_r else None
            agg['snv_top10_flip'] = round(float(flips / top_n), 4)
            agg['train_s'] = round(float(np.mean([s['train']['train_s'] for s in per_seed])), 2)

            rows.append(agg)
            details[f'{scale_tag}__{mname}'] = dict(summary=agg, per_seed=per_seed)
            _save_state(args.out_dir, meta, rows, details)
            print(
                f"[{scale_tag:6s} | {mname:32s}] (p={n_params:6d}) "
                f"P_sc={agg['pearson_score']} S_sc={agg['spearman_score']} "
                f"all_r={agg['all_r']} snv_r={agg['snv_r']} mpert={agg['motif_pert_r']} "
                f"mtile={agg['motif_tile_r']} neut/str={agg['snv_neut_to_strong']} "
                f"mult={agg['base_mult']} xseed={agg['snv_xseed_r']} t={agg['train_s']}s",
                flush=True,
            )

    print(f'Completed Priority 2B DREAM 2022 official. Saved {args.out_dir / "p2_dream_official_results.tsv"}', flush=True)


if __name__ == '__main__':
    main()
