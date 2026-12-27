"""Priority 2C: Human GP5d Random Enhancer STARR-seq (Sahu et al. 2022, Zenodo 5101420).

Evaluates 3D-steric occupancy, sparse `.admc2` dinucleotides, and RC-symmetric 2nd steric-syntax
layers against capacity-matched `short_kmer_cnn` on real measured human GP5d random enhancers
(170-bp replicate-confirmed active enhancers GRE1&2 vs. real measured input library, NOT shuffles):
  - Train: up to 519,946 balanced 170-bp sequences (259,973 active + 259,973 input)
  - Val:   111,418 balanced sequences (55,709 + 55,709)
  - Test:  111,420 balanced sequences (55,710 + 55,710)

Reports held-out AUROC, AUPRC, dinucleotide-shuffle specificity drop on active human enhancers,
filter-overlap multiplicity (`base_mult`), and cross-seed 1-bp ISM stability across 512 real
human enhancer SNVs!
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from sklearn.metrics import average_precision_score, roc_auc_score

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
from schema import canon, dinucleotide_shuffle, split_bucket_from_canon  # noqa: E402

ALPHABET = 'ACGT'
LUT = np.full(128, 255, dtype=np.uint8)
LUT[ord('A')] = 0
LUT[ord('C')] = 1
LUT[ord('G')] = 2
LUT[ord('T')] = 3


def _iter_fasta_seqs(path: Path, seq_len: int = 170):
    cur: list[str] = []
    valid_set = set(ALPHABET)
    with gzip.open(path, 'rt') as f:
        for ln in f:
            if ln.startswith('>'):
                if cur:
                    s = ''.join(cur).upper()
                    if len(s) == seq_len and set(s) <= valid_set:
                        yield s
                    cur = []
            else:
                cur.append(ln.strip())
    if cur:
        s = ''.join(cur).upper()
        if len(s) == seq_len and set(s) <= valid_set:
            yield s


def load_sahu_canonical_splits(
    data_dir: Path,
    max_train_per_class: int,
    max_val_per_class: int,
    max_test_per_class: int,
    seq_len: int = 170,
    seed: int = 77001,
) -> dict[str, tuple[np.ndarray, np.ndarray, list[str]]]:
    """Pool Zenodo common_seqs splits (fixing Zenodo's alphabetical positive-file split bug)
    and re-split strictly by canonical sequence hash (0..6 train, 7 val, 8..9 test) with zero RC leakage."""
    pos_files = [data_dir / f'GP5d_ranEnh_GRE1and2_common_seqs_{sp}.fasta.gz' for sp in ('train', 'val', 'test')]
    neg_files = [data_dir / f'Input_for_common_seqs_{sp}.fasta.gz' for sp in ('train', 'val', 'test')]

    pos_canon: dict[str, str] = {}
    for pf in pos_files:
        for s in _iter_fasta_seqs(pf, seq_len=seq_len):
            pos_canon.setdefault(canon(s), s)

    neg_canon: dict[str, str] = {}
    for nf in neg_files:
        for s in _iter_fasta_seqs(nf, seq_len=seq_len):
            k = canon(s)
            if k in pos_canon:
                continue
            neg_canon.setdefault(k, s)

    buckets: dict[str, dict[int, list[str]]] = {
        'train': {0: [], 1: []},
        'val': {0: [], 1: []},
        'test': {0: [], 1: []},
    }
    for label, cmap in ((1, pos_canon), (0, neg_canon)):
        for s in cmap.values():
            b = split_bucket_from_canon(s)
            sp = 'train' if b < 7 else ('val' if b == 7 else 'test')
            buckets[sp][label].append(s)

    rng = np.random.default_rng(seed)
    caps = {'train': max_train_per_class, 'val': max_val_per_class, 'test': max_test_per_class}
    out = {}
    for sp in ('train', 'val', 'test'):
        pos_l = buckets[sp][1]
        neg_l = buckets[sp][0]
        m = min(len(pos_l), len(neg_l), caps[sp])
        pi = rng.choice(len(pos_l), size=m, replace=False) if m < len(pos_l) else np.arange(len(pos_l))
        ni = rng.choice(len(neg_l), size=m, replace=False) if m < len(neg_l) else np.arange(len(neg_l))
        pos_sel = [pos_l[int(i)] for i in pi]
        neg_sel = [neg_l[int(i)] for i in ni]
        all_s = pos_sel + neg_sel
        xs = np.empty((len(all_s), seq_len), dtype=np.uint8)
        for k, s in enumerate(all_s):
            xs[k] = LUT[np.frombuffer(s.encode('ascii'), dtype=np.uint8)]
        ys = np.concatenate([np.ones(m, dtype=np.float32), np.zeros(m, dtype=np.float32)], axis=0)
        out[sp] = (xs, ys, pos_sel[:512])
    return out


def u8_to_onehot(xb_u8: torch.Tensor) -> torch.Tensor:
    return F.one_hot(xb_u8.long(), num_classes=4).permute(0, 2, 1).to(torch.float32)


@torch.no_grad()
def predict_logits_u8(model: nn.Module, x_u8: np.ndarray, dev: torch.device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(x_u8), batch_size):
        xb = u8_to_onehot(torch.as_tensor(x_u8[i:i + batch_size], device=dev))
        outs.append(model(xb).squeeze(-1).detach().cpu().numpy().astype(np.float64))
    return np.concatenate(outs, axis=0)


def make_sahu_model(name: str, n_motifs: int = 96) -> tuple[nn.Module, str]:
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
        raise ValueError(f'Unknown Sahu model: {name}')
    if use_comp:
        m = DinucCompWrapper(m, 1)
    return m, st


def train_sahu_bce(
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
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            if hasattr(model, 'regularization_loss'):
                loss = loss + model.regularization_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        if ep == epochs or ep % max(1, epochs // 8) == 0 or ep <= 3:
            vl = predict_logits_u8(model, x_va, dev, batch_size=512)
            vl_t = torch.as_tensor(vl, dtype=torch.float32)
            v_bce = float(F.binary_cross_entropy_with_logits(vl_t, torch.from_numpy(y_va)).item())
            if v_bce < best_val:
                best_val = v_bce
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
    return dict(train_s=round(time.perf_counter() - t0, 2), best_val_bce=round(best_val, 5), best_epoch=best_ep)


def _build_ism_u8(pos_raw: list[str], n_loci: int = 64, snvs_per_locus: int = 8, seed: int = 9912) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    refs, alts = [], []
    for s in pos_raw[:n_loci]:
        L = len(s)
        for pos in rng.choice(L, size=snvs_per_locus, replace=False):
            pi = int(pos)
            rb = s[pi]
            ab = ALPHABET[(ALPHABET.index(rb) + 1 + int(rng.integers(3))) % 4]
            refs.append(s)
            alts.append(s[:pi] + ab + s[pi + 1:])
    r_arr = np.stack([LUT[np.frombuffer(s.encode('ascii'), dtype=np.uint8)] for s in refs], axis=0)
    a_arr = np.stack([LUT[np.frombuffer(s.encode('ascii'), dtype=np.uint8)] for s in alts], axis=0)
    return r_arr, a_arr


def _save_state(out_dir: Path, meta: dict, rows: list[dict], details: dict) -> None:
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    (out_dir / 'p2_sahu_starrseq_results.json').write_text(json.dumps(dict(
        **meta, peak_rss_mb=round(peak_mb, 1), summary_table=rows, runs=details,
    ), indent=2))
    if rows:
        fnames: list[str] = []
        for r in rows:
            for k in r.keys():
                if k not in fnames:
                    fnames.append(k)
        with (out_dir / 'p2_sahu_starrseq_results.tsv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fnames, delimiter='\t')
            w.writeheader()
            w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description='Priority 2C: Human GP5d random enhancer STARR-seq (Sahu et al. 2022)')
    p.add_argument('--sahu-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--max-train-per-class', type=int, default=100000)
    p.add_argument('--max-val-per-class', type=int, default=16000)
    p.add_argument('--max-test-per-class', type=int, default=25000)
    p.add_argument('--epochs', type=int, default=16)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--lr', type=float, default=6e-3)
    p.add_argument('--n-motifs', type=int, default=96)
    p.add_argument('--seeds', type=int, nargs='+', default=[601, 602, 603])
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
    print(f'[run_p2_sahu_starrseq] device={dev}' + (f' ({torch.cuda.get_device_name(dev)})' if dev.type == 'cuda' else ''), flush=True)

    splits = load_sahu_canonical_splits(
        args.sahu_dir,
        max_train_per_class=args.max_train_per_class,
        max_val_per_class=args.max_val_per_class,
        max_test_per_class=args.max_test_per_class,
    )
    x_tr, y_tr, _ = splits['train']
    x_va, y_va, _ = splits['val']
    x_te, y_te, pos_raw = splits['test']
    print(f'Loaded canonical-hash GP5d STARR-seq: train={len(x_tr)}, val={len(x_va)}, test={len(x_te)}', flush=True)

    # Dinuc-shuffled active test enhancers for motif-specificity control
    rng = np.random.default_rng(77112)
    pos_512 = pos_raw[:512]
    x_pos_512 = np.stack([LUT[np.frombuffer(s.encode('ascii'), dtype=np.uint8)] for s in pos_512], axis=0)
    x_shuf_512 = np.stack([
        LUT[np.frombuffer(dinucleotide_shuffle(s, rng).encode('ascii'), dtype=np.uint8)] for s in pos_512
    ], axis=0)
    ism_ref, ism_alt = _build_ism_u8(pos_raw, n_loci=64, snvs_per_locus=8)

    meta = dict(
        n_train=len(x_tr), n_val=len(x_va), n_test=len(x_te),
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        n_motifs=args.n_motifs, seeds=args.seeds, device=str(dev),
    )

    out_json = args.out_dir / 'p2_sahu_starrseq_results.json'
    details: dict = {}
    rows: list[dict] = []
    if args.resume and out_json.exists():
        prev = json.loads(out_json.read_text())
        details = prev.get('runs', {})
        rows = prev.get('summary_table', [])
    done_models = {r['model'] for r in rows}

    for mname in args.models:
        if args.resume and mname in done_models:
            print(f'[sahu_gp5d | {mname:32s}] skipped (cached)', flush=True)
            continue
        per_seed = []
        ism_deltas = []
        n_params = 0
        for sd in args.seeds:
            model, staged = make_sahu_model(mname, n_motifs=args.n_motifs)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            tr_info = train_sahu_bce(
                model, x_tr, y_tr, x_va, y_va, seed=sd, epochs=args.epochs,
                batch_size=args.batch_size, lr=args.lr, staged_steric=staged, dev=dev,
            )
            logits = predict_logits_u8(model, x_te, dev, batch_size=512)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
            auroc = float(roc_auc_score(y_te, probs))
            auprc = float(average_precision_score(y_te, probs))

            # Motif specificity: active vs dinucleotide-shuffled active AUROC & prob drop
            l_pos = predict_logits_u8(model, x_pos_512, dev, batch_size=256)
            l_shuf = predict_logits_u8(model, x_shuf_512, dev, batch_size=256)
            p_pos = 1.0 / (1.0 + np.exp(-np.clip(l_pos, -30.0, 30.0)))
            p_shuf = 1.0 / (1.0 + np.exp(-np.clip(l_shuf, -30.0, 30.0)))
            dinuc_auroc = float(roc_auc_score(
                np.concatenate([np.ones(len(p_pos)), np.zeros(len(p_shuf))]),
                np.concatenate([p_pos, p_shuf]),
            ))
            dinuc_pdrop = float(np.mean(p_shuf - p_pos))

            # 1-bp ISM deltas on 512 real human active enhancers
            d_ism = predict_logits_u8(model, ism_alt, dev, batch_size=256) - predict_logits_u8(model, ism_ref, dev, batch_size=256)
            ism_deltas.append(d_ism)

            with torch.no_grad():
                x_diag = u8_to_onehot(torch.as_tensor(x_pos_512[:256], device=dev))
                ov = model.overlap_diagnostics(x_diag)
            base_mult = round(float(ov['mean_base_multiplicity']), 3)
            gate_act = round(float(ov['dinuc_gate_active_frac']), 4) if 'dinuc_gate_active_frac' in ov else None

            per_seed.append(dict(
                seed=sd, train=tr_info,
                auroc=round(auroc, 4), auprc=round(auprc, 4),
                dinuc_spec_auroc=round(dinuc_auroc, 4), dinuc_pdrop=round(dinuc_pdrop, 4),
                base_mult=base_mult, gate_act=gate_act,
            ))
            if dev.type == 'cuda':
                del model
                torch.cuda.empty_cache()

        pair_r = []
        for i in range(len(ism_deltas)):
            for j in range(i + 1, len(ism_deltas)):
                pair_r.append(float(pearsonr(ism_deltas[i], ism_deltas[j])[0]))
        ens_d = np.mean(ism_deltas, axis=0)
        top_n = max(1, len(ens_d) // 5)
        top_idx = np.argsort(-np.abs(ens_d))[:top_n]
        flips_all = sum(1 for k in range(len(ens_d)) if len({int(np.sign(d[k])) for d in ism_deltas if abs(d[k]) > 1e-12}) > 1)
        flips_top = sum(1 for k in top_idx if len({int(np.sign(d[k])) for d in ism_deltas if abs(d[k]) > 1e-12}) > 1)

        gvals = [s['gate_act'] for s in per_seed if s['gate_act'] is not None]
        agg = dict(
            task='sahu_gp5d_starrseq',
            n_train=len(x_tr),
            model=mname,
            n_params=n_params,
            auroc=round(float(np.mean([s['auroc'] for s in per_seed])), 4),
            auprc=round(float(np.mean([s['auprc'] for s in per_seed])), 4),
            dinuc_spec_auroc=round(float(np.mean([s['dinuc_spec_auroc'] for s in per_seed])), 4),
            dinuc_pdrop=round(float(np.mean([s['dinuc_pdrop'] for s in per_seed])), 4),
            base_mult=round(float(np.mean([s['base_mult'] for s in per_seed])), 3),
            gate_act=round(float(np.mean(gvals)), 4) if gvals else None,
            ism_xseed_r=round(float(np.mean(pair_r)), 4) if pair_r else None,
            ism_flip_all=round(float(flips_all / len(ens_d)), 4),
            ism_flip_top20=round(float(flips_top / top_n), 4),
            train_s=round(float(np.mean([s['train']['train_s'] for s in per_seed])), 2),
        )
        rows.append(agg)
        details[mname] = dict(summary=agg, per_seed=per_seed)
        _save_state(args.out_dir, meta, rows, details)
        print(
            f"[sahu_gp5d | {mname:32s}] (p={n_params:6d}) "
            f"AUROC={agg['auroc']} AUPRC={agg['auprc']} dinuc_AUC={agg['dinuc_spec_auroc']} "
            f"mult={agg['base_mult']} ism_r={agg['ism_xseed_r']} top20_flip={agg['ism_flip_top20']} "
            f"t={agg['train_s']}s",
            flush=True,
        )

    print(f'Completed Priority 2C Sahu GP5d STARR-seq. Saved {args.out_dir / "p2_sahu_starrseq_results.tsv"}', flush=True)


if __name__ == '__main__':
    main()
