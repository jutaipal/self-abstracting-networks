"""Pure sequence-to-activity dilated residual CNN trained on genint-PFMC2 data (zero motif or 3D priors)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from genint_pfmc2.genint_pfmc2 import (
    build_clean_3d_kernels,
    calibrate_thresholds,
    export_genint_tsv,
    generate_dataset,
    load_panel,
    save_panel_metadata,
    score_sequences_boltzmann,
)


class DilatedResBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.05):
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        return F.gelu(x + h)


class RegulatoryDilatedCNN(nn.Module):
    """Reverse-complement-averaged dilated residual CNN for scalar regulatory activity prediction.

    Architecture:
      - Stem: Conv1d(4 -> C, k=15) + BN + GELU (covers all 8-14 bp motifs)
      - 4 dilated residual blocks (dilations 1, 2, 4, 8; k=5) -> receptive field > 60 bp
      - Pointwise projection -> 1 + sum pool over positions -> scalar activity y_hat
    Zero motif weights, zero 3D coordinates, zero steric kernel inside the network.
    """

    def __init__(self, channels: int = 48, stem_kernel: int = 15, dropout: float = 0.05):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(4, channels, kernel_size=stem_kernel, padding=stem_kernel // 2),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            DilatedResBlock(channels, kernel_size=5, dilation=1, dropout=dropout),
            DilatedResBlock(channels, kernel_size=5, dilation=2, dropout=dropout),
            DilatedResBlock(channels, kernel_size=5, dilation=4, dropout=dropout),
            DilatedResBlock(channels, kernel_size=5, dilation=8, dropout=dropout),
        )
        self.head = nn.Sequential(
            nn.Conv1d(channels, channels // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(channels // 2, 1, kernel_size=1),
        )
        self.out_bias = nn.Parameter(torch.zeros(1))

    def _forward_single(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.blocks(h)
        pos_out = self.head(h).squeeze(1)  # (B, L)
        return pos_out.sum(dim=1) + self.out_bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Exact reverse-complement symmetry: RC(x) reverses both base (A<->T, C<->G) and length axes.
        x_rc = torch.flip(x, dims=[1, 2])
        return 0.5 * (self._forward_single(x) + self._forward_single(x_rc))


def seqs_to_onehot_tensor(seqs: np.ndarray) -> torch.Tensor:
    oh = np.eye(4, dtype=np.float32)[seqs]  # (N, L, 4)
    return torch.from_numpy(np.transpose(oh, (0, 2, 1)).copy())  # (N, 4, L)


@torch.no_grad()
def predict_batched(model: nn.Module, seqs: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model.eval()
    preds = []
    for i in range(0, len(seqs), batch_size):
        x = seqs_to_onehot_tensor(seqs[i:i + batch_size])
        preds.append(model(x).cpu().numpy())
    return np.concatenate(preds, axis=0)


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def evaluate_vep(
    model: nn.Module,
    models,
    clash_kernel: np.ndarray,
    grazing_kernel: np.ndarray,
    test_ds: dict,
    mode: str,
    n_seqs: int = 80,
    seed: int = 999,
) -> dict[str, float]:
    """Held-out 1-bp variant-effect (VEP) evaluation: motif-disrupting vs. neutral-flank specificity."""
    rng = np.random.default_rng(seed)
    seqs = test_ds['seqs'][:n_seqs]
    anns = test_ds['annotations'][:n_seqs]
    L = seqs.shape[1]

    mut_seqs = []
    parent_idx = []
    is_motif_pos = []
    for i in range(n_seqs):
        covered = np.zeros(L, dtype=bool)
        for m_idx, pos, _ in anns[i]:
            w = models[m_idx].record.width
            covered[pos:pos + w] = True
        # Sample up to 6 motif-interior mutations and 6 distant neutral mutations (>=5 bp away from any motif)
        m_pos = np.where(covered)[0]
        near = np.zeros(L, dtype=bool)
        for m_idx, pos, _ in anns[i]:
            w = models[m_idx].record.width
            near[max(0, pos - 4):min(L, pos + w + 4)] = True
        n_pos = np.where(~near)[0]

        chosen_m = rng.choice(m_pos, size=min(6, len(m_pos)), replace=False) if len(m_pos) > 0 else []
        chosen_n = rng.choice(n_pos, size=min(6, len(n_pos)), replace=False) if len(n_pos) > 0 else []
        for p, flag in [(int(p), True) for p in chosen_m] + [(int(p), False) for p in chosen_n]:
            alt = (int(seqs[i, p]) + int(rng.integers(1, 4))) % 4
            s_mut = seqs[i].copy()
            s_mut[p] = alt
            mut_seqs.append(s_mut)
            parent_idx.append(i)
            is_motif_pos.append(flag)

    mut_arr = np.stack(mut_seqs, axis=0)
    parent_idx = np.array(parent_idx, dtype=np.int64)
    is_motif_pos = np.array(is_motif_pos, dtype=bool)

    ref_true = test_ds['y_clean'][:n_seqs]
    mut_true = score_sequences_boltzmann(mut_arr, models, clash_kernel, grazing_kernel, mode=mode)
    true_vep = mut_true - ref_true[parent_idx]

    ref_pred = predict_batched(model, seqs)
    mut_pred = predict_batched(model, mut_arr)
    pred_vep = mut_pred - ref_pred[parent_idx]

    # True neutral variants: distant from planted motifs AND true_vep == 0 (no chance motif creation)
    true_neutral = (~is_motif_pos) & (np.abs(true_vep) < 0.02)
    true_active = np.abs(true_vep) >= 0.15

    return dict(
        n_variants=int(len(true_vep)),
        vep_pearson_r=pearson_r(true_vep, pred_vep),
        vep_mae=float(np.mean(np.abs(true_vep - pred_vep))),
        active_vep_pearson_r=pearson_r(true_vep[true_active], pred_vep[true_active]) if np.any(true_active) else 0.0,
        active_vep_mae=float(np.mean(np.abs(true_vep[true_active] - pred_vep[true_active]))) if np.any(true_active) else 0.0,
        neutral_fp_mae=float(np.mean(np.abs(pred_vep[true_neutral]))) if np.any(true_neutral) else 0.0,
        neutral_catastrophic_rate=float(np.mean(np.abs(pred_vep[true_neutral]) >= 0.25)) if np.any(true_neutral) else 0.0,
    )


def train_model(
    mode: str = '3d_steric',
    out_dir: Path | str = 'genint_pfmc2/runs/pilot_3d',
    n_train: int = 16000,
    n_val: int = 2000,
    n_test: int = 2000,
    seq_len: int = 80,
    epochs: int = 22,
    batch_size: int = 128,
    channels: int = 48,
    lr: float = 3e-3,
    seed: int = 42,
    rg_scale: float = 1.50,
) -> dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)

    t0 = time.time()
    models = load_panel()
    calibrate_thresholds(models, seq_len=seq_len, seed=12345)
    ker = build_clean_3d_kernels(models, max_dp=24, rg_scale=rg_scale)
    save_panel_metadata(out_path / 'panel_metadata.json', models)

    train_ds = generate_dataset(models, ker['clash'], ker['grazing'], n_seqs=n_train, seq_len=seq_len, mode=mode, noise_std=0.02, seed=seed + 101)
    val_ds = generate_dataset(models, ker['clash'], ker['grazing'], n_seqs=n_val, seq_len=seq_len, mode=mode, noise_std=0.0, seed=seed + 202)
    test_ds = generate_dataset(models, ker['clash'], ker['grazing'], n_seqs=n_test, seq_len=seq_len, mode=mode, noise_std=0.0, seed=seed + 303)

    # Export a compact sample in genint-style TSV for inspection & provenance
    export_genint_tsv(out_path / 'sample_genint_pfmc2.tsv', test_ds['seqs'][:200], test_ds['y_clean'][:200], test_ds['annotations'][:200], models)

    gen_sec = time.time() - t0
    print(f"[{mode}] Generated {n_train}+{n_val}+{n_test} sequences in {gen_sec:.1f}s")

    net = RegulatoryDilatedCNN(channels=channels, stem_kernel=15, dropout=0.05)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    x_train = seqs_to_onehot_tensor(train_ds['seqs'])
    y_train = torch.from_numpy(train_ds['y'])
    x_val = seqs_to_onehot_tensor(val_ds['seqs'])
    y_val = val_ds['y_clean']

    best_val_mse = float('inf')
    best_state = None
    history = []

    t_train = time.time()
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n_train)
        ep_loss = 0.0
        n_batches = 0
        for i in range(0, n_train, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            pred = net(x_train[idx])
            loss = F.mse_loss(pred, y_train[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        sched.step()

        net.eval()
        with torch.no_grad():
            val_pred = []
            for i in range(0, n_val, 512):
                val_pred.append(net(x_val[i:i + 512]).cpu().numpy())
            val_pred = np.concatenate(val_pred, axis=0)
        val_mse = float(np.mean((val_pred - y_val) ** 2))
        val_r = pearson_r(y_val, val_pred)
        history.append(dict(epoch=ep, train_mse=ep_loss / n_batches, val_mse=val_mse, val_r=val_r))
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if ep in (1, 5, 10, 15, epochs):
            print(f"  [{mode}] ep {ep:2d}/{epochs} | train_mse={ep_loss/n_batches:.4f} | val_mse={val_mse:.4f} | val_r={val_r:.4f} | elapsed={time.time()-t_train:.1f}s")

    net.load_state_dict(best_state)
    test_pred = predict_batched(net, test_ds['seqs'])
    test_true = test_ds['y_clean']
    test_mse = float(np.mean((test_pred - test_true) ** 2))
    test_r = pearson_r(test_true, test_pred)
    test_r2 = float(1.0 - test_mse / np.var(test_true))

    vep_metrics = evaluate_vep(net, models, ker['clash'], ker['grazing'], test_ds, mode=mode)
    train_sec = time.time() - t_train

    torch.save(
        dict(
            state_dict=net.state_dict(),
            config=dict(channels=channels, stem_kernel=15, mode=mode, seq_len=seq_len, rg_scale=rg_scale, seed=seed),
            test_seqs=test_ds['seqs'][:1000],
            test_y=test_true[:1000],
        ),
        out_path / 'cnn_checkpoint.pt',
    )

    summary = dict(
        mode=mode,
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
        epochs=epochs,
        channels=channels,
        rg_scale=rg_scale,
        seed=seed,
        gen_sec=round(gen_sec, 2),
        train_sec=round(train_sec, 2),
        n_params=int(sum(p.numel() for p in net.parameters())),
        test_mse=test_mse,
        test_rmse=float(np.sqrt(test_mse)),
        test_r=test_r,
        test_r2=test_r2,
        vep=vep_metrics,
        history=history,
    )
    (out_path / 'train_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f"[{mode}] DONE test_r={test_r:.4f} test_r2={test_r2:.4f} vep_r={vep_metrics['vep_pearson_r']:.4f} neutral_fp_mae={vep_metrics['neutral_fp_mae']:.4f}")
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['3d_steric', 'additive'], default='3d_steric')
    ap.add_argument('--out', default='genint_pfmc2/runs/pilot_3d')
    ap.add_argument('--n-train', type=int, default=16000)
    ap.add_argument('--epochs', type=int, default=22)
    ap.add_argument('--channels', type=int, default=48)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    train_model(mode=args.mode, out_dir=args.out, n_train=args.n_train, epochs=args.epochs, channels=args.channels, seed=args.seed)
