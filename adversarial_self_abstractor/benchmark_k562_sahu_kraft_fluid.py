"""Real Human Genomics End-to-End Verification of Upgraded `proposer_router.py`
(Telescoping Kraft Guard + 4-Way Stopping Controller + Problem-2 Fluid-vs-Crystal Switch).

Directly attacks the two polygenic human enhancer walls previously recorded in this repo:
  1. **Track 1 — Real Human K562 lentiMPRA (Agarwal et al., 200-bp enhancers, official fold 10 held out):**
     Previously `meta-self-abstractor` Cold Wall M7 (`B0_E2E_CNN R²=0.385` vs `A8_FQW_Routed_v2 R²=0.283`).
     Tests: `Blackbox_CNN`, `Legacy_Router`, `Kraft_CrystalOnly`, `Kraft_FluidConv` (zero BB copying),
     `Kraft_FluidAuto` (competing FluidConv + shrunk BB bridge), plus a **Label-Permuted Pure Null**!

  2. **Track 2 — Real Human GP5d Enhancers (Sahu et al. 2022 STARR-seq, 170-bp binary):**
     Previously `visionary-creativity` Stage 4A Open Wall 2 (pure single-term Crystal stalled at `AUC=0.500`
     on polygenic enhancers, while `Blackbox_CNN` inverted to `AUC=0.401` on High-GC OOD!).
     Tests BOTH **Official IID Test** AND **Strict High-GC OOD (`Train GC <= 0.47 -> Test GC > 0.47`)**,
     plus a **Label-Permuted Pure Null**!
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adversarial_self_abstractor.proposer_router import run_mixed_self_abstraction

K562_TSV = Path("/workspace/TFin3D/pfmc2/.lentimpra_data/K562_averaged.tsv")
SAHU_ROOT = Path("/workspace/steric_gpu/data/priority2/sahu_quant/STARR-seq-Zenodo/GP5d_random_enhancer_STARR-seq_data")
OUT_DIR = REPO_ROOT / "adversarial_self_abstractor/runs/kraft_fluid_genomics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DNA_MAP = {"A": 0, "C": 1, "G": 2, "T": 3}


def seqs_to_onehot(seqs: List[str]) -> np.ndarray:
    n = len(seqs)
    L = len(seqs[0])
    arr = np.zeros((n, 4, L), dtype=np.float32)
    lut = np.full(128, -1, dtype=np.int8)
    for ch, idx in DNA_MAP.items():
        lut[ord(ch)] = idx
    for i, s in enumerate(seqs):
        codes = lut[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]
        valid = codes >= 0
        pos = np.flatnonzero(valid)
        arr[i, codes[pos], pos] = 1.0
    return arr


def gc_content(seqs: List[str]) -> np.ndarray:
    return np.array([(s.count("G") + s.count("C")) / max(len(s), 1) for s in seqs], dtype=np.float64)


def read_fasta_reservoir(path: Path, n_samples: int, seed: int) -> List[str]:
    rng = np.random.default_rng(seed)
    res: List[str] = []
    seen = 0
    valid = set("ACGT")
    with gzip.open(path, "rt") as fh:
        seq_parts: List[str] = []
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if seq_parts:
                    s = "".join(seq_parts).upper()
                    if len(s) == 170 and set(s) <= valid:
                        seen += 1
                        if len(res) < n_samples:
                            res.append(s)
                        else:
                            j = int(rng.integers(0, seen))
                            if j < n_samples:
                                res[j] = s
                seq_parts = []
            else:
                seq_parts.append(line)
        if seq_parts:
            s = "".join(seq_parts).upper()
            if len(s) == 170 and set(s) <= valid:
                seen += 1
                if len(res) < n_samples:
                    res.append(s)
                else:
                    j = int(rng.integers(0, seen))
                    if j < n_samples:
                        res[j] = s
    return res


class BioDilatedCNN(nn.Module):
    """Strong 2-layer RC-equivariant 1D CNN baseline matching repository genomics controls."""

    def __init__(self, hidden: int = 48):
        super().__init__()
        self.c1 = nn.Conv1d(4, hidden, kernel_size=9, padding=4)
        self.b1 = nn.BatchNorm1d(hidden)
        self.c2 = nn.Conv1d(hidden, hidden, kernel_size=7, padding=6, dilation=2)
        self.b2 = nn.BatchNorm1d(hidden)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def _fwd(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.gelu(self.b1(self.c1(x)))
        h = torch.nn.functional.gelu(self.b2(self.c2(h)))
        feat = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.head(feat).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_rc = torch.flip(x, dims=[1, 2])
        return 0.5 * (self._fwd(x) + self._fwd(x_rc))


def train_cnn(
    X_tr: torch.Tensor, y_tr: torch.Tensor, X_va: torch.Tensor, y_va: torch.Tensor,
    *, is_binary: bool = False, epochs: int = 24, batch_size: int = 256, lr: float = 2e-3, seed: int = 42,
) -> BioDilatedCNN:
    torch.manual_seed(seed)
    dev = X_tr.device
    net = BioDilatedCNN(hidden=48).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss() if is_binary else nn.MSELoss()

    best_loss = float("inf")
    best_state = None
    N = X_tr.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(seed)

    for _ in range(epochs):
        net.train()
        perm = torch.randperm(N, generator=gen)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size].to(dev)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(X_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            vl = float(loss_fn(net(X_va), y_va).item())
        if vl < best_loss:
            best_loss = vl
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net


# =============================================================================
# TRACK 1: REAL HUMAN K562 lentiMPRA (200-bp Enhancers, Official Fold 10)
# =============================================================================
def run_track1_k562_lentimpra(dev: torch.device, seed: int = 42) -> Dict:
    print(f"\n=== TRACK 1: REAL HUMAN K562 lentiMPRA (200-bp Enhancers, Fold 10) on {dev} ===", flush=True)
    rng = np.random.default_rng(seed)
    tr_pool, va_pool, te_pool = [], [], []
    valid = set("ACGT")
    with open(K562_TSV, "r") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row.get("rev", "0").strip() != "0":
                continue
            s_full = row["seq"].strip().upper()
            s = s_full[15:215] if len(s_full) == 230 else s_full[:200]
            if len(s) != 200 or not (set(s) <= valid):
                continue
            y = float(row["mean_value"])
            fold = int(row["fold"])
            if fold <= 8:
                tr_pool.append((s, y))
            elif fold == 9:
                va_pool.append((s, y))
            else:
                te_pool.append((s, y))

    rng.shuffle(tr_pool)
    rng.shuffle(va_pool)
    rng.shuffle(te_pool)
    tr_rows, va_rows, te_rows = tr_pool[:8000], va_pool[:1500], te_pool[:2500]

    X_tr = torch.from_numpy(seqs_to_onehot([r[0] for r in tr_rows])).to(dev)
    y_tr_raw = np.array([r[1] for r in tr_rows], dtype=np.float32)
    mu, sd = float(y_tr_raw.mean()), float(y_tr_raw.std() + 1e-6)
    y_tr = torch.from_numpy((y_tr_raw - mu) / sd).to(dev)

    X_va = torch.from_numpy(seqs_to_onehot([r[0] for r in va_rows])).to(dev)
    y_va = torch.from_numpy((np.array([r[1] for r in va_rows], dtype=np.float32) - mu) / sd).to(dev)

    X_te = torch.from_numpy(seqs_to_onehot([r[0] for r in te_rows])).to(dev)
    y_te = (np.array([r[1] for r in te_rows], dtype=np.float64) - mu) / sd
    top10_mask = y_te >= float(np.quantile(y_te, 0.90))
    print(f"  Loaded K562: train={len(y_tr)} | val={len(y_va)} | official fold-10 test={len(y_te)}", flush=True)

    # 1. Blackbox CNN baseline
    t0 = time.perf_counter()
    cnn = train_cnn(X_tr, y_tr, X_va, y_va, is_binary=False, epochs=24, seed=seed)
    t_cnn = time.perf_counter() - t0

    def _eval_reg(pred_va_np: np.ndarray, pred_te_np: np.ndarray, extra: Dict) -> Dict:
        mse = float(np.mean((y_te - pred_te_np) ** 2))
        r2 = float(1.0 - mse / max(float(np.var(y_te)), 1e-8))
        r_p = float(np.corrcoef(y_te, pred_te_np)[0, 1]) if np.std(pred_te_np) > 1e-8 else 0.0
        va_sigma = max(float(np.sqrt(np.mean((y_va.cpu().numpy() - pred_va_np) ** 2))), 1e-3)
        nll_b = float(0.5 * math.log(2.0 * math.pi * va_sigma * va_sigma) + 0.5 * mse / (va_sigma * va_sigma)) / math.log(2.0)
        top10_rmse = float(math.sqrt(np.mean((y_te[top10_mask] - pred_te_np[top10_mask]) ** 2)))
        cat_rate = float(np.mean(np.abs(y_te - pred_te_np) > 1.5))
        return {
            "test_r2": round(r2, 4),
            "test_r": round(r_p, 4),
            "test_rmse": round(math.sqrt(mse), 4),
            "test_nll_bits": round(nll_b, 4),
            "top10_enhancer_rmse": round(top10_rmse, 4),
            "cat_rate_gt1p5sd": round(cat_rate, 4),
            **extra,
        }

    with torch.no_grad():
        cnn_va = cnn(X_va).cpu().numpy()
        cnn_te = cnn(X_te).cpu().numpy()

    results = {
        "Blackbox_CNN": _eval_reg(cnn_va, cnn_te, {"k_eff": int(sum(p.numel() for p in cnn.parameters())), "elapsed_s": round(t_cnn, 2)}),
    }

    # Compare 4 router variants directly through `proposer_router.run_mixed_self_abstraction`!
    bb_fn = lambda x: cnn(x)
    configs = [
        ("Legacy_Router", dict(gate_mode="legacy", enable_fluid_switch=False)),
        ("Kraft_CrystalOnly", dict(gate_mode="kraft", enable_fluid_switch=False)),
        ("Kraft_FluidConv", dict(gate_mode="kraft", enable_fluid_switch=True, fluid_source="polygenic_conv", fluid_steps=320)),
        ("Kraft_FluidAuto", dict(gate_mode="kraft", enable_fluid_switch=True, fluid_source="auto", fluid_steps=320)),
    ]
    for name, kw in configs:
        out = run_mixed_self_abstraction(
            bb_fn, X_tr, y_tr, X_va, y_va,
            schedule=("simple", "minloop_san", "fqw_jth"),
            fqw_tier="fast",
            local_w=8,
            max_round_seconds=12.0,
            seed=seed,
            **kw,
        )
        mod = out["model"]
        mod.eval()
        with torch.no_grad():
            p_va = mod(X_va).cpu().numpy()
            p_te = mod(X_te).cpu().numpy()
        results[name] = _eval_reg(p_va, p_te, {
            "k_eff": int(mod.total_k_eff()),
            "n_terms": int(out["n_accepted_terms"]),
            "fluid_unlocked": bool(out["fluid_unlocked"]),
            "fluid_gain_bits": float(out["fluid_gain_bits"]),
            "controller_action": out["controller_action"],
            "elapsed_s": float(out["total_elapsed_s"]),
            "terms": [m["name"] for m in out["term_provenance"]],
        })
        print(f"  {name:20s} | R2={results[name]['test_r2']:.4f} r={results[name]['test_r']:.4f} "
              f"NLL={results[name]['test_nll_bits']:.3f}b top10RMSE={results[name]['top10_enhancer_rmse']:.3f} "
              f"cat={results[name]['cat_rate_gt1p5sd']*100:.1f}% fl={results[name]['fluid_unlocked']} "
              f"k_eff={results[name]['k_eff']} ({results[name]['elapsed_s']:.1f}s)", flush=True)

    # Label-Permuted Pure Null Control on K562 (must reject Crystal AND keep Fluid OFF!)
    rng_n = np.random.default_rng(999)
    y_tr_null = y_tr[torch.from_numpy(rng_n.permutation(len(y_tr))).to(dev)]
    y_va_null = y_va[torch.from_numpy(rng_n.permutation(len(y_va))).to(dev)]
    out_null = run_mixed_self_abstraction(
        lambda x: 0.0 * x.sum(dim=(1, 2)),
        X_tr, y_tr_null, X_va, y_va_null,
        schedule=("simple", "fqw_jth"),
        fqw_tier="fast",
        local_w=8,
        gate_mode="kraft",
        enable_fluid_switch=True,
        fluid_source="polygenic_conv",
        fluid_steps=160,
        max_round_seconds=8.0,
        seed=seed,
    )
    null_check = {
        "n_accepted_terms": int(out_null["n_accepted_terms"]),
        "fluid_unlocked": bool(out_null["fluid_unlocked"]),
        "controller_action": out_null["controller_action"],
    }
    print(f"  [K562 Label-Permuted Pure Null] n_terms={null_check['n_accepted_terms']} fluid={null_check['fluid_unlocked']}", flush=True)

    return {
        "name": "Track1_Real_K562_lentiMPRA_200bp",
        "n_train": int(len(y_tr)), "n_val": int(len(y_va)), "n_test": int(len(y_te)),
        "results": results,
        "label_permuted_null": null_check,
    }


# =============================================================================
# TRACK 2: REAL HUMAN SAHU GP5d STARR-SEQ (170-bp, IID + STRICT OOD HIGH-GC)
# =============================================================================
def run_track2_sahu_gp5d(dev: torch.device, seed: int = 42) -> Dict:
    print(f"\n=== TRACK 2: REAL HUMAN SAHU GP5d STARR-SEQ (IID + High-GC OOD) on {dev} ===", flush=True)
    act_tr = read_fasta_reservoir(SAHU_ROOT / "GP5d_ranEnh_GRE1and2_common_seqs_train.fasta.gz", 3000, seed=101)
    inp_tr = read_fasta_reservoir(SAHU_ROOT / "Input_for_common_seqs_train.fasta.gz", 3000, seed=102)
    act_va = read_fasta_reservoir(SAHU_ROOT / "GP5d_ranEnh_GRE1and2_common_seqs_val.fasta.gz", 1000, seed=103)
    inp_va = read_fasta_reservoir(SAHU_ROOT / "Input_for_common_seqs_val.fasta.gz", 1000, seed=104)
    act_te = read_fasta_reservoir(SAHU_ROOT / "GP5d_ranEnh_GRE1and2_common_seqs_test.fasta.gz", 1200, seed=105)
    inp_te = read_fasta_reservoir(SAHU_ROOT / "Input_for_common_seqs_test.fasta.gz", 1200, seed=106)

    tr_s_all = act_tr + inp_tr
    tr_y_all = np.array([1.0] * len(act_tr) + [0.0] * len(inp_tr), dtype=np.float32)
    va_s_all = act_va + inp_va
    va_y_all = np.array([1.0] * len(act_va) + [0.0] * len(inp_va), dtype=np.float32)
    te_s_all = act_te + inp_te
    te_y_all = np.array([1.0] * len(act_te) + [0.0] * len(inp_te), dtype=np.float32)

    def _eval_split(tr_s, tr_y, va_s, va_y, te_s, te_y, tag: str) -> Dict:
        X_tr = torch.from_numpy(seqs_to_onehot(tr_s)).to(dev)
        y_tr = torch.from_numpy(tr_y).to(dev)
        X_va = torch.from_numpy(seqs_to_onehot(va_s)).to(dev)
        y_va = torch.from_numpy(va_y).to(dev)
        X_te = torch.from_numpy(seqs_to_onehot(te_s)).to(dev)
        y_te_np = te_y.astype(np.float64)

        t0 = time.perf_counter()
        cnn = train_cnn(X_tr, y_tr, X_va, y_va, is_binary=True, epochs=24, seed=seed)
        t_cnn = time.perf_counter() - t0
        bb_prob = lambda x: torch.sigmoid(cnn(x))

        def _bin_metrics(prob_np: np.ndarray, extra: Dict) -> Dict:
            p = np.clip(prob_np.astype(np.float64), 1e-5, 1.0 - 1e-5)
            auc = float(roc_auc_score(y_te_np, p))
            bce_bits = float(-np.mean(y_te_np * np.log2(p) + (1.0 - y_te_np) * np.log2(1.0 - p)))
            brier = float(np.mean((y_te_np - p) ** 2))
            return {"auroc": round(auc, 4), "bce_bits": round(bce_bits, 4), "brier": round(brier, 4), **extra}

        with torch.no_grad():
            cnn_te = bb_prob(X_te).cpu().numpy()

        out_res = {
            "Blackbox_CNN": _bin_metrics(cnn_te, {"elapsed_s": round(t_cnn, 2)}),
        }

        configs = [
            ("Legacy_Router", dict(gate_mode="legacy", enable_fluid_switch=False)),
            ("Kraft_CrystalOnly", dict(gate_mode="kraft", enable_fluid_switch=False)),
            ("Kraft_FluidConv", dict(gate_mode="kraft", enable_fluid_switch=True, fluid_source="polygenic_conv", fluid_steps=320)),
            ("Kraft_FluidAuto", dict(gate_mode="kraft", enable_fluid_switch=True, fluid_source="auto", fluid_steps=320)),
        ]
        for name, kw in configs:
            out = run_mixed_self_abstraction(
                bb_prob, X_tr, y_tr, X_va, y_va,
                schedule=("simple", "minloop_san", "fqw_jth"),
                fqw_tier="fast",
                local_w=6,
                max_round_seconds=10.0,
                seed=seed,
                **kw,
            )
            mod = out["model"]
            mod.eval()
            with torch.no_grad():
                p_te = mod(X_te).cpu().numpy()
            out_res[name] = _bin_metrics(p_te, {
                "n_terms": int(out["n_accepted_terms"]),
                "fluid_unlocked": bool(out["fluid_unlocked"]),
                "fluid_gain_bits": float(out["fluid_gain_bits"]),
                "controller_action": out["controller_action"],
                "k_eff": int(mod.total_k_eff()),
                "elapsed_s": float(out["total_elapsed_s"]),
                "terms": [m["name"] for m in out["term_provenance"]],
            })
            print(f"  [{tag}] {name:18s} | AUROC={out_res[name]['auroc']:.4f} BCE={out_res[name]['bce_bits']:.4f}b "
                  f"n_terms={out_res[name]['n_terms']} fl={out_res[name]['fluid_unlocked']}", flush=True)
        print(f"  [{tag}] {'Blackbox_CNN':18s} | AUROC={out_res['Blackbox_CNN']['auroc']:.4f} BCE={out_res['Blackbox_CNN']['bce_bits']:.4f}b", flush=True)
        return out_res

    # Split 1: Official IID
    iid_res = _eval_split(tr_s_all, tr_y_all, va_s_all, va_y_all, te_s_all, te_y_all, "GP5d_IID")

    # Split 2: Strict Real-Biology High-GC OOD (Train/Val GC <= 0.47 -> Official Test GC > 0.47)
    gc_tr = gc_content(tr_s_all)
    gc_va = gc_content(va_s_all)
    gc_te = gc_content(te_s_all)
    tr_ood_idx = np.flatnonzero(gc_tr <= 0.47)
    va_ood_idx = np.flatnonzero(gc_va <= 0.47)
    te_ood_idx = np.flatnonzero(gc_te > 0.47)
    print(f"  [GP5d_HighGC_OOD] train={len(tr_ood_idx)} (GC<=0.47) | val={len(va_ood_idx)} | OOD test={len(te_ood_idx)} (GC>0.47)", flush=True)
    ood_res = _eval_split(
        [tr_s_all[i] for i in tr_ood_idx], tr_y_all[tr_ood_idx],
        [va_s_all[i] for i in va_ood_idx], va_y_all[va_ood_idx],
        [te_s_all[i] for i in te_ood_idx], te_y_all[te_ood_idx],
        "GP5d_HighGC_OOD",
    )

    # Pure Label-Permuted Null on GP5d
    rng_n = np.random.default_rng(777)
    X_tr = torch.from_numpy(seqs_to_onehot(tr_s_all)).to(dev)
    X_va = torch.from_numpy(seqs_to_onehot(va_s_all)).to(dev)
    y_tr_n = torch.from_numpy(rng_n.permutation(tr_y_all)).to(dev)
    y_va_n = torch.from_numpy(rng_n.permutation(va_y_all)).to(dev)
    out_null = run_mixed_self_abstraction(
        lambda x: 0.5 + 0.0 * x.sum(dim=(1, 2)),
        X_tr, y_tr_n, X_va, y_va_n,
        schedule=("simple", "fqw_jth"),
        fqw_tier="fast",
        local_w=6,
        gate_mode="kraft",
        enable_fluid_switch=True,
        fluid_source="polygenic_conv",
        fluid_steps=160,
        max_round_seconds=8.0,
        seed=seed,
    )
    null_check = {
        "n_accepted_terms": int(out_null["n_accepted_terms"]),
        "fluid_unlocked": bool(out_null["fluid_unlocked"]),
        "controller_action": out_null["controller_action"],
    }
    print(f"  [GP5d Label-Permuted Pure Null] n_terms={null_check['n_accepted_terms']} fluid={null_check['fluid_unlocked']}", flush=True)

    return {
        "name": "Track2_Real_Sahu_GP5d_170bp",
        "iid": iid_res,
        "high_gc_ood": ood_res,
        "label_permuted_null": null_check,
    }


def make_genomics_figure(k562: Dict, sahu: Dict, out_dir: Path) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.5,
        "axes.linewidth": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    SLATE, BLUE, TEAL, VERMILION, AMBER = "#334155", "#0072B2", "#009E73", "#D55E00", "#E69F00"

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9), facecolor="white")
    fig.suptitle(
        "Real Human Enhancer Verification of Upgraded `proposer_router.py` (Telescoping Kraft Guard + Fluid-vs-Crystal Switch)",
        fontsize=11.0, fontweight="bold", y=0.98, color="#0f172a",
    )

    m_order = [
        ("Blackbox_CNN", "Blackbox\nCNN", SLATE),
        ("Legacy_Router", "Legacy\nRouter", VERMILION),
        ("Kraft_CrystalOnly", "Kraft\nCrystal", BLUE),
        ("Kraft_FluidConv", "Kraft +\nFluidConv", TEAL),
        ("Kraft_FluidAuto", "Kraft +\nFluidAuto", AMBER),
    ]
    x = np.arange(len(m_order))

    # Panel a: K562 lentiMPRA Official Fold 10 Test R² & Pearson r
    ax = axes[0]
    kr = k562["results"]
    r2s = [kr[m]["test_r2"] for m, _, _ in m_order]
    ax.bar(x, [max(v, 0.0) for v in r2s], width=0.56, color=[c for _, _, c in m_order], alpha=0.92)
    for i, (m, _, _) in enumerate(m_order):
        v = kr[m]["test_r2"]
        ax.text(i, max(v, 0.0) + 0.015, f"R²={v:.3f}\n(r={kr[m]['test_r']:.2f})", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in m_order], fontsize=7.6)
    ax.set_ylim(0.0, max(r2s) + 0.14)
    ax.set_ylabel("Official Fold-10 Test R² (↑ better)")
    ax.set_title("a  Real Human K562 lentiMPRA (200-bp, N=2,500 test)", fontsize=9.2, fontweight="bold", loc="left", pad=7)
    ax.grid(axis="y", alpha=0.22, lw=0.6)
    ax.text(
        0.02, 0.96,
        f"Label-Permuted Null:\n• Kraft+Fluid terms: {k562['label_permuted_null']['n_accepted_terms']} (Fluid={k562['label_permuted_null']['fluid_unlocked']})",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.8),
    )

    # Panel b: Sahu GP5d Official IID vs. Strict High-GC OOD AUROC
    ax = axes[1]
    si, so = sahu["iid"], sahu["high_gc_ood"]
    ax.bar(x - 0.17, [si[m]["auroc"] for m, _, _ in m_order], width=0.32, color=[c for _, _, c in m_order], alpha=0.92, label="Official IID Test")
    ax.bar(x + 0.17, [so[m]["auroc"] for m, _, _ in m_order], width=0.32, color=[c for _, _, c in m_order], alpha=0.45, hatch="//", edgecolor="#1e293b", lw=0.5, label="Strict High-GC OOD (GC>0.47)")
    ax.axhline(0.50, color="#64748b", ls="--", lw=1.0, label="Chance (0.50)")
    for i, (m, _, _) in enumerate(m_order):
        ax.text(i - 0.17, si[m]["auroc"] + 0.008, f"{si[m]['auroc']:.3f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
        ax.text(i + 0.17, so[m]["auroc"] + 0.008, f"{so[m]['auroc']:.3f}", ha="center", va="bottom", fontsize=6.4)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in m_order], fontsize=7.6)
    ax.set_ylim(0.35, max(max(si[m]["auroc"], so[m]["auroc"]) for m, _, _ in m_order) + 0.11)
    ax.set_ylabel("Test AUROC (↑ better)")
    ax.set_title("b  Real Human GP5d STARR-seq (IID vs. High-GC OOD)", fontsize=9.2, fontweight="bold", loc="left", pad=7)
    ax.grid(axis="y", alpha=0.22, lw=0.6)
    ax.legend(fontsize=6.9, loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    # Panel c: K562 Top-10% Strong Enhancer RMSE & Catastrophic Error Rate (F45!)
    ax = axes[2]
    top10 = [kr[m]["top10_enhancer_rmse"] for m, _, _ in m_order]
    cats = [kr[m]["cat_rate_gt1p5sd"] * 100.0 for m, _, _ in m_order]
    ax.bar(x, top10, width=0.54, color=[c for _, _, c in m_order], alpha=0.92)
    for i, (tv, cv) in enumerate(zip(top10, cats)):
        ax.text(i, tv + 0.03, f"RMSE {tv:.2f}\n(cat {cv:.1f}%)", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in m_order], fontsize=7.6)
    ax.set_ylim(0.0, max(top10) + 0.45)
    ax.set_ylabel("Top-10% Strong Enhancer RMSE (↓ better)")
    ax.set_title("c  K562 Strong-Enhancer Tail & Catastrophic Rate (F45)", fontsize=9.2, fontweight="bold", loc="left", pad=7)
    ax.grid(axis="y", alpha=0.22, lw=0.6)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.935])
    png = out_dir / "k562_sahu_kraft_fluid_results.png"
    pdf = out_dir / "k562_sahu_kraft_fluid_results.pdf"
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)
    print(f"\nSaved {png} and {pdf}", flush=True)


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res_k562 = run_track1_k562_lentimpra(dev, seed=42)
    res_sahu = run_track2_sahu_gp5d(dev, seed=42)
    out_json = OUT_DIR / "k562_sahu_kraft_fluid_results.json"
    out_json.write_text(json.dumps({"k562": res_k562, "sahu_gp5d": res_sahu}, indent=2) + "\n")
    make_genomics_figure(res_k562, res_sahu, OUT_DIR)
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
