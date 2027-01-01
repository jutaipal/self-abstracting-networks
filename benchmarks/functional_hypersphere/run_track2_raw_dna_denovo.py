"""Track 2A-Raw: De Novo Raw 120-bp ACGT DNA Discovery under Compound MPRA Noise (Remaining Wall D).

Removes the supplied-motif-dictionary crutch completely! All de novo arms receive ONLY raw
120-bp ACGT DNA strings and noisy expression measurements (heteroscedastic depth variance +
5% ±9.0 PCR spikes), with ZERO supplied motif tables, ZERO motif positions, and ZERO spacing hints.

Compares (3 seeds, explicit disclosure of what each method sees per `AGENTS.md`):
  1. `CNN_1D_L2`: 4-replica end-to-end 1D-CNN ensemble on raw one-hot `(4, 120)` DNA (L2 loss).
  2. `CNN_1D_Huber`: 4-replica end-to-end 1D-CNN ensemble on raw one-hot `(4, 120)` DNA (Huber loss).
  3. `FHS_DeNovo_RawDNA`: ZERO supplied motifs — `discover_denovo_motifs_fhs` (pure NumPy split-half
     FHS strictly on `D_disc`) -> generic occupancy + proximal pairs -> `IterativeFHSLoop(noise_primitive="auto",
     enable_cross_split_burst_gate=True)`.
  4. `FHS_SuppliedDict_Ref`: Reference upper bound using the supplied 33-feature oracle motif table.

Evaluated on:
  - `RawDNA_MPRA_Compound_Noise`: ID RMSE, Interventional OOD RMSE (decoy M15 broken!),
    RareE5 Dimer RMSE (`M11*M12`, `M13*M14`), OOD Cat% (>1.5), true motif recall (<=1mm), decoy hits.
  - `RawDNA_PlantedMotifs_NULL`: Same realistic sequences with planted motifs, y_clean = 0 + MPRA compound noise.
  - `RawDNA_RandomACGT_NULL`: Uniform random 120-bp ACGT strings, y_clean = 0 + 5% ±9.0 spikes.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from adversarial_self_abstractor.discovery_engine.epistatic_dna_pwm_benchmark import (
    HiddenPowerLawDNAOracle,
    MOTIF_CONSENSUSES,
    extract_dna_syntax_features,
)
from benchmarks.functional_hypersphere.run_track2_bio_experiment import _add_dna_assay_noise
from san.fhs.loop import IterativeFHSLoop
from san.fhs.sequence import discover_denovo_motifs_fhs, extract_denovo_sequence_features


def _onehot_dna(seqs: Sequence[str]) -> np.ndarray:
    """Encode N equal-length ACGT strings into `(N, 4, L)` float32 one-hot tensors."""
    N = len(seqs)
    L = len(seqs[0])
    lut = np.full(256, 0, dtype=np.int64)
    lut[ord("A")] = 0
    lut[ord("C")] = 1
    lut[ord("G")] = 2
    lut[ord("T")] = 3
    raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(N, L)
    idx = lut[raw]
    oh = np.zeros((N, 4, L), dtype=np.float32)
    oh[np.arange(N)[:, None], idx, np.arange(L)[None, :]] = 1.0
    return oh


class TinySeqCNN(nn.Module):
    """End-to-end 1D-CNN operating directly on raw `(4, 120)` one-hot DNA sequences."""

    def __init__(self, n_filters: int = 32, kernel_size: int = 8):
        super().__init__()
        self.conv1 = nn.Conv1d(4, n_filters, kernel_size=kernel_size, padding=0)
        self.conv2 = nn.Conv1d(n_filters, n_filters, kernel_size=5, padding=2, dilation=2)
        self.head = nn.Sequential(
            nn.Linear(2 * n_filters, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.n_filters = n_filters
        self.kernel_size = kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.gelu(self.conv1(x))
        h2 = torch.nn.functional.gelu(self.conv2(h))
        p_max = h2.max(dim=-1).values
        p_mean = h2.mean(dim=-1)
        return self.head(torch.cat([p_max, p_mean], dim=-1)).squeeze(-1)

    def flops_per_sample(self, seq_len: int = 120) -> int:
        l1 = seq_len - self.kernel_size + 1
        c1 = 2 * 4 * self.n_filters * self.kernel_size * l1
        c2 = 2 * self.n_filters * self.n_filters * 5 * l1
        h = 2 * (2 * self.n_filters) * 32 + 2 * 32
        return int(c1 + c2 + h)


def _train_seq_cnn(
    X_oh: np.ndarray,
    y: np.ndarray,
    *,
    loss_kind: str = "l2",
    epochs: int = 90,
    seed: int = 0,
) -> TinySeqCNN:
    torch.manual_seed(seed)
    mod = TinySeqCNN(n_filters=32, kernel_size=8)
    n = len(y)
    n_es = max(24, int(round(0.15 * n)))
    xt = torch.as_tensor(X_oh[:-n_es], dtype=torch.float32)
    yt = torch.as_tensor(y[:-n_es], dtype=torch.float32)
    xv = torch.as_tensor(X_oh[-n_es:], dtype=torch.float32)
    yv = torch.as_tensor(y[-n_es:], dtype=torch.float32)
    mad = max(1.4826 * float(np.median(np.abs(y - float(np.median(y))))), 0.3)

    opt = torch.optim.AdamW(mod.parameters(), lr=4e-3, weight_decay=2e-3)
    best_v = float("inf")
    best_st = None
    for ep in range(int(epochs)):
        mod.train()
        opt.zero_grad()
        pred = mod(xt)
        if loss_kind == "huber":
            loss = torch.nn.functional.huber_loss(pred, yt, delta=1.4 * mad)
        else:
            loss = torch.mean((pred - yt) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 5.0)
        opt.step()
        if (ep + 1) % 6 == 0 or ep == epochs - 1:
            mod.eval()
            with torch.no_grad():
                vp = mod(xv)
                vl = float(
                    torch.nn.functional.huber_loss(vp, yv, delta=1.4 * mad).item()
                    if loss_kind == "huber"
                    else torch.mean((vp - yv) ** 2).item()
                )
            if vl < best_v:
                best_v = vl
                best_st = {k: v.detach().clone() for k, v in mod.state_dict().items()}
    if best_st is not None:
        mod.load_state_dict(best_st)
    mod.eval()
    return mod


def _eval_cnn_ens(models: Sequence[TinySeqCNN], X_oh: np.ndarray) -> np.ndarray:
    xt = torch.as_tensor(X_oh, dtype=torch.float32)
    preds = []
    with torch.no_grad():
        for m in models:
            preds.append(m(xt).numpy().astype(np.float64))
    return np.mean(preds, axis=0)


def _match_true_motifs(motifs: Sequence[str], targets: Sequence[str]) -> int:
    hits = 0
    for tm in targets:
        if any(sum(a != b for a, b in zip(dm, tm)) <= 1 for dm in motifs):
            hits += 1
    return hits


def run_raw_dna_denovo(seeds: List[int] = [0, 1, 2]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    t_all = time.perf_counter()
    configs = [
        ("RawDNA_MPRA_Compound_Noise", "planted_signal"),
        ("RawDNA_PlantedMotifs_NULL", "planted_null"),
        ("RawDNA_RandomACGT_NULL", "random_null"),
    ]
    out: Dict[str, Any] = {}

    for cname, mode in configs:
        per_seed: List[Dict[str, Any]] = []
        for seed in seeds:
            t0 = time.perf_counter()
            rng = np.random.default_rng(6000 + 41 * seed + abs(hash(mode)) % 97)
            oracle = HiddenPowerLawDNAOracle(seq_len=120, sigma=0.0, seed=100 + seed)

            if mode == "random_null":
                bases = np.array(list("ACGT"))
                def _rand_s(n_s: int) -> List[str]:
                    return ["".join(bases[rng.integers(0, 4, size=120)]) for _ in range(n_s)]
                seqs_d, seqs_cf, seqs_pr, seqs_id, seqs_ood = _rand_s(1400), _rand_s(360), _rand_s(360), _rand_s(500), _rand_s(500)
                y_clean_d = np.zeros(1400)
                y_clean_cf = np.zeros(360)
                y_clean_id = np.zeros(500)
                y_clean_ood = np.zeros(500)
                masks_ood = {"rare_catastrophic_dimer": np.zeros(500, dtype=bool)}
                X_sup_d, _ = extract_dna_syntax_features(seqs_d)
                X_sup_cf, _ = extract_dna_syntax_features(seqs_cf)
                X_sup_pr, _ = extract_dna_syntax_features(seqs_pr)
                X_sup_id, _ = extract_dna_syntax_features(seqs_id)
                X_sup_ood, _ = extract_dna_syntax_features(seqs_ood)
                # Pure homoscedastic + 5% +/- 9.0 spikes
                y_d = rng.normal(0.0, 0.7, size=1400)
                y_d[rng.choice(1400, 70, replace=False)] += rng.choice((-1.0, 1.0), 70) * 9.0
                y_cf = rng.normal(0.0, 0.7, size=360)
                y_cf[rng.choice(360, 18, replace=False)] += rng.choice((-1.0, 1.0), 18) * 9.0
            else:
                seqs_d, _, y_clean_d, _ = oracle.sample_sequences(1400, seed=1000 + 10 * seed, interventional=False)
                seqs_cf, _, y_clean_cf, _ = oracle.sample_sequences(360, seed=2000 + 10 * seed, interventional=False)
                seqs_pr, _, _, _ = oracle.sample_sequences(360, seed=3000 + 10 * seed, interventional=False)
                seqs_id, _, y_clean_id, _ = oracle.sample_sequences(500, seed=4000 + 10 * seed, interventional=False)
                seqs_ood, _, y_clean_ood, masks_ood = oracle.sample_sequences(500, seed=5000 + 10 * seed, interventional=True)
                X_sup_d, _ = extract_dna_syntax_features(seqs_d)
                X_sup_cf, _ = extract_dna_syntax_features(seqs_cf)
                X_sup_pr, _ = extract_dna_syntax_features(seqs_pr)
                X_sup_id, _ = extract_dna_syntax_features(seqs_id)
                X_sup_ood, _ = extract_dna_syntax_features(seqs_ood)
                if mode == "planted_null":
                    y_clean_d = np.zeros_like(y_clean_d)
                    y_clean_cf = np.zeros_like(y_clean_cf)
                    y_clean_id = np.zeros_like(y_clean_id)
                    y_clean_ood = np.zeros_like(y_clean_ood)
                y_d = _add_dna_assay_noise(y_clean_d, X_sup_d, "mpra_compound", rng)
                y_cf = _add_dna_assay_noise(y_clean_cf, X_sup_cf, "mpra_compound", rng)

            def _score_arm(pred_id: np.ndarray, pred_ood: np.ndarray, flops: int, n_nodes: int = 0, extra: Dict[str, Any] = {}) -> Dict[str, Any]:
                e_id = np.abs(pred_id - y_clean_id)
                e_ood = np.abs(pred_ood - y_clean_ood)
                m_rare = masks_ood["rare_catastrophic_dimer"]
                rare_rmse = float(np.sqrt(np.mean((pred_ood[m_rare] - y_clean_ood[m_rare]) ** 2))) if np.any(m_rare) else 0.0
                return {
                    "id_rmse": round(float(np.sqrt(np.mean(e_id ** 2))), 4),
                    "ood_rmse": round(float(np.sqrt(np.mean(e_ood ** 2))), 4),
                    "rare_dimer_rmse": round(rare_rmse, 4),
                    "ood_cat_pct": round(100.0 * float(np.mean(e_ood > 1.5)), 2),
                    "n_nodes": int(n_nodes),
                    "flops": int(flops),
                    **extra,
                }

            oh_d = _onehot_dna(seqs_d)
            oh_id = _onehot_dna(seqs_id)
            oh_ood = _onehot_dna(seqs_ood)
            splits4 = [arr for arr in np.array_split(np.arange(len(seqs_d)), 4)]
            arms: Dict[str, Any] = {}

            # 1 & 2. End-to-End 4-replica 1D-CNN Ensembles (L2 and Robust Huber) on raw one-hot DNA
            for arm_n, lkind in (("CNN_1D_L2", "l2"), ("CNN_1D_Huber", "huber")):
                cnns = [
                    _train_seq_cnn(oh_d[sp], y_d[sp], loss_kind=lkind, epochs=90, seed=100 * seed + r_i)
                    for r_i, sp in enumerate(splits4)
                ]
                arms[arm_n] = _score_arm(
                    _eval_cnn_ens(cnns, oh_id),
                    _eval_cnn_ens(cnns, oh_ood),
                    flops=sum(c.flops_per_sample(120) for c in cnns),
                )

            # 3. FHS_DeNovo_RawDNA (ZERO supplied motifs!)
            dn_res = discover_denovo_motifs_fhs(seqs_d, y_d, splits4, k=8, max_motifs=20)
            if dn_res.motifs:
                # Order discovered motifs by discovery prevalence (zero label/oracle peeking!) so
                # proximal pairs cover the highest-prevalence sequence words generically!
                X_occ_tmp, _ = extract_denovo_sequence_features(seqs_d, dn_res.motifs, n_prox_top=0)
                prev_order = np.argsort(np.mean(X_occ_tmp, axis=0))[::-1]
                ordered_motifs = [dn_res.motifs[int(i)] for i in prev_order]

                X_dn_d, dn_names = extract_denovo_sequence_features(seqs_d, ordered_motifs, n_prox_top=7)
                X_dn_cf, _ = extract_denovo_sequence_features(seqs_cf, ordered_motifs, n_prox_top=7)
                X_dn_pr, _ = extract_denovo_sequence_features(seqs_pr, ordered_motifs, n_prox_top=7)
                X_dn_id, _ = extract_denovo_sequence_features(seqs_id, ordered_motifs, n_prox_top=7)
                X_dn_ood, _ = extract_denovo_sequence_features(seqs_ood, ordered_motifs, n_prox_top=7)

                loop_dn = IterativeFHSLoop(
                    n_outer_rounds=3, n_replicas=4, replica_hidden=64, replica_epochs=140,
                    inner_max_rounds=6, noise_primitive="auto", enable_cross_split_burst_gate=True,
                    alpha=0.05, seed=seed,
                )
                g_dn, _, _ = loop_dn.fit(X_dn_d, y_d, X_dn_cf, y_cf, X_dn_pr)
                p_dn_id, p_dn_ood = g_dn.predict(X_dn_id), g_dn.predict(X_dn_ood)
                # Count how many active nodes reference decoy motifs (M15, M16, M17)
                act_v = g_dn.active_input_vars()
                act_motifs = [ordered_motifs[v] for v in act_v if v < len(ordered_motifs)]
                decoy_hits = sum(
                    1 for dm in act_motifs
                    if any(sum(a != b for a, b in zip(dm, dec_m)) <= 1 for dec_m in MOTIF_CONSENSUSES[15:18])
                )
                true_rec = _match_true_motifs(ordered_motifs, MOTIF_CONSENSUSES[:15])
                arms["FHS_DeNovo_RawDNA"] = _score_arm(
                    p_dn_id, p_dn_ood,
                    flops=g_dn.flops_per_sample() + 8 * len(ordered_motifs) * 113,
                    n_nodes=len(g_dn.nodes),
                    extra={
                        "n_denovo_motifs": len(ordered_motifs),
                        "true_motif_recall_15": int(true_rec),
                        "decoy_hits": int(decoy_hits),
                        "diag": loop_dn.last_noise_diagnosis.chosen_primitive if loop_dn.last_noise_diagnosis else "unknown",
                    },
                )
            else:
                # 0 de novo motifs discovered (e.g. pure random ACGT null!) -> robust constant predictor
                mu_rob = float(np.median(y_d))
                arms["FHS_DeNovo_RawDNA"] = _score_arm(
                    np.full(len(y_clean_id), mu_rob),
                    np.full(len(y_clean_ood), mu_rob),
                    flops=0,
                    n_nodes=0,
                    extra={"n_denovo_motifs": 0, "true_motif_recall_15": 0, "decoy_hits": 0, "diag": "none_0motifs"},
                )

            # 4. Reference upper bound: FHS_SuppliedDict_Ref (supplied 33-feature motif dictionary)
            loop_sup = IterativeFHSLoop(
                n_outer_rounds=3, n_replicas=4, replica_hidden=64, replica_epochs=140,
                inner_max_rounds=6, noise_primitive="auto", enable_cross_split_burst_gate=True,
                alpha=0.05, seed=seed,
            )
            g_sup, _, _ = loop_sup.fit(X_sup_d, y_d, X_sup_cf, y_cf, X_sup_pr)
            sup_dec = sum(1 for v in g_sup.active_input_vars() if v in (15, 16, 17))
            arms["FHS_SuppliedDict_Ref"] = _score_arm(
                g_sup.predict(X_sup_id), g_sup.predict(X_sup_ood),
                flops=g_sup.flops_per_sample(),
                n_nodes=len(g_sup.nodes),
                extra={"decoy_hits": int(sup_dec)},
            )

            per_seed.append({"seed": seed, "wall_s": round(time.perf_counter() - t0, 2), "arms": arms})
            dn = arms["FHS_DeNovo_RawDNA"]
            print(
                f"[{cname} s={seed}] OOD RMSE: CNN_L2={arms['CNN_1D_L2']['ood_rmse']:.3f} "
                f"CNN_Hub={arms['CNN_1D_Huber']['ood_rmse']:.3f} | "
                f"FHS_DeNovo={dn['ood_rmse']:.3f} (RareE5={dn['rare_dimer_rmse']:.3f}, Cat={dn['ood_cat_pct']:.1f}%, "
                f"motifs={dn['n_denovo_motifs']}, true={dn['true_motif_recall_15']}/15, nodes={dn['n_nodes']}, dec={dn['decoy_hits']}) | "
                f"FHS_SupRef={arms['FHS_SuppliedDict_Ref']['ood_rmse']:.3f}",
                flush=True,
            )

        summary: Dict[str, Any] = {}
        for an in ("CNN_1D_L2", "CNN_1D_Huber", "FHS_DeNovo_RawDNA", "FHS_SuppliedDict_Ref"):
            rs = [r["arms"][an] for r in per_seed]
            sm = {
                "id_rmse_mean": round(float(np.mean([x["id_rmse"] for x in rs])), 4),
                "ood_rmse_mean": round(float(np.mean([x["ood_rmse"] for x in rs])), 4),
                "rare_dimer_rmse_mean": round(float(np.mean([x["rare_dimer_rmse"] for x in rs])), 4),
                "ood_cat_pct_mean": round(float(np.mean([x["ood_cat_pct"] for x in rs])), 2),
                "n_nodes_mean": round(float(np.mean([x["n_nodes"] for x in rs])), 2),
                "flops_mean": round(float(np.mean([x["flops"] for x in rs])), 1),
            }
            if an == "FHS_DeNovo_RawDNA":
                sm["n_denovo_motifs_mean"] = round(float(np.mean([x["n_denovo_motifs"] for x in rs])), 2)
                sm["true_motif_recall_15_mean"] = round(float(np.mean([x["true_motif_recall_15"] for x in rs])), 2)
                sm["decoy_hits_mean"] = round(float(np.mean([x["decoy_hits"] for x in rs])), 2)
            summary[an] = sm
        out[cname] = {"summary": summary, "runs": per_seed}

    res_path = ROOT / "benchmarks" / "functional_hypersphere" / "results" / "track2_raw_dna_denovo_results.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps({"wall_seconds": round(time.perf_counter() - t_all, 2), **out}, indent=2))
    print(f"\n=== TRACK 2A-RAW DE NOVO DNA SUMMARY ({time.perf_counter() - t_all:.1f}s) ===")
    for cname, _ in configs:
        print(f"\n{cname}:")
        for an, sm in out[cname]["summary"].items():
            extra_s = ""
            if an == "FHS_DeNovo_RawDNA":
                extra_s = f" Motifs={sm['n_denovo_motifs_mean']:.1f} True={sm['true_motif_recall_15_mean']:.1f}/15 Dec={sm['decoy_hits_mean']:.2f}"
            print(
                f"  {an:22s} | ID={sm['id_rmse_mean']:.4f} OOD={sm['ood_rmse_mean']:.4f} "
                f"RareE5={sm['rare_dimer_rmse_mean']:.4f} Cat={sm['ood_cat_pct_mean']:5.2f}% "
                f"Nodes={sm['n_nodes_mean']:.2f}{extra_s}"
            )
    return out


if __name__ == "__main__":
    run_raw_dna_denovo()
