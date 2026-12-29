"""Stage 3B: Visionary OOD Integrated Inside `adversarial_self_abstractor` (`tier="visionary_ood"`).

Head-to-head multi-seed (3 seeds) ablation running the ACTUAL `adversarial_self_abstractor.proposer_router.run_proposer_router`
on the confounded + depleted-epistasis + 0-count-forbidden-hole DNA regulatory benchmark (N, C=4, L=60):

  1. Blackbox_CNN              : End-to-end 1D ConvNet surrogate (standard holistic baseline)
  2. Standard_ASA              : `run_proposer_router(..., schedule=("simple", "fqw_jth", "fqw_jth", "fqw_jth"))`
  3. ASA_plus_VisionaryOOD     : `run_proposer_router(..., schedule=("simple", "fqw_jth", "visionary_ood", "visionary_ood", "fqw_jth"))`
                                 (PASSIVE — zero extra data, tests rare depleted epistasis E1 & confounder decoupling!)
  4. ASA_Visionary_ActiveProbes: Same ASA + Visionary OOD schedule augmented with 60 active visionary probe
                                 sequences (`propose_visionary_ood_probes`: PMI-negative bridges + confounder breakers)
                                 vs. 60 Random Uniform probes (`ASA_Visionary_RandomProbes` matched-budget control!).

Reports IID Test R^2, OOD Combinatorial-Shift Test R^2, OOD MSE, Accepted Terms, and Total MDL bits!
"""
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")

from adversarial_self_abstractor.proposer_router import run_mixed_self_abstraction
from visionary_creativity.asa_visionary_proposer import propose_visionary_ood_probes
from visionary_creativity.run_stage3a_standalone_ood import (
    generate_dataset,
    oracle_expression,
    seqs_to_onehot,
    Simple1DCNN,
)

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage3_ood_benchmarks")
os.makedirs(OUT_DIR, exist_ok=True)


def train_blackbox_cnn(X_tr_t, y_tr_t, X_va_t, y_va_t, seed=42, epochs=180):
    torch.manual_seed(seed)
    net = Simple1DCNN(n_filters=48, k=7).to(X_tr_t.device)
    opt = torch.optim.AdamW(net.parameters(), lr=4e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_vl, best_st = float("inf"), None
    for ep in range(epochs):
        net.train()
        opt.zero_grad()
        loss = F.mse_loss(net(X_tr_t), y_tr_t)
        loss.backward()
        opt.step()
        sched.step()
        if (ep + 1) % 3 == 0:
            net.eval()
            with torch.no_grad():
                vl = float(F.mse_loss(net(X_va_t), y_va_t).item())
            if vl < best_vl:
                best_vl = vl
                best_st = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict({k: v.to(X_tr_t.device) for k, v in best_st.items()})
    net.eval()
    return net


def eval_model_pair(model, X_iid_t, y_iid_clean, X_ood_t, y_ood_clean):
    with torch.no_grad():
        p_iid = model(X_iid_t).detach().cpu().numpy().ravel()
        p_ood = model(X_ood_t).detach().cpu().numpy().ravel()
    return dict(
        iid_r2=float(r2_score(y_iid_clean, p_iid)),
        ood_r2=float(r2_score(y_ood_clean, p_ood)),
        ood_mse=float(mean_squared_error(y_ood_clean, p_ood)),
    )


def main():
    t0 = time.time()
    # CPU keeps ASA FQW-JTH fast & completely deterministic without VRAM contention
    device = torch.device("cpu")
    seeds = [11, 22, 33]
    methods = [
        "Blackbox_CNN",
        "Standard_ASA",
        "ASA_VisionaryOOD_Passive",
        "ASA_Visionary_RandomProbes60",
        "ASA_Visionary_ActiveProbes60",
    ]
    agg = {m: {"iid_r2": [], "ood_r2": [], "ood_mse": [], "mdl_bits": [], "n_terms": [], "terms": []} for m in methods}

    print("=== STAGE 3B: ADVERSARIAL-SELF-ABSTRACTOR + VISIONARY OOD TIER (3 SEEDS) ===", flush=True)
    for sd in seeds:
        rng = np.random.default_rng(sd)
        seqs_tr, y_tr, _ = generate_dataset(800, "train_confounded", rng)
        seqs_va, y_va, _ = generate_dataset(250, "train_confounded", rng)
        seqs_iid, _, y_iid_clean = generate_dataset(400, "train_confounded", rng, noise_std=0.0)
        seqs_ood, _, y_ood_clean = generate_dataset(400, "ood_shift", rng, noise_std=0.0)

        X_tr = torch.from_numpy(seqs_to_onehot(seqs_tr)).to(device)
        y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)
        X_va = torch.from_numpy(seqs_to_onehot(seqs_va)).to(device)
        y_va_t = torch.from_numpy(y_va.astype(np.float32)).to(device)
        X_iid = torch.from_numpy(seqs_to_onehot(seqs_iid)).to(device)
        X_ood = torch.from_numpy(seqs_to_onehot(seqs_ood)).to(device)

        # 1. Blackbox CNN
        bb = train_blackbox_cnn(X_tr, y_tr_t, X_va, y_va_t, seed=sd)
        ev_bb = eval_model_pair(bb, X_iid, y_iid_clean, X_ood, y_ood_clean)
        agg["Blackbox_CNN"]["iid_r2"].append(ev_bb["iid_r2"])
        agg["Blackbox_CNN"]["ood_r2"].append(ev_bb["ood_r2"])
        agg["Blackbox_CNN"]["ood_mse"].append(ev_bb["ood_mse"])
        agg["Blackbox_CNN"]["mdl_bits"].append(0.0)
        agg["Blackbox_CNN"]["n_terms"].append(0)

        # 2. Standard ASA (simple + 3x fqw_jth)
        res_std = run_mixed_self_abstraction(
            bb, X_tr, y_tr_t, X_va, y_va_t,
            schedule=("simple", "fqw_jth", "fqw_jth", "fqw_jth"),
            fqw_tier="fast", local_w=6, max_round_seconds=8.0, seed=sd,
        )
        ev_std = eval_model_pair(res_std["model"], X_iid, y_iid_clean, X_ood, y_ood_clean)
        agg["Standard_ASA"]["iid_r2"].append(ev_std["iid_r2"])
        agg["Standard_ASA"]["ood_r2"].append(ev_std["ood_r2"])
        agg["Standard_ASA"]["ood_mse"].append(ev_std["ood_mse"])
        agg["Standard_ASA"]["mdl_bits"].append(res_std["final_stats"]["mdl_bits"])
        agg["Standard_ASA"]["n_terms"].append(res_std["n_accepted_terms"])
        agg["Standard_ASA"]["terms"].append([m["name"] for m in res_std["term_provenance"]])

        # 3. ASA + Visionary OOD Tier (PASSIVE — exact same training/val data!)
        res_vis = run_mixed_self_abstraction(
            bb, X_tr, y_tr_t, X_va, y_va_t,
            schedule=("simple", "fqw_jth", "visionary_ood", "visionary_ood", "fqw_jth", "visionary_ood"),
            fqw_tier="fast", local_w=6, max_round_seconds=8.0, seed=sd,
        )
        ev_vis = eval_model_pair(res_vis["model"], X_iid, y_iid_clean, X_ood, y_ood_clean)
        agg["ASA_VisionaryOOD_Passive"]["iid_r2"].append(ev_vis["iid_r2"])
        agg["ASA_VisionaryOOD_Passive"]["ood_r2"].append(ev_vis["ood_r2"])
        agg["ASA_VisionaryOOD_Passive"]["ood_mse"].append(ev_vis["ood_mse"])
        agg["ASA_VisionaryOOD_Passive"]["mdl_bits"].append(res_vis["final_stats"]["mdl_bits"])
        agg["ASA_VisionaryOOD_Passive"]["n_terms"].append(res_vis["n_accepted_terms"])
        agg["ASA_VisionaryOOD_Passive"]["terms"].append([m["name"] for m in res_vis["term_provenance"]])

        # 4. Matched-Budget Active Control: +60 Random Uniform Probe Sequences
        rng_p = np.random.default_rng(sd + 500)
        rnd_probes = rng_p.integers(0, 4, size=(60, 60), dtype=np.uint8)
        y_rnd_p, _ = oracle_expression(rnd_probes, noise_std=0.25, rng=rng_p)
        X_tr_r = torch.cat([X_tr, torch.from_numpy(seqs_to_onehot(rnd_probes[:48])).to(device)], dim=0)
        y_tr_r = torch.cat([y_tr_t, torch.from_numpy(y_rnd_p[:48].astype(np.float32)).to(device)], dim=0)
        X_va_r = torch.cat([X_va, torch.from_numpy(seqs_to_onehot(rnd_probes[48:])).to(device)], dim=0)
        y_va_r = torch.cat([y_va_t, torch.from_numpy(y_rnd_p[48:].astype(np.float32)).to(device)], dim=0)
        bb_r = train_blackbox_cnn(X_tr_r, y_tr_r, X_va_r, y_va_r, seed=sd + 1)
        res_rp = run_mixed_self_abstraction(
            bb_r, X_tr_r, y_tr_r, X_va_r, y_va_r,
            schedule=("simple", "fqw_jth", "visionary_ood", "visionary_ood", "fqw_jth", "visionary_ood"),
            fqw_tier="fast", local_w=6, max_round_seconds=8.0, seed=sd,
        )
        ev_rp = eval_model_pair(res_rp["model"], X_iid, y_iid_clean, X_ood, y_ood_clean)
        agg["ASA_Visionary_RandomProbes60"]["iid_r2"].append(ev_rp["iid_r2"])
        agg["ASA_Visionary_RandomProbes60"]["ood_r2"].append(ev_rp["ood_r2"])
        agg["ASA_Visionary_RandomProbes60"]["ood_mse"].append(ev_rp["ood_mse"])
        agg["ASA_Visionary_RandomProbes60"]["mdl_bits"].append(res_rp["final_stats"]["mdl_bits"])
        agg["ASA_Visionary_RandomProbes60"]["n_terms"].append(res_rp["n_accepted_terms"])
        agg["ASA_Visionary_RandomProbes60"]["terms"].append([m["name"] for m in res_rp["term_provenance"]])

        # 5. ASA + Visionary OOD Tier + 60 Active Visionary Taboo-PMI Probes!
        vis_probes = propose_visionary_ood_probes(X_tr, n_probes=60, k=6, seed=sd + 700)
        y_vis_p, _ = oracle_expression(vis_probes, noise_std=0.25, rng=rng_p)
        X_tr_v = torch.cat([X_tr, torch.from_numpy(seqs_to_onehot(vis_probes[:48])).to(device)], dim=0)
        y_tr_v = torch.cat([y_tr_t, torch.from_numpy(y_vis_p[:48].astype(np.float32)).to(device)], dim=0)
        X_va_v = torch.cat([X_va, torch.from_numpy(seqs_to_onehot(vis_probes[48:])).to(device)], dim=0)
        y_va_v = torch.cat([y_va_t, torch.from_numpy(y_vis_p[48:].astype(np.float32)).to(device)], dim=0)
        bb_v = train_blackbox_cnn(X_tr_v, y_tr_v, X_va_v, y_va_v, seed=sd + 2)
        res_ap = run_mixed_self_abstraction(
            bb_v, X_tr_v, y_tr_v, X_va_v, y_va_v,
            schedule=("simple", "fqw_jth", "visionary_ood", "visionary_ood", "visionary_ood", "fqw_jth", "visionary_ood"),
            fqw_tier="fast", local_w=6, max_round_seconds=8.0, seed=sd,
        )
        ev_ap = eval_model_pair(res_ap["model"], X_iid, y_iid_clean, X_ood, y_ood_clean)
        agg["ASA_Visionary_ActiveProbes60"]["iid_r2"].append(ev_ap["iid_r2"])
        agg["ASA_Visionary_ActiveProbes60"]["ood_r2"].append(ev_ap["ood_r2"])
        agg["ASA_Visionary_ActiveProbes60"]["ood_mse"].append(ev_ap["ood_mse"])
        agg["ASA_Visionary_ActiveProbes60"]["mdl_bits"].append(res_ap["final_stats"]["mdl_bits"])
        agg["ASA_Visionary_ActiveProbes60"]["n_terms"].append(res_ap["n_accepted_terms"])
        agg["ASA_Visionary_ActiveProbes60"]["terms"].append([m["name"] for m in res_ap["term_provenance"]])

        print(f"  [Seed {sd}] OOD R2 -> CNN={ev_bb['ood_r2']:.3f} | StdASA={ev_std['ood_r2']:.3f} | ASA+VisPassive={ev_vis['ood_r2']:.3f} | ASA+Rnd60={ev_rp['ood_r2']:.3f} | ASA+VisActive60={ev_ap['ood_r2']:.3f}", flush=True)

    summary = {}
    for m in methods:
        d = agg[m]
        summary[m] = dict(
            iid_r2_mean=round(float(np.mean(d["iid_r2"])), 4),
            ood_r2_mean=round(float(np.mean(d["ood_r2"])), 4),
            ood_r2_sd=round(float(np.std(d["ood_r2"])), 4),
            ood_mse_mean=round(float(np.mean(d["ood_mse"])), 4),
            mean_mdl_bits=round(float(np.mean(d["mdl_bits"])), 1),
            mean_n_terms=round(float(np.mean(d["n_terms"])), 2),
            example_terms_seed0=d["terms"][0] if d["terms"] else [],
        )

    out_json = os.path.join(OUT_DIR, "stage3b_asa_visionary_ood.json")
    with open(out_json, "w") as f:
        json.dump(dict(runtime_sec=round(time.time() - t0, 2), seeds=seeds, summary=summary), f, indent=2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6), dpi=160)
    fig.suptitle("Stage 3B — Visionary OOD Tier Integrated Inside `adversarial_self_abstractor` (3 Seeds)", fontsize=12.5, fontweight="bold", y=0.98)

    x = np.arange(len(methods)); w = 0.35
    ax1.bar(x - w/2, [summary[m]["iid_r2_mean"] for m in methods], width=w, color="#64748b", label="IID Test R^2")
    ax1.bar(x + w/2, [summary[m]["ood_r2_mean"] for m in methods], width=w, color="#059669", label="OOD Shift Test R^2")
    for i, m in enumerate(methods):
        ax1.text(x[i] + w/2, summary[m]["ood_r2_mean"] + 0.02, f"{summary[m]['ood_r2_mean']:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_ylim(0, 1.08); ax1.set_xticks(x); ax1.set_xticklabels([m.replace("_", "\n") for m in methods], fontsize=8.0)
    ax1.set_ylabel("Held-Out Clean R^2", fontweight="bold")
    ax1.set_title("A. IID vs. OOD Combinatorial-Shift R^2 Inside ASA", fontweight="bold")
    ax1.legend(fontsize=8.3); ax1.grid(axis="y", alpha=0.25)

    ax2.bar(x, [summary[m]["ood_mse_mean"] for m in methods], color=["#dc2626", "#f59e0b", "#2563eb", "#7c3aed", "#059669"], width=0.55)
    for i, m in enumerate(methods):
        ax2.text(x[i], summary[m]["ood_mse_mean"] + 0.04, f"{summary[m]['ood_mse_mean']:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels([m.replace("_", "\n") for m in methods], fontsize=8.0)
    ax2.set_ylabel("Held-Out OOD Shift MSE (lower = better)", fontweight="bold")
    ax2.set_title("B. OOD Error Reduction (Passive + Active Forbidden-Hole Probes)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_png = os.path.join(OUT_DIR, "stage3b_asa_visionary_ood.png")
    plt.savefig(out_png, dpi=160)
    plt.close(fig)

    print(f"\n=== STAGE 3B COMPLETE ({time.time() - t0:.1f}s) -> {out_png} ===", flush=True)
    for m, v in summary.items():
        print(f"  {m:30s} | IID R2={v['iid_r2_mean']:.4f} | OOD R2={v['ood_r2_mean']:.4f} +/- {v['ood_r2_sd']:.4f} | OOD MSE={v['ood_mse_mean']:.4f} | MDL={v['mean_mdl_bits']} | Terms={v['example_terms_seed0']}")


if __name__ == "__main__":
    main()
