"""Stage 5: Non-Additive Dynamical Visionary Self-Abstraction Across 3 Open-Style OOD Worlds.

Tests `DynamicalVisionarySelfAbstractor` (blind MDL operator competition across Additive,
Pairwise, Power-Law, Exponential Growth-Stopping ODE, Saturating Repair-Tipping Aging ODE,
and Hill Bistable Fate-Switch ODE) against Additive Linear, Pairwise Quadratic, Random Forest,
and Black-Box MLP on THREE genuinely non-additive biological worlds under extreme OOD shifts:

  World D1 — "Elephant vs. Mouse" (Growth Termination & Allochrony Across 5 Orders of Magnitude):
    - Train strictly on SMALL organisms (mouse-to-rabbit stopping times tau in [1.5, 4.5],
      adult mass ~ 10^1..10^3);
    - Test strictly OOD on GIANT organisms (elephant-to-whale stopping times tau in [8.0, 14.0],
      adult mass ~ 10^4..10^7 — 100x to 10,000x larger than ANY training example!).

  World D2 — "Why Do We Grow Old and Die?" (Michaelis-Menten Repair-Saturation Tipping Point):
    - dD/dt = eta * (t + 0.5)^alpha - beta * D / (Km + D), death at D(t) >= 10.
    - Train strictly on SHORT-LIVED fast-aging species (low repair ceiling beta, lifespan 3..16 yr);
    - Test strictly OOD on LONG-LIVED / NEAR-NEGLIGIBLE-SENESCENCE species (high repair ceiling
      beta, lifespan 25..120 yr — up to 10x beyond training lifespan!).

  World D3 — "Bistable Cis-Regulatory Enhancer Fate Switch" (Discontinuous Bifurcation):
    - Hill mutual repression du/dt = a1/(1+(v/K)^n) - g*u, dv/dt = a2/(1+(u/K)^n) - g*v.
    - Train strictly on unipolar regime (a1 > a2) + narrow transition strip;
    - Test strictly OOD across the flipped fate bifurcation (a2 > a1), BOTH passively AND after
      1 wide batch of 16 Forbidden-Hole Strong-Inference perturbations (vs 16 Random perturbations)!
"""
import json
import math
import os
import sys
import time
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
sys.path.insert(0, REPO_ROOT)

from visionary_creativity.dynamical_self_abstractor import (
    DynamicalVisionarySelfAbstractor,
    integrate_growth_stopping_ode,
    integrate_saturating_aging_ode,
    integrate_hill_bistable_ode,
)

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage5_dynamical_ood")
os.makedirs(OUT_DIR, exist_ok=True)


def fit_static_baselines(X_tr, y_tr, X_iid, y_iid, X_ood, y_ood, seed=42):
    sc = StandardScaler().fit(X_tr)
    Xtr_s, Xiid_s, Xood_s = sc.transform(X_tr), sc.transform(X_iid), sc.transform(X_ood)
    out = {}

    # 1. Additive Linear
    lin = RidgeCV(alphas=np.logspace(-4, 3, 25)).fit(Xtr_s, y_tr)
    out["Additive_Linear"] = dict(
        iid_r2=float(r2_score(y_iid, lin.predict(Xiid_s))),
        ood_r2=float(r2_score(y_ood, lin.predict(Xood_s))),
        ood_rmse=float(math.sqrt(mean_squared_error(y_ood, lin.predict(Xood_s)))),
    )

    # 2. Pairwise Quadratic
    pf = PolynomialFeatures(degree=2, include_bias=False)
    q = RidgeCV(alphas=np.logspace(-4, 3, 25)).fit(pf.fit_transform(Xtr_s), y_tr)
    out["Pairwise_Quad"] = dict(
        iid_r2=float(r2_score(y_iid, q.predict(pf.transform(Xiid_s)))),
        ood_r2=float(r2_score(y_ood, q.predict(pf.transform(Xood_s)))),
        ood_rmse=float(math.sqrt(mean_squared_error(y_ood, q.predict(pf.transform(Xood_s))))),
    )

    # 3. Random Forest
    rf = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=seed).fit(X_tr, y_tr)
    out["Random_Forest"] = dict(
        iid_r2=float(r2_score(y_iid, rf.predict(X_iid))),
        ood_r2=float(r2_score(y_ood, rf.predict(X_ood))),
        ood_rmse=float(math.sqrt(mean_squared_error(y_ood, rf.predict(X_ood)))),
    )

    # 4. Black-Box MLP
    mlp = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=600, early_stopping=True, random_state=seed).fit(Xtr_s, y_tr)
    out["Blackbox_MLP"] = dict(
        iid_r2=float(r2_score(y_iid, mlp.predict(Xiid_s))),
        ood_r2=float(r2_score(y_ood, mlp.predict(Xood_s))),
        ood_rmse=float(math.sqrt(mean_squared_error(y_ood, mlp.predict(Xood_s)))),
    )
    return out


# ==============================================================================
# WORLD D1: ELEPHANT VS. MOUSE (GROWTH TERMINATION ACROSS 5 ORDERS OF MAGNITUDE)
# ==============================================================================
def run_world_d1_elephant_vs_mouse(seeds=(11, 22, 33)):
    print("\n=== WORLD D1: ELEPHANT VS. MOUSE (GROWTH TERMINATION OOD) ===", flush=True)
    t_obs = np.array([1.0, 2.5, 4.0, 6.0, 10.0, 18.0])
    # True biophysical allochrony law:
    #   X = [g_rate, g_clock_delay, g_distractor]
    #   r = 0.55 + 0.45 * g_rate
    #   tau_stop = 1.2 + 2.6 * g_clock_delay
    #   delta = 0.70, target y = log10(M_adult) = log10(N(18.0))!
    # Notice: even in log10(M) space, growth termination is NON-ADDITIVE (r * tau_stop product
    # plus softplus saturation when tau approaches T_end), AND in linear mass space it spans 10^1..10^6!
    def _gen(n, regime, rng, noise=0.06):
        if regime == "mouse_to_dog":
            g_rate = rng.uniform(0.3, 1.1, size=n)
            g_clock = rng.uniform(0.2, 1.3, size=n)    # tau_stop in [1.7, 4.6] -> log10(M) in [0.7, 2.3]
            g_dist = rng.uniform(0.0, 1.0, size=n)
        else:  # elephant_to_whale OOD!
            g_rate = rng.uniform(0.4, 1.2, size=n)
            g_clock = rng.uniform(2.6, 4.8, size=n)    # tau_stop in [8.0, 13.7] -> log10(M) in [3.5, 6.8] (1000x-100,000x larger!)
            g_dist = rng.uniform(0.0, 1.0, size=n)
        X = np.stack([g_rate, g_clock, g_dist], axis=1)
        r = 0.55 + 0.45 * g_rate
        tau = 1.2 + 2.6 * g_clock
        traj_clean = integrate_growth_stopping_ode(r, tau, delta=0.70, t_grid=t_obs, log_n0=0.0)
        y_clean = traj_clean[:, -1]
        traj_n = traj_clean + (rng.normal(0.0, noise, size=traj_clean.shape) if noise > 0 else 0.0)
        y_n = y_clean + (rng.normal(0.0, noise, size=n) if noise > 0 else 0.0)
        return X, y_n, y_clean, traj_n

    agg = {k: {"iid_r2": [], "ood_r2": [], "ood_rmse": []} for k in ("Additive_Linear", "Pairwise_Quad", "Random_Forest", "Blackbox_MLP", "Dynamical_Visionary_SA")}
    winners = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        Xtr, ytr, _, tr_tr = _gen(140, "mouse_to_dog", rng, noise=0.06)
        Xva, yva, _, tr_va = _gen(50,  "mouse_to_dog", rng, noise=0.06)
        Xiid, _, yci, _    = _gen(100, "mouse_to_dog", rng, noise=0.0)
        Xood, _, yco, _    = _gen(100, "elephant_to_whale", rng, noise=0.0)

        base = fit_static_baselines(Xtr, ytr, Xiid, yci, Xood, yco, seed=sd)
        for k, v in base.items():
            for mk in v: agg[k][mk].append(v[mk])

        dsa = DynamicalVisionarySelfAbstractor(seed=sd).fit(Xtr, ytr, Xva, yva, t_obs=t_obs, traj_tr=tr_tr, traj_va=tr_va, mode="growth_traj")
        winners.append(dsa.winner.name)
        pi = dsa.predict(Xiid); po = dsa.predict(Xood)
        agg["Dynamical_Visionary_SA"]["iid_r2"].append(float(r2_score(yci, pi)))
        agg["Dynamical_Visionary_SA"]["ood_r2"].append(float(r2_score(yco, po)))
        agg["Dynamical_Visionary_SA"]["ood_rmse"].append(float(math.sqrt(mean_squared_error(yco, po))))
        print(f"  [Seed {sd}] Winner={dsa.winner.name} | OOD R2: Lin={base['Additive_Linear']['ood_r2']:.3f} Quad={base['Pairwise_Quad']['ood_r2']:.3f} RF={base['Random_Forest']['ood_r2']:.3f} MLP={base['Blackbox_MLP']['ood_r2']:.3f} | DynSA={agg['Dynamical_Visionary_SA']['ood_r2'][-1]:.4f}", flush=True)

    return dict(
        world="D1: Elephant vs. Mouse (Growth Stopping ODE)",
        winners=winners,
        summary={k: {mk: round(float(np.mean(v[mk])), 4) for mk in v} for k, v in agg.items()},
    )


# ==============================================================================
# WORLD D2: WHY DO WE GROW OLD AND DIE? (REPAIR-SATURATION TIPPING POINT OOD!)
# ==============================================================================
def run_world_d2_aging_tipping_point(seeds=(11, 22, 33)):
    print("\n=== WORLD D2: WHY DO WE GROW OLD AND DIE? (REPAIR-SATURATION TIPPING OOD) ===", flush=True)
    t_obs = np.array([1.0, 2.0, 3.0, 4.5, 6.0, 8.0, 11.0, 14.0])
    # True nonlinear aging physics (Karin-like saturating removal):
    #   X = [g_damage_prod, g_repair_ceiling, g_distractor]
    #   eta  = 0.14 + 0.16 * g_damage_prod
    #   beta = 0.25 + 1.15 * g_repair_ceiling
    #   alpha = 0.90, Km = 1.2, dD/dt = eta * (t + 0.5)^alpha - beta * D / (Km + D)
    #   Train strictly on SHORT-LIVED species (g_repair in [0.1, 1.0], lifespan ~ 5..22 yr)
    #   Test strictly OOD on LONG-LIVED / BOWHEAD-WHALE species (g_repair in [1.6, 3.6], lifespan ~ 35..125 yr!)
    def _gen(n, regime, rng, noise=0.30):
        if regime == "short_lived":
            g_dam = rng.uniform(0.4, 1.3, size=n)
            g_rep = rng.uniform(0.1, 1.0, size=n)
            g_dis = rng.uniform(0.0, 1.0, size=n)
        else:  # long_lived_whale OOD!
            g_dam = rng.uniform(0.4, 1.2, size=n)
            g_rep = rng.uniform(1.6, 3.6, size=n)
            g_dis = rng.uniform(0.0, 1.0, size=n)
        X = np.stack([g_dam, g_rep, g_dis], axis=1)
        eta = 0.14 + 0.16 * g_dam
        beta = 0.25 + 1.15 * g_rep
        ls_clean, traj_clean = integrate_saturating_aging_ode(eta, beta, alpha=0.90, km=1.2, t_max=150.0, dt=0.25, d_crit=10.0, return_traj_times=t_obs)
        ls_n = np.maximum(1.0, ls_clean + (rng.normal(0.0, noise, size=n) if noise > 0 else 0.0))
        traj_n = np.maximum(0.0, traj_clean + (rng.normal(0.0, 0.08, size=traj_clean.shape) if noise > 0 else 0.0))
        return X, ls_n, ls_clean, traj_n

    agg = {k: {"iid_r2": [], "ood_r2": [], "ood_rmse": []} for k in ("Additive_Linear", "Pairwise_Quad", "Random_Forest", "Blackbox_MLP", "Dynamical_Visionary_SA")}
    winners = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        Xtr, ytr, _, tr_tr = _gen(100, "short_lived", rng, noise=0.30)
        Xva, yva, _, tr_va = _gen(40,  "short_lived", rng, noise=0.30)
        Xiid, _, yci, _    = _gen(80,  "short_lived", rng, noise=0.0)
        Xood, _, yco, _    = _gen(80,  "long_lived_whale", rng, noise=0.0)

        base = fit_static_baselines(Xtr, ytr, Xiid, yci, Xood, yco, seed=sd)
        for k, v in base.items():
            for mk in v: agg[k][mk].append(v[mk])

        dsa = DynamicalVisionarySelfAbstractor(seed=sd).fit(Xtr, ytr, Xva, yva, t_obs=t_obs, traj_tr=tr_tr, traj_va=tr_va, mode="aging_traj")
        winners.append(dsa.winner.name)
        pi = dsa.predict(Xiid); po = dsa.predict(Xood)
        agg["Dynamical_Visionary_SA"]["iid_r2"].append(float(r2_score(yci, pi)))
        agg["Dynamical_Visionary_SA"]["ood_r2"].append(float(r2_score(yco, po)))
        agg["Dynamical_Visionary_SA"]["ood_rmse"].append(float(math.sqrt(mean_squared_error(yco, po))))
        print(f"  [Seed {sd}] Winner={dsa.winner.name} (params={dsa.winner.params}) | OOD R2: Lin={base['Additive_Linear']['ood_r2']:.3f} Quad={base['Pairwise_Quad']['ood_r2']:.3f} RF={base['Random_Forest']['ood_r2']:.3f} MLP={base['Blackbox_MLP']['ood_r2']:.3f} | DynSA={agg['Dynamical_Visionary_SA']['ood_r2'][-1]:.4f}", flush=True)

    return dict(
        world="D2: Aging Repair-Saturation Tipping ODE",
        winners=winners,
        summary={k: {mk: round(float(np.mean(v[mk])), 4) for mk in v} for k, v in agg.items()},
    )


# ==============================================================================
# WORLD D3: BISTABLE ENHANCER FATE SWITCH + FORBIDDEN-HOLE ACTIVE PERTURBATION!
# ==============================================================================
def run_world_d3_bistable_switch(seeds=(11, 22, 33)):
    print("\n=== WORLD D3: BISTABLE ENHANCER FATE SWITCH (DISCONTINUOUS BIFURCATION OOD) ===", flush=True)
    def _oracle(X, noise=0.04, rng=None):
        a1 = 0.6 + 2.2 * X[:, 0]
        a2 = 0.6 + 2.2 * X[:, 1]
        yc = integrate_hill_bistable_ode(a1, a2, hill_n=4.0, K_half=1.0, gamma=1.0)
        y = yc + (rng.normal(0.0, noise, size=len(X)) if (noise > 0 and rng is not None) else 0.0)
        return y, yc

    agg = {k: {"iid_r2": [], "ood_r2": [], "ood_rmse": []}
           for k in ("Additive_Linear", "Pairwise_Quad", "Random_Forest", "Blackbox_MLP",
                     "DynSA_Passive", "DynSA_plus16RndProbes", "DynSA_plus16ForbiddenHoleProbes")}
    winners = []

    for sd in seeds:
        rng = np.random.default_rng(sd)
        # Train mostly on Fate-A regime (x0 > x1 - 0.05): almost all training points sit on upper branch!
        X_all = rng.uniform(0.0, 1.5, size=(1200, 3))
        mask_tr = (X_all[:, 0] - X_all[:, 1]) > -0.06
        mask_ood = (X_all[:, 0] - X_all[:, 1]) <= 0.08  # Flipped + transition bifurcation regime!
        Xtr = X_all[mask_tr][:120]; Xva = X_all[mask_tr][120:170]; Xiid = X_all[mask_tr][170:250]
        Xood = X_all[mask_ood][:100]
        cand_pool = X_all[250:750]  # Wide unmeasured experimental candidate pool spanning full space!

        ytr, _ = _oracle(Xtr, noise=0.04, rng=rng)
        yva, _ = _oracle(Xva, noise=0.04, rng=rng)
        _, yci = _oracle(Xiid, noise=0.0)
        _, yco = _oracle(Xood, noise=0.0)

        base = fit_static_baselines(Xtr, ytr, Xiid, yci, Xood, yco, seed=sd)
        for k, v in base.items():
            for mk in v: agg[k][mk].append(v[mk])

        # Passive Dynamical SA
        dsa = DynamicalVisionarySelfAbstractor(target_is_positive=False, seed=sd).fit(Xtr, ytr, Xva, yva, mode="switch")
        winners.append(dsa.winner.name)
        pi = dsa.predict(Xiid); po = dsa.predict(Xood)
        agg["DynSA_Passive"]["iid_r2"].append(float(r2_score(yci, pi)))
        agg["DynSA_Passive"]["ood_r2"].append(float(r2_score(yco, po)))
        agg["DynSA_Passive"]["ood_rmse"].append(float(math.sqrt(mean_squared_error(yco, po))))

        # Active Batch (+16 Random Probes vs +16 Forbidden-Hole Strong-Inference Probes!)
        rnd_idx = rng.choice(len(cand_pool), size=16, replace=False)
        X_rnd_p = cand_pool[rnd_idx]; y_rnd_p, _ = _oracle(X_rnd_p, noise=0.04, rng=rng)
        dsa_r = DynamicalVisionarySelfAbstractor(target_is_positive=False, seed=sd + 1).fit(
            np.vstack([Xtr, X_rnd_p[:12]]), np.concatenate([ytr, y_rnd_p[:12]]),
            np.vstack([Xva, X_rnd_p[12:]]), np.concatenate([yva, y_rnd_p[12:]]), mode="switch"
        )
        agg["DynSA_plus16RndProbes"]["iid_r2"].append(float(r2_score(yci, dsa_r.predict(Xiid))))
        agg["DynSA_plus16RndProbes"]["ood_r2"].append(float(r2_score(yco, dsa_r.predict(Xood))))
        agg["DynSA_plus16RndProbes"]["ood_rmse"].append(float(math.sqrt(mean_squared_error(yco, dsa_r.predict(Xood)))))

        X_fh_p = dsa.propose_forbidden_hole_probes(Xtr, cand_pool, n_probes=16)
        y_fh_p, _ = _oracle(X_fh_p, noise=0.04, rng=rng)
        dsa_fh = DynamicalVisionarySelfAbstractor(target_is_positive=False, seed=sd + 2).fit(
            np.vstack([Xtr, X_fh_p[:12]]), np.concatenate([ytr, y_fh_p[:12]]),
            np.vstack([Xva, X_fh_p[12:]]), np.concatenate([yva, y_fh_p[12:]]), mode="switch"
        )
        agg["DynSA_plus16ForbiddenHoleProbes"]["iid_r2"].append(float(r2_score(yci, dsa_fh.predict(Xiid))))
        agg["DynSA_plus16ForbiddenHoleProbes"]["ood_r2"].append(float(r2_score(yco, dsa_fh.predict(Xood))))
        agg["DynSA_plus16ForbiddenHoleProbes"]["ood_rmse"].append(float(math.sqrt(mean_squared_error(yco, dsa_fh.predict(Xood)))))

        print(f"  [Seed {sd}] Winner={dsa.winner.name}->{dsa_fh.winner.name} | OOD R2: Lin={base['Additive_Linear']['ood_r2']:.3f} RF={base['Random_Forest']['ood_r2']:.3f} MLP={base['Blackbox_MLP']['ood_r2']:.3f} | DynPass={agg['DynSA_Passive']['ood_r2'][-1]:.3f} | +16Rnd={agg['DynSA_plus16RndProbes']['ood_r2'][-1]:.3f} | +16ForbHole={agg['DynSA_plus16ForbiddenHoleProbes']['ood_r2'][-1]:.3f}", flush=True)

    return dict(
        world="D3: Bistable Enhancer Fate Switch ODE",
        winners=winners,
        summary={k: {mk: round(float(np.mean(v[mk])), 4) for mk in v} for k, v in agg.items()},
    )


def plot_stage5(r1, r2, r3, out_png):
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6), dpi=160)
    fig.suptitle("Stage 5 — Dynamical Visionary Self-Abstraction: Breaking Static Additive Exhaustion Across 3 Non-Additive OOD Worlds", fontsize=12.5, fontweight="bold", y=0.98)

    for ax, res, keys, title in [
        (axes[0], r1, ["Additive_Linear", "Pairwise_Quad", "Random_Forest", "Blackbox_MLP", "Dynamical_Visionary_SA"],
         "A. Elephant vs. Mouse\n(Growth Stopping OOD: 1000x–100,000x Mass!)"),
        (axes[1], r2, ["Additive_Linear", "Pairwise_Quad", "Random_Forest", "Blackbox_MLP", "Dynamical_Visionary_SA"],
         "B. Why Do We Grow Old & Die?\n(Repair-Saturation Tipping OOD: 10x Lifespan!)"),
        (axes[2], r3, ["Additive_Linear", "Random_Forest", "Blackbox_MLP", "DynSA_Passive", "DynSA_plus16RndProbes", "DynSA_plus16ForbiddenHoleProbes"],
         "C. Bistable Enhancer Fate Switch\n(Flipped Bifurcation OOD + Active Hole Probes)"),
    ]:
        x = np.arange(len(keys))
        rmses = [res["summary"][k]["ood_rmse"] for k in keys]
        r2s = [res["summary"][k]["ood_r2"] for k in keys]
        cols = ["#059669" if ("Dynamical" in k or "ForbiddenHole" in k) else ("#2563eb" if "DynSA" in k else "#64748b") for k in keys]
        ax.bar(x, rmses, color=cols, width=0.58)
        for i, (rm, r2) in enumerate(zip(rmses, r2s)):
            ax.text(x[i], rm + max(rmses) * 0.025, f"RMSE={rm:.2f}\n(R2={r2:+.2f})", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if cols[i] == "#059669" else "normal")
        ax.set_ylim(0, max(rmses) * 1.24)
        ax.set_xticks(x); ax.set_xticklabels([k.replace("_", "\n") for k in keys], fontsize=7.4)
        ax.set_ylabel("Strict OOD Extrapolation RMSE (lower = better)", fontweight="bold")
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_png, dpi=160)
    plt.close(fig)


def main():
    t0 = time.time()
    r1 = run_world_d1_elephant_vs_mouse()
    r2 = run_world_d2_aging_tipping_point()
    r3 = run_world_d3_bistable_switch()

    out_png = os.path.join(OUT_DIR, "stage5_dynamical_ood_worlds.png")
    plot_stage5(r1, r2, r3, out_png)
    out_json = os.path.join(OUT_DIR, "stage5_dynamical_ood_worlds.json")
    with open(out_json, "w") as f:
        json.dump(dict(runtime_sec=round(time.time() - t0, 2), D1=r1, D2=r2, D3=r3), f, indent=2)
    print(f"\n=== STAGE 5 COMPLETE ({time.time() - t0:.1f}s) -> {out_png} ===", flush=True)


if __name__ == "__main__":
    main()
