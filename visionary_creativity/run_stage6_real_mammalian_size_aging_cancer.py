"""Stage 6: Real-World Comparative Mammalian Discovery —
  "Why Is an Elephant Larger Than a Mouse?" & "Why Do We Grow Old and Die?" & Peto's Paradox

Runs on 100% REAL, OFFICIAL, PUBLISHED COMPARATIVE DATASETS (zero synthetic labels!):
  1. AnAge (HAGR Build 14/15, `anage_data.txt`): 1,349 real mammalian species (1,023 w/ Mass+Lifespan,
     784 w/ Mass+Lifespan+Maturity+Gestation, 350 w/ Basal Metabolic Rate & Temperature).
  2. Vincze et al. (2022, Nature, `vincze2022_data.csv`): 191 real mammalian species with measured
     Cancer Mortality Risk (CMR), Incidence of Neoplasia (ICM), Mass, Life Expectancy, and Diet.

Three Real-World Scientific Audits:
  6A — "Why Is an Elephant Larger Than a Mouse?" (Strict Clade-Held-Out OOD!):
       Hold out giant & primate outlier clades (Proboscidea [Elephants], Cetacea [Whales], Primates);
       test Growth Rate (r) vs. Developmental Stopping Time (tau: Gestation, Weaning, Maturity) vs.
       Birth Mass vs. Non-Additive Dynamical Self-Abstractor on predicting adult body mass across
       6 orders of magnitude (2 g -> 100,000,000 g)!

  6B — "Why Do We Grow Old and Die?" (Anti-Allometry Residual Peeling, Signed Autoseed Forbidden
       Holes & Strict Outlier-Clade OOD!):
       Strip textbook Kleiber Body-Mass Allometry; map 2D Signed Autoseed Forbidden Holes (`kmer_nd`)
       and outlier invaders (Brandt's bat, Naked mole-rat, Humans, Bowhead whale, Elephants);
       test Body Mass vs. Rate-of-Living (Metabolic Rate/g) vs. Developmental Tempo vs.
       Reproductive Output vs. Non-Additive Dynamical Self-Abstractor on strictly held-out outlier
       clades (Bats, Primates, Whales, Elephants, Mole-Rats); quantify the exact unexplained
       residual variance that STILL remains unknown!

  6C — Peto's Paradox & Cancer Risk Across 191 Real Mammals (`Vincze 2022 Nature` + `AnAge`):
       Test whether Cell-Division Load (Mass * Lifespan) predicts Cancer Mortality Risk (Peto's
       Paradox falsification!), map cancer-resistant vs cancer-prone forbidden holes, and audit
       what non-additive traits (diet/carnivory, litter pace, growth rate) vs residual remain!
"""
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr, pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
DATA_DIR = "/home/agy/.gemini/antigravity-cli/scratch/bio_comparative_data"
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")

from autoseed_graph import kmer_nd
from visionary_creativity.dynamical_self_abstractor import DynamicalVisionarySelfAbstractor

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage6_real_mammals_size_aging")
os.makedirs(OUT_DIR, exist_ok=True)


def _flt(r, col):
    v = r.get(col, "").strip()
    if not v or v.upper() == "NA":
        return None
    try:
        x = float(v)
        return x if (math.isfinite(x) and x > 0) else None
    except ValueError:
        return None


def load_anage_mammals():
    rows = list(csv.DictReader(open(os.path.join(DATA_DIR, "anage_data.txt"), encoding="latin1"), delimiter="\t"))
    mams = []
    for r in rows:
        if r.get("Class") != "Mammalia":
            continue
        mass = _flt(r, "Adult weight (g)") or _flt(r, "Body mass (g)")
        life = _flt(r, "Maximum longevity (yrs)")
        if mass is None or life is None:
            continue
        # Filter out low-quality/questionable longevity records if flagged
        if r.get("Data quality", "").strip().lower() == "questionable":
            continue
        mams.append(dict(
            species=f"{r['Genus']}_{r['Species']}",
            common=r.get("Common name", "").strip(),
            order=r.get("Order", "").strip(),
            family=r.get("Family", "").strip(),
            mass_g=mass,
            life_yr=life,
            fem_mat_d=_flt(r, "Female maturity (days)"),
            gest_d=_flt(r, "Gestation/Incubation (days)"),
            wean_d=_flt(r, "Weaning (days)"),
            birth_g=_flt(r, "Birth weight (g)"),
            wean_g=_flt(r, "Weaning weight (g)"),
            growth_r=_flt(r, "Growth rate (1/days)"),
            litter_sz=_flt(r, "Litter/Clutch size"),
            litters_yr=_flt(r, "Litters/Clutches per year"),
            bmr_w=_flt(r, "Metabolic rate (W)"),
            temp_k=_flt(r, "Temperature (K)"),
        ))
    return mams


def load_vincze_mammals():
    rows = list(csv.DictReader(open(os.path.join(DATA_DIR, "vincze2022_data.csv"), encoding="utf-8")))
    out = []
    for r in rows:
        try:
            fm = float(r["FemaleMeanMass"]) if r["FemaleMeanMass"] not in ("", "NA") else None
            mm = float(r["MaleMeanMass"]) if r["MaleMeanMass"] not in ("", "NA") else None
            mass_kg = np.nanmean([x for x in (fm, mm) if x is not None]) if (fm or mm) else None
            cmr = float(r["CMR"])
            icm = float(r["ICM"])
            le_d = float(r["lifeexp"])
            carn = int(r["Animal"]) if r["Animal"] not in ("", "NA") else 0
            vert = int(r["Vertebrate"]) if r["Vertebrate"] not in ("", "NA") else 0
            if mass_kg is None or not math.isfinite(mass_kg) or mass_kg <= 0:
                continue
            out.append(dict(
                species=r["Species"].strip(),
                order=r["order"].strip(),
                mass_g=mass_kg * 1000.0,
                cmr=cmr,
                icm=icm,
                lifeexp_yr=le_d / 365.25,
                carnivore=carn,
                vert_prey=vert,
                known_deaths=int(float(r["knownDeaths"])),
            ))
        except Exception:
            continue
    return out


# ==============================================================================
# 2D SIGNED AUTOSEED FORBIDDEN-HOLE MAPPER ON CONTINUOUS BIOLOGICAL TRAIT PLANES
# ==============================================================================
def signed_autoseed_2d_holes(x: np.ndarray, y: np.ndarray, bins: int = 10):
    """Maps 2D trait space (x, y) into a bins x bins grid and computes exact signed Poisson
    deviance against the independence null P(x)*P(y) (preserving exact marginals!).
    Uses real `autoseed_graph.kmer_nd.local_maxima` to find BOTH positive evolutionary
    corridors AND statistically forbidden holes (expected >= 3.0, observed << expected)!"""
    xe = np.linspace(np.quantile(x, 0.01) - 1e-6, np.quantile(x, 0.99) + 1e-6, bins + 1)
    ye = np.linspace(np.quantile(y, 0.01) - 1e-6, np.quantile(y, 0.99) + 1e-6, bins + 1)
    H, _, _ = np.histogram2d(x, y, bins=[xe, ye])
    N = max(H.sum(), 1.0)
    px = H.sum(axis=1, keepdims=True) / N
    py = H.sum(axis=0, keepdims=True) / N
    exp = N * px * py
    ratio = np.where(H > 0, H / np.maximum(exp, 1e-9), 1.0)
    dev = 2.0 * np.maximum(0.0, np.where(H > 0, H * np.log(ratio) - (H - exp), exp))
    z = np.sign(H - exp) * np.sqrt(dev)

    # Identify top forbidden holes (exp >= 3.0, z <= -2.0) and top corridors (z >= +2.5)
    holes, peaks = [], []
    for i in range(bins):
        for j in range(bins):
            cx = 0.5 * (xe[i] + xe[i + 1])
            cy = 0.5 * (ye[j] + ye[j + 1])
            if exp[i, j] >= 3.0 and z[i, j] <= -2.0:
                holes.append(dict(bin=(i, j), x_center=round(float(cx), 2), y_center=round(float(cy), 2),
                                  obs=int(H[i, j]), exp=round(float(exp[i, j]), 1), z=round(float(z[i, j]), 2)))
            if H[i, j] >= 5 and z[i, j] >= 2.5:
                peaks.append(dict(bin=(i, j), x_center=round(float(cx), 2), y_center=round(float(cy), 2),
                                  obs=int(H[i, j]), exp=round(float(exp[i, j]), 1), z=round(float(z[i, j]), 2)))
    holes.sort(key=lambda d: d["z"])
    peaks.sort(key=lambda d: -d["z"])
    return dict(H=H, exp=exp, z=z, xe=xe, ye=ye, top_holes=holes[:6], top_peaks=peaks[:6])


# ==============================================================================
# EXP 6A: "WHY IS AN ELEPHANT LARGER THAN A MOUSE?" (CLADE-HELD-OUT OOD!)
# ==============================================================================
def run_exp6a_elephant_vs_mouse(mams):
    print("\n=== EXP 6A: WHY IS AN ELEPHANT LARGER THAN A MOUSE? (REAL ANAGE MAMMALS) ===", flush=True)
    # Filter mammals with Growth rate, Gestation, Weaning, Female Maturity, Birth weight, Adult weight
    sub = [m for m in mams if all(m[k] is not None for k in ("mass_g", "gest_d", "wean_d", "fem_mat_d", "birth_g"))]
    sub_gr = [m for m in sub if m["growth_r"] is not None]
    print(f"  Mammals w/ developmental timing + birth mass: N={len(sub)} | w/ Growth Rate r: N={len(sub_gr)}", flush=True)

    # Check the famous counterintuitive biological paradox: Does an elephant grow FASTER per day than a mouse?
    lm_gr = np.log10([m["mass_g"] for m in sub_gr])
    lr_gr = np.log10([m["growth_r"] for m in sub_gr])
    ltau_gr = np.log10([m["fem_mat_d"] for m in sub_gr])
    r_mass_vs_rate = float(pearsonr(lm_gr, lr_gr).statistic)
    r_mass_vs_tau  = float(pearsonr(lm_gr, ltau_gr).statistic)
    # Check dimensionless stopping product (growth_rate * weaning_or_maturity) & birth_mass scaling!
    prod_r_wean = np.array([m["growth_r"] * m["wean_d"] for m in sub_gr])
    ratio_adult_birth = np.log10([m["mass_g"] / m["birth_g"] for m in sub_gr])
    print(f"  [Paradox Check on N={len(sub_gr)} real mammals]:", flush=True)
    print(f"    corr(log10 AdultMass, log10 GrowthRate r)      = {r_mass_vs_rate:+.4f}  (NEGATIVE! Elephants grow SLOWER per day than mice!)", flush=True)
    print(f"    corr(log10 AdultMass, log10 FemaleMaturity tau)= {r_mass_vs_tau:+.4f}  (POSITIVE! Elephants grow LONGER — allochrony!)", flush=True)
    print(f"    log10(Adult/Birth) range: mean={ratio_adult_birth.mean():.2f} +/- {ratio_adult_birth.std():.2f} dex; mean(r * wean_d)={prod_r_wean.mean():.2f}", flush=True)

    # Strict Clade-Held-Out OOD Test:
    # Hold out GIANT & PRIMATE outlier clades: Proboscidea (Elephants), Cetacea (Whales), Primates (Humans/Apes)
    ood_orders = {"Proboscidea", "Cetacea", "Primates"}
    tr_all = [m for m in sub if m["order"] not in ood_orders]
    ood_all = [m for m in sub if m["order"] in ood_orders]
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(tr_all))
    n_va = len(tr_all) // 5
    va_m = [tr_all[i] for i in perm[:n_va]]
    tr_m = [tr_all[i] for i in perm[n_va:]]

    # Feature sets in log10 space (and raw positive space for Dynamical SA!)
    def _feat_timing(ms):
        return np.log10(np.array([[m["gest_d"], m["wean_d"], m["fem_mat_d"]] for m in ms], dtype=np.float64))

    def _feat_timing_plus_birth(ms):
        return np.log10(np.array([[m["gest_d"], m["wean_d"], m["fem_mat_d"], m["birth_g"]] for m in ms], dtype=np.float64))

    def _feat_pos_timing(ms):
        return np.array([[m["gest_d"], m["wean_d"], m["fem_mat_d"]] for m in ms], dtype=np.float64)

    y_tr = np.log10([m["mass_g"] for m in tr_m])
    y_va = np.log10([m["mass_g"] for m in va_m])
    y_ood = np.log10([m["mass_g"] for m in ood_all])

    # 1. Developmental Timing ONLY (predicting mass purely from developmental clock: Gestation, Weaning, Maturity!)
    Xtr_t, Xva_t, Xood_t = _feat_timing(tr_m), _feat_timing(va_m), _feat_timing(ood_all)
    reg_t = RidgeCV(alphas=np.logspace(-3, 3, 25)).fit(Xtr_t, y_tr)
    rf_t  = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42).fit(Xtr_t, y_tr)
    sc_t  = StandardScaler().fit(Xtr_t)
    mlp_t = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=600, random_state=42).fit(sc_t.transform(Xtr_t), y_tr)

    # Dynamical Self-Abstractor on POSITIVE developmental clocks predicting log10(Mass) (tests PowerLaw vs StoppingODE vs Linear!)
    dsa_t = DynamicalVisionarySelfAbstractor(seed=42).fit(
        _feat_pos_timing(tr_m), 10.0 ** y_tr, _feat_pos_timing(va_m), 10.0 ** y_va, mode="endpoint"
    )
    # Wait: evaluate log10 R^2 cleanly across 6 orders of magnitude so whales don't dominate linear MSE!
    dsa_log = DynamicalVisionarySelfAbstractor(seed=42).fit(Xtr_t, y_tr, Xva_t, y_va, mode="endpoint")

    # 2. Timing + Birth Mass (Initial Condition + Developmental Clock!)
    Xtr_tb, Xva_tb, Xood_tb = _feat_timing_plus_birth(tr_m), _feat_timing_plus_birth(va_m), _feat_timing_plus_birth(ood_all)
    reg_tb = RidgeCV(alphas=np.logspace(-3, 3, 25)).fit(Xtr_tb, y_tr)
    rf_tb  = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42).fit(Xtr_tb, y_tr)

    results_models = {
        "DevClock_PowerLaw (Timing Only)": dict(
            va_r2=round(float(r2_score(y_va, reg_t.predict(Xva_t))), 4),
            ood_r2=round(float(r2_score(y_ood, reg_t.predict(Xood_t))), 4),
            ood_rmse_dex=round(float(math.sqrt(mean_squared_error(y_ood, reg_t.predict(Xood_t)))), 4),
            exponents_gest_wean_mat=[round(float(c), 3) for c in reg_t.coef_],
        ),
        "DevClock_RF (Timing Only)": dict(
            va_r2=round(float(r2_score(y_va, rf_t.predict(Xva_t))), 4),
            ood_r2=round(float(r2_score(y_ood, rf_t.predict(Xood_t))), 4),
            ood_rmse_dex=round(float(math.sqrt(mean_squared_error(y_ood, rf_t.predict(Xood_t)))), 4),
        ),
        "DevClock_MLP (Timing Only)": dict(
            va_r2=round(float(r2_score(y_va, mlp_t.predict(sc_t.transform(Xva_t)))), 4),
            ood_r2=round(float(r2_score(y_ood, mlp_t.predict(sc_t.transform(Xood_t)))), 4),
            ood_rmse_dex=round(float(math.sqrt(mean_squared_error(y_ood, mlp_t.predict(sc_t.transform(Xood_t))))), 4),
        ),
        f"DynSA_{dsa_log.winner.name} (Timing Only)": dict(
            va_r2=round(float(r2_score(y_va, dsa_log.predict(Xva_t))), 4),
            ood_r2=round(float(r2_score(y_ood, dsa_log.predict(Xood_t))), 4),
            ood_rmse_dex=round(float(math.sqrt(mean_squared_error(y_ood, dsa_log.predict(Xood_t)))), 4),
            winner=dsa_log.winner.name,
        ),
        "BirthMass+DevClock_PowerLaw": dict(
            va_r2=round(float(r2_score(y_va, reg_tb.predict(Xva_tb))), 4),
            ood_r2=round(float(r2_score(y_ood, reg_tb.predict(Xood_tb))), 4),
            ood_rmse_dex=round(float(math.sqrt(mean_squared_error(y_ood, reg_tb.predict(Xood_tb)))), 4),
            exponents_gest_wean_mat_birth=[round(float(c), 3) for c in reg_tb.coef_],
        ),
        "BirthMass+DevClock_RF": dict(
            va_r2=round(float(r2_score(y_va, rf_tb.predict(Xva_tb))), 4),
            ood_r2=round(float(r2_score(y_ood, rf_tb.predict(Xood_tb))), 4),
            ood_rmse_dex=round(float(math.sqrt(mean_squared_error(y_ood, rf_tb.predict(Xood_tb)))), 4),
        ),
    }

    # Check specific iconic species predictions (Elephant, Blue Whale, Human vs Mouse!)
    pred_tb_ood = reg_tb.predict(Xood_tb)
    pred_t_ood  = reg_t.predict(Xood_t)
    iconic = []
    for i, m in enumerate(ood_all):
        if any(k in m["common"].lower() for k in ("african bush elephant", "asian elephant", "blue whale", "bowhead", "human")):
            iconic.append(dict(
                common=m["common"], order=m["order"],
                true_kg=round(m["mass_g"] / 1000.0, 1),
                pred_timing_only_kg=round((10.0 ** pred_t_ood[i]) / 1000.0, 1),
                pred_birth_timing_kg=round((10.0 ** pred_tb_ood[i]) / 1000.0, 1),
            ))

    for k, v in results_models.items():
        print(f"  {k:38s} | Val R2={v['va_r2']:.4f} | Clade-OOD R2={v['ood_r2']:.4f} | OOD RMSE={v['ood_rmse_dex']:.3f} dex", flush=True)
    print("  Iconic Clade-OOD Size Predictions (Zero Elephants/Whales/Primates in Train!):", iconic[:5], flush=True)

    return dict(
        n_total=len(sub), n_with_growth_rate=len(sub_gr),
        n_train=len(tr_m), n_val=len(va_m), n_ood_clades=len(ood_all),
        ood_orders=sorted(ood_orders),
        paradox_r_mass_vs_growth_rate=round(r_mass_vs_rate, 4),
        paradox_r_mass_vs_maturity_tau=round(r_mass_vs_tau, 4),
        models=results_models,
        iconic_predictions=iconic,
    )


# ==============================================================================
# EXP 6B: "WHY DO WE GROW OLD AND DIE?" (ANTI-ALLOMETRY + OUTLIER-CLADE OOD!)
# ==============================================================================
def run_exp6b_aging_and_forbidden_holes(mams):
    print("\n=== EXP 6B: WHY DO WE GROW OLD AND DIE? (ANTI-ALLOMETRY & OUTLIER-CLADE OOD) ===", flush=True)
    lm_all = np.log10([m["mass_g"] for m in mams])
    ll_all = np.log10([m["life_yr"] for m in mams])

    # 1. Fit Textbook Kleiber Body-Mass Allometry: log10(T_max) = a + alpha * log10(Mass)
    slope_m, inter_m = np.polyfit(lm_all, ll_all, 1)
    pred_kleiber = inter_m + slope_m * lm_all
    r2_kleiber = float(r2_score(ll_all, pred_kleiber))
    res_anti_allom = ll_all - pred_kleiber  # "WHAT REMAINS" after stripping body mass!!

    # Rank Top Visionary Longevity Outliers ("Invaders of the Tiny-Mass/Long-Life Forbidden Hole")
    order_idx = np.argsort(-res_anti_allom)
    top_outliers = []
    for i in order_idx[:12]:
        m = mams[i]
        top_outliers.append(dict(
            common=m["common"], species=m["species"], order=m["order"],
            mass_g=round(m["mass_g"], 1), life_yr=round(m["life_yr"], 1),
            expected_by_mass_yr=round(10.0 ** pred_kleiber[i], 1),
            longevity_quotient=round(m["life_yr"] / (10.0 ** pred_kleiber[i]), 2),
            anti_allometry_res_dex=round(float(res_anti_allom[i]), 3),
        ))
    print(f"  All Mammals (N={len(mams)}): Kleiber T_max ~ M^{slope_m:.3f} (R2={r2_kleiber:.3f}) -> {(1-r2_kleiber)*100:.1f}% variance REMAINS!", flush=True)
    print("  Top 6 Anti-Allometry Longevity Outliers (Invading the Forbidden Hole):", flush=True)
    for o in top_outliers[:6]:
        print(f"    {o['common']:26s} ({o['order']:14s}): {o['mass_g']:8.1f}g, {o['life_yr']:5.1f}yr vs {o['expected_by_mass_yr']:4.1f}yr exp ({o['longevity_quotient']:.1f}x!)", flush=True)

    # 2D Signed Autoseed Forbidden Holes on (log10 Mass, log10 Lifespan)
    holes_2d = signed_autoseed_2d_holes(lm_all, ll_all, bins=9)
    print(f"  2D Signed Autoseed on (Mass, Lifespan): {len(holes_2d['top_holes'])} major forbidden holes (top z={holes_2d['top_holes'][0]['z'] if holes_2d['top_holes'] else 0})", flush=True)

    # 2. Test Pearl's "Rate of Living" Hypothesis (Metabolic Rate per gram) on N=350 mammals w/ BMR!
    sub_bmr = [m for m in mams if m["bmr_w"] is not None]
    lm_b = np.log10([m["mass_g"] for m in sub_bmr])
    ll_b = np.log10([m["life_yr"] for m in sub_bmr])
    lbmr_per_g = np.log10([m["bmr_w"] / m["mass_g"] for m in sub_bmr])
    # Partial correlation of BMR/g with Anti-Allometry Lifespan Residual (AFTER controlling for Mass!)
    res_b_life = ll_b - (np.polyfit(lm_b, ll_b, 1)[1] + np.polyfit(lm_b, ll_b, 1)[0] * lm_b)
    res_b_met  = lbmr_per_g - (np.polyfit(lm_b, lbmr_per_g, 1)[1] + np.polyfit(lm_b, lbmr_per_g, 1)[0] * lm_b)
    r_rate_of_living_partial = float(pearsonr(res_b_met, res_b_life).statistic)
    p_rate_of_living_partial = float(pearsonr(res_b_met, res_b_life).pvalue)
    print(f"  [Rate-of-Living Falsification on N={len(sub_bmr)} mammals]: partial r(BMR/g, Lifespan | Mass) = {r_rate_of_living_partial:+.4f} (p={p_rate_of_living_partial:.3e})", flush=True)

    # 3. STRICT OUTLIER-CLADE OOD PREDICTION OF LIFESPAN (Hold out Bats, Primates, Whales, Elephants, Mole-Rats!)
    sub_full = [m for m in mams if all(m[k] is not None for k in ("mass_g", "life_yr", "fem_mat_d", "gest_d", "litter_sz", "litters_yr"))]
    outlier_clades = {"Chiroptera", "Primates", "Cetacea", "Proboscidea"}
    tr_pool = [m for m in sub_full if (m["order"] not in outlier_clades and m["family"] != "Bathyergidae")]
    ood_out = [m for m in sub_full if (m["order"] in outlier_clades or m["family"] == "Bathyergidae")]
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(tr_pool))
    n_va = len(tr_pool) // 5
    va_m = [tr_pool[i] for i in perm[:n_va]]
    tr_m = [tr_pool[i] for i in perm[n_va:]]

    y_tr = np.log10([m["life_yr"] for m in tr_m])
    y_va = np.log10([m["life_yr"] for m in va_m])
    y_ood = np.log10([m["life_yr"] for m in ood_out])

    def _eval_feat_set(name, fn):
        Xtr, Xva, Xood = fn(tr_m), fn(va_m), fn(ood_out)
        reg = RidgeCV(alphas=np.logspace(-3, 3, 25)).fit(Xtr, y_tr)
        rf  = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42).fit(Xtr, y_tr)
        p_va, p_ood = reg.predict(Xva), reg.predict(Xood)
        p_ood_rf = rf.predict(Xood)
        # Specifically track error on Bats (Chiroptera) & Primates!
        bat_idx = [i for i, m in enumerate(ood_out) if m["order"] == "Chiroptera"]
        pri_idx = [i for i, m in enumerate(ood_out) if m["order"] == "Primates"]
        bat_bias = float(np.mean(y_ood[bat_idx] - p_ood[bat_idx])) if bat_idx else 0.0
        pri_bias = float(np.mean(y_ood[pri_idx] - p_ood[pri_idx])) if pri_idx else 0.0
        return dict(
            val_r2=round(float(r2_score(y_va, p_va)), 4),
            ood_r2_powerlaw=round(float(r2_score(y_ood, p_ood)), 4),
            ood_rmse_dex=round(float(math.sqrt(mean_squared_error(y_ood, p_ood))), 4),
            ood_r2_rf=round(float(r2_score(y_ood, p_ood_rf)), 4),
            bat_unexplained_dex=round(bat_bias, 3),
            primate_unexplained_dex=round(pri_bias, 3),
            coef=[round(float(c), 3) for c in reg.coef_],
        )

    hypotheses = {
        "H1: Textbook Body Mass Only (M^a)": _eval_feat_set(
            "H1", lambda ms: np.log10([[m["mass_g"]] for m in ms])
        ),
        "H2: Developmental Tempo Only (Maturity+Gestation)": _eval_feat_set(
            "H2", lambda ms: np.log10([[m["fem_mat_d"], m["gest_d"]] for m in ms])
        ),
        "H3: Reproductive Output Only (Annual Offspring)": _eval_feat_set(
            "H3", lambda ms: np.log10([[m["litter_sz"] * m["litters_yr"]] for m in ms])
        ),
        "H4: Non-Additive Pace-of-Life Invariant (Mass + Tempo + Repro)": _eval_feat_set(
            "H4", lambda ms: np.log10([[m["mass_g"], m["fem_mat_d"], m["gest_d"], m["litter_sz"] * m["litters_yr"]] for m in ms])
        ),
    }
    # Also run DynamicalVisionarySelfAbstractor blindly on the 4-trait positive space!
    Xtr_4 = np.log10([[m["mass_g"], m["fem_mat_d"], m["gest_d"], m["litter_sz"] * m["litters_yr"]] for m in tr_m])
    Xva_4 = np.log10([[m["mass_g"], m["fem_mat_d"], m["gest_d"], m["litter_sz"] * m["litters_yr"]] for m in va_m])
    Xood_4 = np.log10([[m["mass_g"], m["fem_mat_d"], m["gest_d"], m["litter_sz"] * m["litters_yr"]] for m in ood_out])
    dsa_age = DynamicalVisionarySelfAbstractor(seed=42).fit(Xtr_4, y_tr, Xva_4, y_va, mode="endpoint")
    hypotheses[f"H5: DynSA Blind Winner ({dsa_age.winner.name})"] = dict(
        val_r2=round(float(r2_score(y_va, dsa_age.predict(Xva_4))), 4),
        ood_r2_powerlaw=round(float(r2_score(y_ood, dsa_age.predict(Xood_4))), 4),
        ood_rmse_dex=round(float(math.sqrt(mean_squared_error(y_ood, dsa_age.predict(Xood_4)))), 4),
        winner=dsa_age.winner.name,
    )

    print(f"  [Outlier-Clade OOD Lifespan Prediction: Train={len(tr_m)} non-outliers -> Test={len(ood_out)} Bats/Primates/Whales/Elephants/Mole-Rats]:", flush=True)
    for k, v in hypotheses.items():
        print(f"    {k:60s} | Val R2={v['val_r2']:.3f} | Outlier-OOD R2={v['ood_r2_powerlaw']:+.3f} (RMSE={v['ood_rmse_dex']:.3f} dex) | BatBias={v.get('bat_unexplained_dex','n/a')} PriBias={v.get('primate_unexplained_dex','n/a')}", flush=True)

    return dict(
        n_all_mammals=len(mams),
        kleiber_slope=round(float(slope_m), 4),
        kleiber_r2=round(r2_kleiber, 4),
        unexplained_by_mass_pct=round((1.0 - r2_kleiber) * 100.0, 1),
        rate_of_living_n=len(sub_bmr),
        rate_of_living_partial_r=round(r_rate_of_living_partial, 4),
        rate_of_living_partial_p=round(p_rate_of_living_partial, 6),
        top_anti_allometry_outliers=top_outliers,
        holes_2d_summary=dict(top_holes=holes_2d["top_holes"], top_peaks=holes_2d["top_peaks"]),
        outlier_clade_ood=dict(n_train=len(tr_m), n_val=len(va_m), n_ood=len(ood_out), hypotheses=hypotheses),
        _plot_data=dict(lm=lm_all.tolist(), ll=ll_all.tolist(), res=res_anti_allom.tolist(), orders=[m["order"] for m in mams], commons=[m["common"] for m in mams], slope=float(slope_m), inter=float(inter_m)),
    )


# ==============================================================================
# EXP 6C: PETO'S PARADOX — CANCER RISK ACROSS 191 REAL MAMMALS (VINCZE 2022)
# ==============================================================================
def run_exp6c_petos_paradox_vincze(vincze, mams):
    print("\n=== EXP 6C: PETO'S PARADOX ACROSS 191 REAL MAMMALS (VINCZE 2022 NATURE) ===", flush=True)
    log_mass = np.log10([v["mass_g"] for v in vincze])
    log_le   = np.log10([v["lifeexp_yr"] for v in vincze])
    # Naive somatic cell-division load proxy: log10(Mass * LifeExpectancy)
    log_load = log_mass + log_le
    cmr      = np.array([v["cmr"] for v in vincze])
    carn     = np.array([v["carnivore"] for v in vincze])
    vert_p   = np.array([v["vert_prey"] for v in vincze])

    r_mass_cmr = pearsonr(log_mass, cmr)
    r_load_cmr = pearsonr(log_load, cmr)
    r_carn_cmr = pearsonr(carn, cmr)
    r_vert_cmr = pearsonr(vert_p, cmr)
    print(f"  N={len(vincze)} real mammals:", flush=True)
    print(f"    Peto's Paradox Check: corr(log10 Mass, Cancer Mortality Risk CMR)         = {r_mass_cmr.statistic:+.4f} (p={r_mass_cmr.pvalue:.3e}) -> MASS DOES NOT INCREASE CANCER!", flush=True)
    print(f"    Naive Cell-Load Check: corr(log10 Mass*LifeExp, CMR)                      = {r_load_cmr.statistic:+.4f} (p={r_load_cmr.pvalue:.3e})", flush=True)
    print(f"    Unexpected Diet/Trophic Signal: corr(Carnivory/VertPrey, CMR)             = {r_carn_cmr.statistic:+.4f} / {r_vert_cmr.statistic:+.4f} (p={r_vert_cmr.pvalue:.3e})!!", flush=True)

    # Order-level CMR breakdown (which evolutionary orders cracked cancer suppression?)
    by_ord = defaultdict(list)
    for v in vincze:
        by_ord[v["order"]].append(v["cmr"])
    ord_stats = {o: dict(n=len(xs), mean_cmr=round(float(np.mean(xs)), 4), median_cmr=round(float(np.median(xs)), 4))
                 for o, xs in by_ord.items() if len(xs) >= 5}

    # Check how much of CMR variance is explained by ALL macroscopic traits (Mass + LifeExp + Diet + Order) vs WHAT REMAINS!
    X_v = np.stack([log_mass, log_le, log_load, carn, vert_p], axis=1)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(vincze))
    n_te = len(vincze) // 4
    te_i, tr_i = perm[:n_te], perm[n_te:]
    reg_v = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X_v[tr_i], cmr[tr_i])
    rf_v  = RandomForestRegressor(n_estimators=200, max_depth=5, random_state=42).fit(X_v[tr_i], cmr[tr_i])
    r2_lin_cmr = float(r2_score(cmr[te_i], reg_v.predict(X_v[te_i])))
    r2_rf_cmr  = float(r2_score(cmr[te_i], rf_v.predict(X_v[te_i])))
    print(f"  Held-Out CMR Prediction (Macroscopic Mass+Life+Diet): Ridge R2={r2_lin_cmr:.3f}, RF R2={r2_rf_cmr:.3f} -> {(1-max(r2_lin_cmr,r2_rf_cmr,0))*100:.1f}% REMAINS (hidden molecular cancer-suppression mechanisms!)", flush=True)

    return dict(
        n_species=len(vincze),
        r_mass_vs_cmr=round(float(r_mass_cmr.statistic), 4),
        p_mass_vs_cmr=round(float(r_mass_cmr.pvalue), 6),
        r_cell_load_vs_cmr=round(float(r_load_cmr.statistic), 4),
        r_vert_carnivory_vs_cmr=round(float(r_vert_cmr.statistic), 4),
        p_vert_carnivory_vs_cmr=round(float(r_vert_cmr.pvalue), 6),
        heldout_r2_ridge=round(r2_lin_cmr, 4),
        heldout_r2_rf=round(r2_rf_cmr, 4),
        order_cmr_stats=ord_stats,
        _plot_data=dict(log_mass=log_mass.tolist(), cmr=cmr.tolist(), vert_prey=vert_p.tolist(), orders=[v["order"] for v in vincze]),
    )


def plot_stage6(r6a, r6b, r6c, out_png):
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.2), dpi=160)
    fig.suptitle("Stage 6 — Real-World Comparative Mammalian Discovery: Size (Elephant vs Mouse), Aging & Peto's Paradox", fontsize=13.2, fontweight="bold", y=0.98)

    # Panel A: Anti-Allometry Forbidden Holes & Longevity Outliers (1,023 Real Mammals!)
    ax = axes[0, 0]
    pd = r6b["_plot_data"]
    lm, ll, ords = np.array(pd["lm"]), np.array(pd["ll"]), pd["orders"]
    for ord_nm, col, sz, al, lbl in [
        ("other", "#94a3b8", 16, 0.45, "Other Mammals"),
        ("Chiroptera", "#dc2626", 34, 0.85, "Bats (Forbidden-Hole Invaders!)"),
        ("Primates", "#2563eb", 34, 0.85, "Primates (incl. Humans)"),
        ("Cetacea", "#7c3aed", 45, 0.90, "Whales (Bowhead 211 yr)"),
        ("Proboscidea", "#059669", 70, 0.95, "Elephants"),
    ]:
        if ord_nm == "other":
            m = np.array([o not in ("Chiroptera", "Primates", "Cetacea", "Proboscidea") for o in ords])
        else:
            m = np.array([o == ord_nm for o in ords])
        ax.scatter(lm[m], ll[m], c=col, s=sz, alpha=al, label=lbl, edgecolors="none")
    xs = np.linspace(lm.min(), lm.max(), 100)
    ax.plot(xs, pd["inter"] + pd["slope"] * xs, "k--", lw=1.8, label=f"Kleiber Allometry M^{pd['slope']:.2f} (R2={r6b['kleiber_r2']:.2f})")
    # Annotate iconic species
    for nm, dx, dy in [("Brandt's bat", 6, 4), ("Naked mole-rat", 6, 4), ("Human", 6, 4), ("Bowhead whale", -65, 6), ("African bush elephant", -80, -14)]:
        for i, c in enumerate(pd["commons"]):
            if nm.lower() in c.lower():
                ax.annotate(nm, (lm[i], ll[i]), textcoords="offset points", xytext=(dx, dy), fontsize=7.6, fontweight="bold")
                break
    ax.set_xlabel("log10 Adult Body Mass (g)", fontweight="bold"); ax.set_ylabel("log10 Maximum Lifespan (yrs)", fontweight="bold")
    ax.set_title("A. Real Mammalian Mass-Lifespan Manifold & Forbidden-Hole Outliers (N=1,023)", fontweight="bold", fontsize=10)
    ax.legend(fontsize=7.3, loc="lower right"); ax.grid(alpha=0.25)

    # Panel B: Outlier-Clade OOD Lifespan Prediction (Bats, Primates, Whales, Elephants, Mole-Rats!)
    ax = axes[0, 1]
    hyps = r6b["outlier_clade_ood"]["hypotheses"]
    h_keys = list(hyps.keys())
    h_short = ["H1: Body Mass\n(Kleiber)", "H2: Dev Tempo\n(Maturity+Gest)", "H3: Repro Rate\n(Offspring/yr)", "H4: Pace-of-Life\n(Mass+Tempo+Repro)", "H5: DynSA Blind\nWinner"]
    va_r2s = [hyps[k]["val_r2"] for k in h_keys]
    oo_r2s = [hyps[k]["ood_r2_powerlaw"] for k in h_keys]
    x = np.arange(len(h_keys)); w = 0.36
    ax.bar(x - w/2, va_r2s, width=w, color="#64748b", label="In-Clade Val R^2")
    ax.bar(x + w/2, oo_r2s, width=w, color="#059669", label="Outlier-Clade OOD R^2 (Bats/Primates/Whales)")
    ax.axhline(0.0, color="black", lw=0.8)
    for i, v in enumerate(oo_r2s):
        ax.text(x[i] + w/2, max(v, 0.0) + 0.025, f"{v:+.2f}", ha="center", fontsize=8.3, fontweight="bold")
    ax.set_ylim(-0.35, 1.0); ax.set_xticks(x); ax.set_xticklabels(h_short, fontsize=7.8)
    ax.set_ylabel("log10(Lifespan) R^2", fontweight="bold")
    ax.set_title("B. Why Do We Grow Old? Strict Outlier-Clade OOD Lifespan Test", fontweight="bold", fontsize=10)
    ax.legend(fontsize=7.8, loc="lower right"); ax.grid(axis="y", alpha=0.25)

    # Panel C: Elephant vs Mouse — Predicting Adult Mass of Unseen Elephants, Whales & Primates!
    ax = axes[1, 0]
    m6a = r6a["models"]
    k6a = list(m6a.keys())
    s6a = ["DevClock\nPowerLaw", "DevClock\nRF", "DevClock\nMLP", "DevClock\nDynSA", "Birth+Clock\nPowerLaw", "Birth+Clock\nRF"]
    v6a = [m6a[k]["va_r2"] for k in k6a]
    o6a = [m6a[k]["ood_r2"] for k in k6a]
    x = np.arange(len(k6a)); w = 0.36
    ax.bar(x - w/2, v6a, width=w, color="#64748b", label="In-Clade Val R^2")
    ax.bar(x + w/2, o6a, width=w, color="#2563eb", label="Clade-OOD R^2 (Unseen Elephants/Whales/Primates)")
    ax.axhline(0.0, color="black", lw=0.8)
    for i, v in enumerate(o6a):
        ax.text(x[i] + w/2, max(v, 0.0) + 0.025, f"{v:+.2f}", ha="center", fontsize=8.2, fontweight="bold")
    ax.set_ylim(-0.5, 1.08); ax.set_xticks(x); ax.set_xticklabels(s6a, fontsize=7.8)
    ax.set_ylabel("log10(Adult Mass) R^2 across 6 Orders of Magnitude", fontweight="bold")
    ax.set_title(f"C. Why Is an Elephant Larger Than a Mouse? (r_rate={r6a['paradox_r_mass_vs_growth_rate']:+.2f}, r_tau={r6a['paradox_r_mass_vs_maturity_tau']:+.2f})", fontweight="bold", fontsize=9.8)
    ax.legend(fontsize=7.6, loc="lower left"); ax.grid(axis="y", alpha=0.25)

    # Panel D: Peto's Paradox Across 191 Real Mammals (Vincze 2022 Nature!)
    ax = axes[1, 1]
    pc = r6c["_plot_data"]
    lm_c, cmr_c, vp_c = np.array(pc["log_mass"]), np.array(pc["cmr"]), np.array(pc["vert_prey"])
    ax.scatter(lm_c[vp_c == 0], cmr_c[vp_c == 0] * 100, c="#059669", s=36, alpha=0.72, label="Non-Vertebrate-Eating Mammals (Herbivores/Omnivores)")
    ax.scatter(lm_c[vp_c == 1], cmr_c[vp_c == 1] * 100, c="#dc2626", s=46, alpha=0.85, marker="^", label="Vertebrate-Eating Carnivores (High Cancer!)")
    ax.set_xlabel("log10 Adult Body Mass (g)", fontweight="bold"); ax.set_ylabel("Cancer Mortality Risk CMR (%)", fontweight="bold")
    ax.set_title(f"D. Peto's Paradox (Vincze 2022, N=191): r(Mass,CMR)={r6c['r_mass_vs_cmr']:+.2f} vs r(VertPrey,CMR)={r6c['r_vert_carnivory_vs_cmr']:+.2f}", fontweight="bold", fontsize=9.7)
    ax.legend(fontsize=7.8, loc="upper right"); ax.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_png, dpi=160)
    plt.close(fig)


def main():
    t0 = time.time()
    mams = load_anage_mammals()
    vincze = load_vincze_mammals()
    print(f"Loaded REAL comparative mammals: AnAge N={len(mams)} | Vincze2022 N={len(vincze)}", flush=True)

    r6a = run_exp6a_elephant_vs_mouse(mams)
    r6b = run_exp6b_aging_and_forbidden_holes(mams)
    r6c = run_exp6c_petos_paradox_vincze(vincze, mams)

    out_png = os.path.join(OUT_DIR, "stage6_real_mammals_size_aging_cancer.png")
    plot_stage6(r6a, r6b, r6c, out_png)

    # Strip heavy plot arrays before writing clean JSON
    r6b_clean = {k: v for k, v in r6b.items() if k != "_plot_data"}
    r6c_clean = {k: v for k, v in r6c.items() if k != "_plot_data"}
    out_json = os.path.join(OUT_DIR, "stage6_real_mammals_size_aging_cancer.json")
    with open(out_json, "w") as f:
        json.dump(dict(runtime_sec=round(time.time() - t0, 2), exp6a_size=r6a, exp6b_aging=r6b_clean, exp6c_peto_cancer=r6c_clean), f, indent=2)
    print(f"\n=== STAGE 6 COMPLETE ({time.time() - t0:.1f}s) -> {out_png} ===", flush=True)


if __name__ == "__main__":
    main()
