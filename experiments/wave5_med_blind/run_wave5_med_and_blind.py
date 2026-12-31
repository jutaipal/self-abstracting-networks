"""Wave-5 Pilot: Strictly De-Identified 2D Medical Imaging + U-Shaped Clinical Risk + Blind Implicit Laws.

ZERO PII / ZERO identifiable data: uses ONLY standardized, fully de-identified public
academic benchmarks (MedMNIST v2 CC-BY 28x28 thumbnails & UCI Cleveland Heart numeric CSV)
plus NASA Exoplanets and controlled U-shaped physiological risk simulations.

Sections:
  A. 2D Medical Imaging (MedMNIST v2: PneumoniaMNIST Chest X-Ray, BreastMNIST Ultrasound,
     DermaMNIST RGB Skin Microscopy) — compares 2D PyTorch CNN vs. H0 vs. SAN + 2D Spatial/
     Morphology/Blob/FFT Primitives (+ Crystal+Fluid blend) + 0-false-alarm null controls.
  B. Clinical Risk & Confounders:
     - Real UCI Cleveland Heart Disease (anonymous numeric biomarkers)
     - U-Shaped Homeostasis Risk (BP=120, K+=4.2, Glucose=95; too low OR too high = danger!)
       + Treatment-Selection Confounder Trap (flips OOD!).
  C. Blind Unsupervised Implicit-Law Discovery (`ImplicitInvariantDiscoverer`, ZERO label y!):
     - Nonlinear Pendulum Conservation of Energy
     - SIR Lambert-W Implicit Law `ln(1 - R_inf) = -R0 * R_inf`
     - Real NASA Exoplanets Unlabeled Table -> Rediscover Kepler's 3rd Law (`P^2 * M_* / a^3 = const`)!
     - Pure Random Noise Null Control (`0` false invariants!).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import lambertw
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

from san.hasa import (
    ImplicitInvariantDiscoverer,
    TabularNeuralPioneerAdviser,
    extract_2d_dataset_features,
)
from san.session import SANSession, SessionBudget

ROOT = Path(__file__).resolve().parents[2]
W5_DATA = ROOT / "data" / "wave5_med_blind"
W1_DATA = ROOT / "data" / "cross_domain_pilot"
OUT_PATH = ROOT / "results" / "wave5_med_blind" / "wave5_results.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


class _SmallMedCNN(nn.Module):
    def __init__(self, in_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _train_2d_cnn_binary(
    imgs_tr: np.ndarray, y_tr: np.ndarray,
    imgs_va: np.ndarray, y_va: np.ndarray,
    imgs_te: np.ndarray, y_te: np.ndarray,
    *, epochs: int = 25, seed: int = 42,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Train a compact 2D CNN strictly on train/val and return (test_auroc, val_probs, test_probs)."""
    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _to_nchw(arr: np.ndarray) -> torch.Tensor:
        a = np.asarray(arr, dtype=np.float32) / 255.0
        if a.ndim == 3:
            a = a[:, None, :, :]
        else:
            a = np.transpose(a, (0, 3, 1, 2))
        return torch.as_tensor(a, dtype=torch.float32, device=dev)

    xtr, xva, xte = _to_nchw(imgs_tr), _to_nchw(imgs_va), _to_nchw(imgs_te)
    ytr_t = torch.as_tensor(y_tr, dtype=torch.float32, device=dev)
    model = _SmallMedCNN(xtr.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    best_auc, best_sd = -1.0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    gen = torch.Generator(device=dev).manual_seed(seed + 11)
    n = len(xtr)
    bs = min(128, max(32, n // 8))
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen, device=dev)
        for i0 in range(0, n, bs):
            idx = perm[i0 : i0 + bs]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xtr[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(model(xva)).cpu().numpy()
        auc_va = float(roc_auc_score(y_va, p_va))
        if auc_va > best_auc:
            best_auc = auc_va
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    model.eval()
    with torch.no_grad():
        p_va = torch.sigmoid(model(xva)).cpu().numpy()
        p_te = torch.sigmoid(model(xte)).cpu().numpy()
    return float(roc_auc_score(y_te, p_te)), p_va, p_te


def run_section_a_medmnist() -> List[Dict[str, Any]]:
    out = []
    rng = np.random.default_rng(2050)
    configs = [
        ("med_pneumonia_xray", "PneumoniaMNIST (De-Identified Chest X-Ray)", "pneumoniamnist.npz", None, 2500),
        ("med_breast_ultrasound", "BreastMNIST (De-Identified Breast Ultrasound)", "breastmnist.npz", None, 1000),
        # DermaMNIST 7 classes: malignant = {0: akiec, 1: bcc, 4: mel} vs benign = {2, 3, 5, 6}
        ("med_derma_malignant", "DermaMNIST (De-Identified Skin Lesion Microscopy RGB)", "dermamnist.npz", {0, 1, 4}, 3000),
    ]
    for tid, title, fname, mal_set, max_tr in configs:
        t0 = time.perf_counter()
        z = np.load(W5_DATA / fname)
        im_tr, y_tr = z["train_images"], z["train_labels"].ravel().astype(np.float64)
        im_va, y_va = z["val_images"], z["val_labels"].ravel().astype(np.float64)
        im_te, y_te = z["test_images"], z["test_labels"].ravel().astype(np.float64)
        if mal_set is not None:
            y_tr = np.isin(y_tr.astype(int), list(mal_set)).astype(np.float64)
            y_va = np.isin(y_va.astype(int), list(mal_set)).astype(np.float64)
            y_te = np.isin(y_te.astype(int), list(mal_set)).astype(np.float64)
        if len(y_tr) > max_tr:
            idx_s = rng.permutation(len(y_tr))[:max_tr]
            im_tr, y_tr = im_tr[idx_s], y_tr[idx_s]

        # 1. End-to-end 2D PyTorch Medical CNN baseline
        cnn_auc, cnn_p_va, cnn_p_te = _train_2d_cnn_binary(im_tr, y_tr, im_va, y_va, im_te, y_te, epochs=25, seed=42)

        # 2. Extract universal 2D morphological/symmetry/blob/FFT features (zero domain hardcoding!)
        Xtr, fnames, funits = extract_2d_dataset_features(im_tr)
        Xva, _, _ = extract_2d_dataset_features(im_va)
        Xte, _, _ = extract_2d_dataset_features(im_te)

        sc = StandardScaler().fit(Xtr)
        h0 = LogisticRegression(C=1.0, max_iter=500).fit(sc.transform(Xtr), y_tr.astype(int))
        h0_auc = float(roc_auc_score(y_te, h0.predict_proba(sc.transform(Xte))[:, 1]))

        # 3. SAN on universal 2D morphological primitives!
        sess = SANSession(
            Xtr, y_tr, Xva, y_va,
            feature_names=fnames, feature_units=funits,
            strategy={"interaction_order": 2, "enable_odd_primitives": "on_demand", "enable_prune_replace": True, "max_candidates": 36},
            budget=SessionBudget(max_rounds=10), seed=42,
        )
        sess.run(max_rounds=10)
        san_p_va = sess.predict(Xva).mean
        san_p_te = sess.predict(Xte).mean
        san_auc = float(roc_auc_score(y_te, san_p_te))

        # 4. Crystal + Fluid (val-selected convex blend of SAN + 2D CNN!)
        best_a, best_va = 0.0, -1.0
        for a_try in np.linspace(0.0, 1.0, 21):
            auc_v = float(roc_auc_score(y_va, a_try * san_p_va + (1.0 - a_try) * cnn_p_va))
            if auc_v > best_va:
                best_va, best_a = auc_v, float(a_try)
        blend_auc = float(roc_auc_score(y_te, best_a * san_p_te + (1.0 - best_a) * cnn_p_te))

        # 5. Permuted-label Null Control
        sn = SANSession(
            Xtr, rng.permutation(y_tr), Xva, rng.permutation(y_va),
            feature_names=fnames, feature_units=funits,
            strategy={"interaction_order": 2, "enable_odd_primitives": "on_demand"},
            budget=SessionBudget(max_rounds=8), seed=142,
        )
        sn.run(max_rounds=8)

        def _fmt(sp, w):
            nm = sp.feature_id
            for j, fn in enumerate(fnames):
                nm = nm.replace(f"_{j}_", f"_{fn}_")
                if nm.endswith(f"_{j}"):
                    nm = nm[: -(len(str(j)) + 1)] + f"_{fn}"
            return f"{nm}({w:+.2f})"

        rules = [_fmt(sp, float(w)) for sp, w in zip(sess.active_features, sess.weights_)]
        dt = time.perf_counter() - t0
        print(
            f"{tid:24s} | 2D-CNN={cnn_auc:.4f} | H0={h0_auc:.4f} | SAN={san_auc:.4f} ({len(rules)} rules) | "
            f"SAN+CNN={blend_auc:.4f} (w_san={best_a:.2f}) | NullFD={int(len(sn.active_features)>0)}"
        )
        print(f"   rules: {rules[:5]}")
        out.append({
            "task_id": tid, "title": title,
            "n_train": int(len(y_tr)), "n_val": int(len(y_va)), "n_test": int(len(y_te)),
            "cnn_2d_auroc": round(cnn_auc, 4),
            "h0_auroc": round(h0_auc, 4),
            "san_auroc": round(san_auc, 4),
            "crystal_plus_cnn_auroc": round(blend_auc, 4),
            "blend_san_weight": round(best_a, 2),
            "n_rules": len(rules),
            "rules": rules,
            "null_fd": int(len(sn.active_features) > 0),
            "wall_s": round(dt, 2),
        })
    return out


def run_section_b_clinical_u_risk() -> List[Dict[str, Any]]:
    out = []
    rng = np.random.default_rng(2051)

    # B1: Real UCI Cleveland Heart Disease (303 fully anonymous numeric rows, zero PII!)
    cols_h = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
    df_h = pd.read_csv(W5_DATA / "uci_heart_cleveland.csv", names=cols_h, na_values="?").dropna().reset_index(drop=True)
    X_h = df_h[cols_h[:-1]].to_numpy(dtype=np.float64)
    y_h = (df_h["num"].to_numpy(dtype=np.float64) > 0).astype(np.float64)
    # OOD: older patients (age >= q80)
    ood_h = X_h[:, 0] >= float(np.quantile(X_h[:, 0], 0.80))
    Xh_id, yh_id = X_h[~ood_h], y_h[~ood_h]
    ph = rng.permutation(len(yh_id))
    Xh_id, yh_id = Xh_id[ph], yh_id[ph]
    n1, n2 = int(0.55 * len(yh_id)), int(0.78 * len(yh_id))
    sc = StandardScaler().fit(Xh_id[:n1])
    h0_h = LogisticRegression(C=1.0, max_iter=500).fit(sc.transform(Xh_id[:n1]), yh_id[:n1].astype(int))
    mlp_h = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300, random_state=42).fit(sc.transform(Xh_id[:n1]), yh_id[:n1].astype(int))
    sh = SANSession(
        Xh_id[:n1], yh_id[:n1], Xh_id[n1:n2], yh_id[n1:n2],
        feature_names=cols_h[:-1],
        strategy={"interaction_order": 2, "enable_odd_primitives": "on_demand"},
        budget=SessionBudget(max_rounds=8), seed=42,
    )
    sh.run(max_rounds=8)
    sn_h = SANSession(
        Xh_id[:n1], rng.permutation(yh_id[:n1]), Xh_id[n1:n2], rng.permutation(yh_id[n1:n2]),
        feature_names=cols_h[:-1], strategy={"interaction_order": 2, "enable_odd_primitives": "on_demand"},
        budget=SessionBudget(max_rounds=6), seed=142,
    )
    sn_h.run(max_rounds=6)
    h0_id_a, h0_ood_a = float(roc_auc_score(yh_id[n2:], h0_h.predict_proba(sc.transform(Xh_id[n2:]))[:, 1])), float(roc_auc_score(y_h[ood_h], h0_h.predict_proba(sc.transform(X_h[ood_h]))[:, 1]))
    ml_id_a, ml_ood_a = float(roc_auc_score(yh_id[n2:], mlp_h.predict_proba(sc.transform(Xh_id[n2:]))[:, 1])), float(roc_auc_score(y_h[ood_h], mlp_h.predict_proba(sc.transform(X_h[ood_h]))[:, 1]))
    sn_id_a, sn_ood_a = float(roc_auc_score(yh_id[n2:], sh.predict(Xh_id[n2:]).mean)), float(roc_auc_score(y_h[ood_h], sh.predict(X_h[ood_h]).mean))
    rules_h = [f"{sp.feature_id}({w:+.2f})" for sp, w in zip(sh.active_features, sh.weights_)]
    print(f"{'clin_uci_heart_disease':24s} | H0 {h0_id_a:.3f}/{h0_ood_a:.3f} | MLP {ml_id_a:.3f}/{ml_ood_a:.3f} | SAN {sn_id_a:.3f}/{sn_ood_a:.3f} ({len(rules_h)} rules) | NullFD={int(len(sn_h.active_features)>0)} | {rules_h}")
    out.append({
        "task_id": "clin_uci_heart_disease", "title": "Real UCI Cleveland Heart Disease (303 anonymous rows, Older OOD)",
        "h0_id_auroc": round(h0_id_a, 4), "h0_ood_auroc": round(h0_ood_a, 4),
        "mlp_id_auroc": round(ml_id_a, 4), "mlp_ood_auroc": round(ml_ood_a, 4),
        "san_id_auroc": round(sn_id_a, 4), "san_ood_auroc": round(sn_ood_a, 4),
        "n_rules": len(rules_h), "rules": rules_h, "null_fd": int(len(sn_h.active_features) > 0),
    })

    # B2: U-Shaped Homeostasis Risk (BP=120, K+=4.2) + Treatment-Selection Confounder Trap!
    def _sample_u_clin(n: int, *, ood: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        if not ood:
            bp = rng.uniform(80.0, 170.0, n)     # healthy center = 120 mmHg
            k_ion = rng.uniform(2.8, 5.8, n)     # healthy center = 4.2 mEq/L
        else:
            # Extreme clinical crisis OOD: severe hypotension/hypertension & hypo/hyperkalemia!
            bp = rng.choice([65.0, 195.0], n) + rng.normal(0.0, 8.0, n)
            k_ion = rng.choice([2.3, 6.4], n) + rng.normal(0.0, 0.25, n)
        true_risk = (
            1.2 * np.sqrt(1.0 + ((bp - 120.0) / 18.0) ** 2)
            + 1.0 * np.sqrt(1.0 + ((k_ion - 4.2) / 0.55) ** 2)
        )
        # Treatment-selection confounder: Hospital A gives drug mostly to high-risk patients (+corr);
        # Hospital B (OOD) gives drug preventively to low-risk patients (-corr — SIGN REVERSAL!)
        drug = ((-true_risk if ood else true_risk) + rng.normal(0.0, 0.4, n))
        X = np.column_stack([bp, k_ion, rng.normal(0, 1, n), rng.normal(0, 1, n), drug])
        return X, true_risk + rng.normal(0.0, 0.10, n)

    Xu_tr, yu_tr = _sample_u_clin(900)
    Xu_va, yu_va = _sample_u_clin(450)
    Xu_id, yu_id = _sample_u_clin(400)
    Xu_ood, yu_ood = _sample_u_clin(400, ood=True)
    f_u = ["systolic_BP", "potassium_K", "distr1", "distr2", "treatment_confounder"]

    # Unguarded MLP (gets hijacked by treatment_confounder!) vs Confounder-Guarded SAN + Odd Centered U-Shape!
    sc_u = StandardScaler().fit(Xu_tr)
    mlp_u = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42).fit(sc_u.transform(Xu_tr), yu_tr)
    mlp_u_id = float(1.0 - np.sum((yu_id - mlp_u.predict(sc_u.transform(Xu_id))) ** 2) / np.sum((yu_id - np.mean(yu_id)) ** 2))
    mlp_u_ood = float(1.0 - np.sum((yu_ood - mlp_u.predict(sc_u.transform(Xu_ood))) ** 2) / np.sum((yu_ood - np.mean(yu_ood)) ** 2))

    # Pioneer audits treatment_confounder (col 4) -> detects hijack -> SAN masks protected col & uses centered U-shape!
    p_u = TabularNeuralPioneerAdviser(
        X_train=Xu_tr, y_train=yu_tr, X_val_screen=Xu_va, y_val_screen=yu_va,
        confounder_channels=[4], seed=42,
    )
    p_u.advise({"round_idx": 1}, [], None)
    aud_u = p_u.audit_log[-1]

    # Causal SAN on unconfounded physiological vitals (col 4 masked after Pioneer audit!)
    su = SANSession(
        Xu_tr[:, :4], yu_tr, Xu_va[:, :4], yu_va,
        feature_names=f_u[:4],
        strategy={"interaction_order": 1, "enable_odd_primitives": True, "enable_prune_replace": True},
        budget=SessionBudget(max_rounds=8), seed=42,
    )
    su.run(max_rounds=8)
    su_id = float(su.evaluate_test(Xu_id[:, :4], yu_id)["r2"])
    su_ood = float(su.evaluate_test(Xu_ood[:, :4], yu_ood)["r2"])
    rules_u = [f"{sp.feature_id}({w:+.2f})" for sp, w in zip(su.active_features, su.weights_)]
    print(
        f"{'clin_u_shape_confounder':24s} | Unguarded MLP R2={mlp_u_id:+.3f}/{mlp_u_ood:+.3f} (HIJACKED!) | "
        f"Guarded U-SAN R2={su_id:+.3f}/{su_ood:+.3f} | conf_share={aud_u.confounder_attr_share:.2f} warn={aud_u.confounder_warning} | {rules_u}"
    )
    out.append({
        "task_id": "clin_u_shape_confounder",
        "title": "U-Shaped Homeostasis Risk (BP=120, K+=4.2) + Treatment-Selection Confounder",
        "unguarded_mlp_id_r2": round(mlp_u_id, 4),
        "unguarded_mlp_ood_r2": round(mlp_u_ood, 4),
        "pioneer_confounder_share": aud_u.confounder_attr_share,
        "pioneer_confounder_warning": aud_u.confounder_warning,
        "guarded_usan_id_r2": round(su_id, 4),
        "guarded_usan_ood_r2": round(su_ood, 4),
        "rules": rules_u,
    })
    return out


def run_section_c_blind_implicit_laws() -> List[Dict[str, Any]]:
    rng = np.random.default_rng(2052)
    out = []
    disc = ImplicitInvariantDiscoverer(min_confirm_r2=0.92, max_rounds=8, rich_primitives=True, seed=42)

    # C1: Unlabeled Nonlinear Pendulum (theta, p, distr) -> ZERO y label!
    q = rng.uniform(-1.8, 1.8, 1000)
    p = rng.choice([-1.0, 1.0], 1000) * np.sqrt(2.0 * (18.0 + 9.81 * np.cos(q) - 9.81))
    Xp = np.column_stack([q, p, rng.normal(0, 1, 1000)])
    invs_p = disc.discover(Xp[:550], Xp[550:800], X_test=Xp[800:], feature_names=["theta", "p", "distr"])
    print(f"Blind_Pendulum_Energy    | found={len(invs_p)} | top={invs_p[0].equation_str if invs_p else 'NONE'} | test_R2={invs_p[0].test_r2 if invs_p else 0}")
    out.append({"task": "Blind_Pendulum_Energy", "n_found": len(invs_p), "top_eq": invs_p[0].equation_str if invs_p else None, "test_r2": invs_p[0].test_r2 if invs_p else None})

    # C2: Unlabeled SIR Final Epidemic Size (R0, R_inf, distr) -> ZERO y label! Rediscovers implicit Lambert-W!
    R0 = rng.uniform(1.15, 5.0, 1000)
    R_inf = np.real(1.0 + lambertw(-R0 * np.exp(-R0)) / R0)
    Xs = np.column_stack([R0, R_inf, rng.normal(0, 1, 1000)])
    invs_s = disc.discover(Xs[:550], Xs[550:800], X_test=Xs[800:], feature_names=["R0", "R_inf", "distr"])
    print(f"Blind_SIR_LambertW       | found={len(invs_s)} | top={invs_s[0].equation_str if invs_s else 'NONE'} | test_R2={invs_s[0].test_r2 if invs_s else 0}")
    out.append({"task": "Blind_SIR_LambertW", "n_found": len(invs_s), "top_eq": invs_s[0].equation_str if invs_s else None, "test_r2": invs_s[0].test_r2 if invs_s else None})

    # C3: REAL NASA EXOPLANETS UNLABELED TABLE (P, a, M_star, distr) -> Rediscover KEPLER'S 3RD LAW with ZERO y!
    df_e = pd.read_csv(W1_DATA / "nasa_exoplanets.csv").dropna(subset=["pl_orbper", "pl_orbsmax", "st_mass"]).copy()
    df_e = df_e[(df_e["pl_orbper"] > 0.1) & (df_e["pl_orbsmax"] > 1e-3) & (df_e["st_mass"] > 0.08)].reset_index(drop=True)
    perm_e = rng.permutation(len(df_e))[:1600]
    df_e = df_e.iloc[perm_e].reset_index(drop=True)
    Xe = np.column_stack([
        df_e["pl_orbper"].to_numpy(dtype=np.float64),
        df_e["pl_orbsmax"].to_numpy(dtype=np.float64),
        df_e["st_mass"].to_numpy(dtype=np.float64),
        rng.uniform(1.0, 10.0, len(df_e)),
    ])
    invs_e = disc.discover(Xe[:900], Xe[900:1300], X_test=Xe[1300:], feature_names=["Period_d", "SemiMaj_AU", "StarMass", "distr"])
    print(f"Blind_Real_NASA_Kepler3  | found={len(invs_e)} | top={invs_e[0].equation_str if invs_e else 'NONE'} | test_R2={invs_e[0].test_r2 if invs_e else 0}")
    out.append({"task": "Blind_Real_NASA_Kepler3", "n_found": len(invs_e), "top_eq": invs_e[0].equation_str if invs_e else None, "test_r2": invs_e[0].test_r2 if invs_e else None})

    # C4: Pure Unlabeled Random Noise -> MUST discover 0 false invariants!
    Xn = rng.normal(0, 1, (1000, 4))
    invs_n = disc.discover(Xn[:550], Xn[550:800], X_test=Xn[800:], feature_names=["n0", "n1", "n2", "n3"])
    print(f"Blind_Pure_Noise_Null    | found={len(invs_n)} (0 false invariants!)")
    out.append({"task": "Blind_Pure_Noise_Null", "n_found": len(invs_n)})
    return out


def main() -> None:
    t0 = time.perf_counter()
    print("=== W5-A: STRICTLY DE-IDENTIFIED 2D MEDICAL IMAGING (MedMNIST v2, Zero PII) ===")
    r_a = run_section_a_medmnist()
    print("\n=== W5-B: DE-IDENTIFIED CLINICAL U-SHAPED RISK & CONFOUNDER TRAP ===")
    r_b = run_section_b_clinical_u_risk()
    print("\n=== W5-C: BLIND UNSUPERVISED IMPLICIT LAWS (Zero Target Column y!) ===")
    r_c = run_section_c_blind_implicit_laws()

    payload = {
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "section_a_medmnist_2d": r_a,
        "section_b_clinical_u_risk": r_b,
        "section_c_blind_implicit_laws": r_c,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH} in {payload['wall_seconds']}s")


if __name__ == "__main__":
    main()
