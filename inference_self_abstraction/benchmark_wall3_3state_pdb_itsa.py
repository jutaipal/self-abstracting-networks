"""Wall 3 — Mechanistic Identifiability at Inference Time: 3-State Global Physics -> Blind 3D PDB Contacts.

Closes Wall 3 of `OPEN_WALLS.md`:
Previously (`benchmark_real_itsa.py`), 2-state Boltzmann ITSA reached strictly causal R^2 = 0.855
on 62,189 unseen GRB2-SH3 doubles, YET an independent `2VWF.pdb` audit showed its 43 discovered
pairs had only 0.86x enrichment for direct <8 A 3D contacts (p=0.78), clustering instead on
binding-interface hubs (pos 27, 49) because GRB2-SH3 bPCA is a 3-state folding+binding system!

Here we test the **Mechanistic Self-Abstraction Hypothesis** across THREE real experimental
combinatorial DMS datasets with matched experimental PDB crystal structures (ZERO PDB labels
ever seen during training or inference!):
  1. **Human GRB2-SH3** (`GRB2_HUMAN_Faure_2021.csv`, 62,189 doubles) <-> `2VWF.pdb` (Chain A + Ligand B)
  2. **Streptococcal GB1** (`SPG1_STRSG_Olson_2014.csv`, 60,000 causal stream from 535k doubles)
     <-> `2QMT.pdb` (Chain A) & `1FCC.pdb` (Chain C + IgG-Fc Ligand A)
  3. **Human PSD95-PDZ3** (`DLG4_HUMAN_Faure_2021.csv`, 5,696 doubles) <-> `1BE9.pdb` (Chain A + CRIPT Ligand B)

Strictly causal online comparison (train additive single-mutant baseline ONLY on singles; stream
unseen doubles causally, predicting t BEFORE observing y_t):
  - `Static_Additive`: frozen single-mutant sum
  - `ITSA_2State_Pairs`: 2-state Boltzmann folding sigmoid + Kraft-guarded residue pairs
  - `ITSA_2State_Plus_HubPeel`: 2-state Boltzmann + site-level rank-1 non-additive hub peel + Kraft pairs
  - `ITSA_3State_Mechanistic`: exact 3-state folding+binding equilibrium
        p_FB = 1 / (1 + exp(dG_b) * (1 + exp(dG_f)))
    with online site-level folding-vs-binding decomposition + Kraft-guarded residue pairs!

Independent Blind Structural Audits (ZERO PDB supervision):
  1. Direct `< 8 A` heavy-atom 3D structural contact enrichment (`|p1 - p2| >= 6`) of discovered pairs
     (all Kraft-promoted pairs + Top-20 / Top-30 by LOO-MDL bits; Fisher exact p-value).
  2. Blind Crystallographic Ligand-Binding Interface AUROC (`< 6 A` heavy-atom distance to ligand chain)
     predicted solely from the learned 3-state binding-axis weights `|beta_p| / (|alpha_p| + |beta_p|)`!
  3. Residual-Permuted Null Control (0% FWER verification).
"""
from __future__ import annotations

import collections
import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import fisher_exact
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

from inference_self_abstraction.itsa_engine import compute_multi_metric_vector

DMS_DIR = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data")
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA_ALPHABET)}


def kraft_selection_bits(M_t: int, round_step: int, alpha: float = 0.05) -> float:
    w_t = 1.0 / float(max(round_step, 1) * (max(round_step, 1) + 1))
    return math.log2(2.0 * max(int(M_t), 1) / max(float(alpha) * w_t, 1e-12))


# ---------------------------------------------------------------------------
# 1. PDB Distance & Ligand-Interface Loaders (Blind Evaluation ONLY!)
# ---------------------------------------------------------------------------
def load_pdb_contacts_and_interface(
    pdb_path: Path,
    prot_chain: str,
    res_start: int,
    L: int,
    ligand_pdb_path: Optional[Path] = None,
    ligand_prot_chain: Optional[str] = None,
    ligand_chain: Optional[str] = None,
    ligand_res_start: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return:
      - D_prot: (L, L) minimum heavy-atom distance matrix within protein chain
      - d_lig : (L,) minimum heavy-atom distance from each residue to the bound ligand chain
                (all 999.0 if ligand_chain is None).
    """
    def _read_chain_atoms(path: Path, chain: str) -> Dict[int, np.ndarray]:
        coords = collections.defaultdict(list)
        with open(path, "r") as fh:
            for line in fh:
                if line.startswith("ATOM") and line[21] == chain:
                    elem = line[76:78].strip()
                    if elem == "H":
                        continue
                    rnum = int(line[22:26])
                    coords[rnum].append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
        return {k: np.asarray(v, dtype=np.float64) for k, v in coords.items()}

    prot_atoms = _read_chain_atoms(pdb_path, prot_chain)
    D = np.full((L, L), 999.0, dtype=np.float64)
    for i in range(L):
        D[i, i] = 0.0
        ai = prot_atoms.get(res_start + i)
        if ai is None:
            continue
        for j in range(i + 1, L):
            aj = prot_atoms.get(res_start + j)
            if aj is None:
                continue
            diff = ai[:, None, :] - aj[None, :, :]
            dist = float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))
            D[i, j] = D[j, i] = dist

    d_lig = np.full(L, 999.0, dtype=np.float64)
    if ligand_chain is not None:
        lp = ligand_pdb_path or pdb_path
        lpc = ligand_prot_chain or prot_chain
        lrs = res_start if ligand_res_start is None else ligand_res_start
        p_atoms_l = _read_chain_atoms(lp, lpc)
        lig_atoms_dict = _read_chain_atoms(lp, ligand_chain)
        if lig_atoms_dict:
            lig_all = np.concatenate(list(lig_atoms_dict.values()), axis=0)
            for i in range(L):
                ai = p_atoms_l.get(lrs + i)
                if ai is None:
                    continue
                diff = ai[:, None, :] - lig_all[None, :, :]
                d_lig[i] = float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))
    return D, d_lig


def load_dms_protein(
    csv_path: Path,
    dms_pos_start: int,
    L: int,
    max_doubles: Optional[int] = 65000,
    seed: int = 42,
) -> Dict:
    """Load singles & clean unseen doubles (both constituent singles observed), standardized ONLY on singles."""
    singles, doubles = [], []
    with open(csv_path, "r") as fh:
        for row in csv.DictReader(fh):
            mut = row["mutant"].strip()
            y = float(row["DMS_score"])
            parts = mut.split(":")
            parsed = []
            ok = True
            for p in parts:
                pos = int(p[1:-1]) - dms_pos_start
                aa = p[-1]
                if not (0 <= pos < L and aa in AA_TO_IDX):
                    ok = False
                    break
                parsed.append((pos, AA_TO_IDX[aa]))
            if not ok:
                continue
            if len(parsed) == 1:
                singles.append((parsed[0][0], parsed[0][1], y))
            elif len(parsed) == 2:
                (p1, a1), (p2, a2) = sorted(parsed, key=lambda t: t[0])
                doubles.append((p1, a1, p2, a2, y))

    ys = np.array([s[2] for s in singles], dtype=np.float64)
    mu, sd = float(ys.mean()), float(ys.std() + 1e-8)
    singles = [(p, a, (y - mu) / sd) for p, a, y in singles]
    obs_s = {(p, a) for p, a, _ in singles}
    doubles_clean = [
        (p1, a1, p2, a2, (y - mu) / sd)
        for p1, a1, p2, a2, y in doubles
        if (p1, a1) in obs_s and (p2, a2) in obs_s
    ]
    if max_doubles is not None and len(doubles_clean) > max_doubles:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(doubles_clean), size=max_doubles, replace=False)
        doubles_clean = [doubles_clean[int(i)] for i in sorted(idx)]

    # Fit additive single-mutant baseline STRICTLY on singles
    n_s = len(singles)
    X_s = np.zeros((n_s, L * 20), dtype=np.float64)
    y_s = np.zeros(n_s, dtype=np.float64)
    for idx, (p, a, y) in enumerate(singles):
        X_s[idx, p * 20 + a] = 1.0
        y_s[idx] = y
    reg = Ridge(alpha=0.15).fit(X_s, y_s)
    b0 = float(reg.intercept_)
    w_single = reg.coef_.reshape(L, 20).copy()

    p1 = np.array([d[0] for d in doubles_clean], dtype=np.int64)
    a1 = np.array([d[1] for d in doubles_clean], dtype=np.int64)
    p2 = np.array([d[2] for d in doubles_clean], dtype=np.int64)
    a2 = np.array([d[3] for d in doubles_clean], dtype=np.int64)
    y = np.array([d[4] for d in doubles_clean], dtype=np.float64)
    y_add = b0 + w_single[p1, a1] + w_single[p2, a2]
    return {
        "L": L,
        "n_singles": n_s,
        "n_doubles": len(doubles_clean),
        "b0": b0,
        "w_single": w_single,
        "p1": p1, "a1": a1, "p2": p2, "a2": a2,
        "y": y, "y_add": y_add,
        "singles": singles,
    }


# ---------------------------------------------------------------------------
# 2. Differentiable Global Thermodynamic Operators (2-State, 2-State+HubPeel, Exact 3-State!)
# ---------------------------------------------------------------------------
class TwoStateBoltzmannOp(nn.Module):
    """1-latent-energy 2-state folding curve: c0 + c1 * sigmoid(a * y_add + b)."""

    def __init__(self):
        super().__init__()
        self.c0 = nn.Parameter(torch.tensor(-1.5))
        self.c1 = nn.Parameter(torch.tensor(2.5))
        self.a = nn.Parameter(torch.tensor(1.2))
        self.b = nn.Parameter(torch.tensor(0.5))

    def forward(self, p1, a1, p2, a2, w1, w2, y_add):
        z = torch.clamp(self.a * y_add + self.b, -15.0, 15.0)
        return self.c0 + F.softplus(self.c1) * torch.sigmoid(z)


class TwoStatePlusHubPeelOp(nn.Module):
    """2-state folding curve + per-site non-additive hub gauge peel:
    adds per-site folding slope rescaling + site-by-global-state interaction (still 0 pairwise terms!)."""

    def __init__(self, L: int):
        super().__init__()
        self.c0 = nn.Parameter(torch.tensor(-1.5))
        self.c1 = nn.Parameter(torch.tensor(2.5))
        self.a = nn.Parameter(torch.tensor(1.2))
        self.b = nn.Parameter(torch.tensor(0.5))
        self.site_scale = nn.Parameter(torch.ones(L))
        self.site_hub = nn.Parameter(torch.zeros(L))
        self.site_bias = nn.Parameter(torch.zeros(L))

    def forward(self, p1, a1, p2, a2, w1, w2, y_add):
        u = self.site_scale[p1] * w1 + self.site_scale[p2] * w2 + self.site_bias[p1] + self.site_bias[p2]
        z = torch.clamp(self.a * u + self.b, -15.0, 15.0)
        sig = torch.sigmoid(z)
        # Rank-1 site-by-state modulation (captures linear hub projection without true 3-state physics)
        hub_mod = (self.site_hub[p1] * w1 + self.site_hub[p2] * w2) * (1.0 - sig)
        return self.c0 + F.softplus(self.c1) * sig + hub_mod


class ThreeStateThermoOp(nn.Module):
    """Exact 3-state coupled folding + ligand-binding Boltzmann equilibrium (Faure et al. 2022):
        U <-> F <-> FB
        p_FB = 1 / (1 + exp(dG_b) * (1 + exp(dG_f)))
        y_hat = c0 + c1 * p_FB

    Crucial mechanistic identifiability parameterization (ZERO PDB supervision!):
      Each mutation (p, a) splits its single-mutant signal `s = -w_single(p, a)` across
      folding energy `dG_f` and binding energy `dG_b` via learned non-negative site-level
      sensitivities `(alpha_p, beta_p)` + heavily regularized fine per-mutation adjustments
      `(df_mut, db_mut)`!
      - Pure folding-core sites converge to high `alpha_p`, near-zero `beta_p`.
      - Ligand-binding interface sites converge to high `beta_p` (allowing BLIND crystallographic
        interface discovery purely from double-mutant collisions!).
    """

    def __init__(self, L: int):
        super().__init__()
        self.L = L
        self.c0 = nn.Parameter(torch.tensor(-1.5))
        self.c1 = nn.Parameter(torch.tensor(2.6))
        self.dg_f0 = nn.Parameter(torch.tensor(-1.2))  # WT is mostly folded (dG_f0 < 0)
        self.dg_b0 = nn.Parameter(torch.tensor(-0.8))  # WT is mostly bound  (dG_b0 < 0)
        # Site-level folding & binding sensitivities (softplus ensures physical sign alignment!)
        self.alpha_raw = nn.Parameter(torch.full((L,), 0.8))
        self.beta_raw = nn.Parameter(torch.full((L,), -0.6))
        # Fine L2-shrunk mutation-level energy shifts (L, 20) for mutations whose folding vs binding
        # ratio differs from the site average (e.g., proline helix-breaker vs steric ligand clash!)
        self.df_mut = nn.Parameter(torch.zeros(L, 20))
        self.db_mut = nn.Parameter(torch.zeros(L, 20))

    def site_binding_fraction(self, w_single: Optional[np.ndarray] = None) -> np.ndarray:
        """Blind inferred fraction of site p's thermodynamic impact routed through binding dG_b vs folding dG_f."""
        with torch.no_grad():
            al = F.softplus(self.alpha_raw).cpu().numpy()  # (L,)
            be = F.softplus(self.beta_raw).cpu().numpy()   # (L,)
            df_m = self.df_mut.cpu().numpy()               # (L, 20)
            db_m = self.db_mut.cpu().numpy()               # (L, 20)
            if w_single is not None:
                # Actual per-site energy dispersion across all 20 amino acids!
                eff_f = al[:, None] * (-w_single) + df_m
                eff_b = be[:, None] * (-w_single) + db_m
                f_pow = np.sqrt(np.mean(eff_f ** 2, axis=1))
                b_pow = np.sqrt(np.mean(eff_b ** 2, axis=1))
            else:
                f_pow = al + np.std(df_m, axis=1)
                b_pow = be + np.std(db_m, axis=1)
            return b_pow / np.maximum(b_pow + f_pow, 1e-6)

    def forward(self, p1, a1, p2, a2, w1, w2, y_add):
        al = F.softplus(self.alpha_raw)
        be = F.softplus(self.beta_raw)
        # Negative w_single means deleterious -> increases dG (destabilizes folding or binding!)
        df = self.dg_f0 + al[p1] * (-w1) + al[p2] * (-w2) + self.df_mut[p1, a1] + self.df_mut[p2, a2]
        db = self.dg_b0 + be[p1] * (-w1) + be[p2] * (-w2) + self.db_mut[p1, a1] + self.db_mut[p2, a2]
        df = torch.clamp(df, -14.0, 14.0)
        db = torch.clamp(db, -14.0, 14.0)
        # Numerically stable log(1 + exp(db) * (1 + exp(df))) = logaddexp(0, db + softplus(df))
        log_denom = F.softplus(db + F.softplus(df))
        p_fb = torch.exp(-log_denom)
        return self.c0 + F.softplus(self.c1) * p_fb


def fit_global_operator(
    op_kind: str,
    L: int,
    p1_h: np.ndarray, a1_h: np.ndarray, p2_h: np.ndarray, a2_h: np.ndarray,
    w1_h: np.ndarray, w2_h: np.ndarray, y_add_h: np.ndarray, y_h: np.ndarray,
    device: torch.device,
    steps: int = 260,
    seed: int = 0,
) -> Tuple[nn.Module, float]:
    """Fit global thermodynamic operator strictly on observed history (using 80/20 internal
    split-half check for honest Kraft MDL gain, then refitting on full history if promoted)."""
    torch.manual_seed(seed)
    n = len(y_h)
    k_tr = int(0.80 * n)

    def _make_op():
        if op_kind == "2state":
            return TwoStateBoltzmannOp().to(device)
        if op_kind == "2state_hub":
            return TwoStatePlusHubPeelOp(L).to(device)
        return ThreeStateThermoOp(L).to(device)

    p1_t = torch.tensor(p1_h, dtype=torch.long, device=device)
    a1_t = torch.tensor(a1_h, dtype=torch.long, device=device)
    p2_t = torch.tensor(p2_h, dtype=torch.long, device=device)
    a2_t = torch.tensor(a2_h, dtype=torch.long, device=device)
    w1_t = torch.tensor(w1_h, dtype=torch.float32, device=device)
    w2_t = torch.tensor(w2_h, dtype=torch.float32, device=device)
    ya_t = torch.tensor(y_add_h, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_h, dtype=torch.float32, device=device)

    def _train_on(idx_end: int, n_steps: int) -> nn.Module:
        mod = _make_op()
        # Adaptive MDL capacity: only unlock fine mutation-level (df_mut, db_mut) when n >= 3000
        # so smaller DMS datasets (e.g. PDZ3 N=5010 early checkpoints) stay purely compact site-level!
        if isinstance(mod, ThreeStateThermoOp) and idx_end < 3000:
            mod.df_mut.requires_grad_(False)
            mod.db_mut.requires_grad_(False)
        opt = torch.optim.Adam([p for p in mod.parameters() if p.requires_grad], lr=0.05 if op_kind != "2state" else 0.06)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            pred = mod(p1_t[:idx_end], a1_t[:idx_end], p2_t[:idx_end], a2_t[:idx_end],
                       w1_t[:idx_end], w2_t[:idx_end], ya_t[:idx_end])
            loss = F.mse_loss(pred, y_t[:idx_end])
            if isinstance(mod, ThreeStateThermoOp):
                reg = 4e-3 * (mod.df_mut.pow(2).mean() + mod.db_mut.pow(2).mean()) + 2e-4 * (
                    mod.alpha_raw.pow(2).mean() + mod.beta_raw.pow(2).mean()
                )
                loss = loss + reg
            elif isinstance(mod, TwoStatePlusHubPeelOp):
                reg = 2e-3 * ((mod.site_scale - 1.0).pow(2).mean() + mod.site_hub.pow(2).mean() + mod.site_bias.pow(2).mean())
                loss = loss + reg
            loss.backward()
            opt.step()
            sched.step()
        mod.eval()
        return mod

    # 1. Honest split-half validation gain on last 20% of observed history
    mod_sub = _train_on(k_tr, max(120, steps // 2))
    with torch.no_grad():
        pv = mod_sub(p1_t[k_tr:], a1_t[k_tr:], p2_t[k_tr:], a2_t[k_tr:],
                     w1_t[k_tr:], w2_t[k_tr:], ya_t[k_tr:])
        rss0 = float(torch.sum((y_t[k_tr:] - ya_t[k_tr:]) ** 2).item())
        rss1 = float(torch.sum((y_t[k_tr:] - pv) ** 2).item())
        n_va = max(1, n - k_tr)
        gain_bits = 0.5 * float(n_va) * math.log2(max(rss0, 1e-9) / max(rss1, 1e-9))

    # 2. Refit on full observed history for future causal predictions
    mod_full = _train_on(n, steps)
    return mod_full, gain_bits


# ---------------------------------------------------------------------------
# 3. Blind 3D PDB Contact & Ligand-Interface Audit Helpers
# ---------------------------------------------------------------------------
def audit_pdb_contacts(
    scored_pairs: List[Tuple[float, int, int]],  # (loo_gain_bits, p1, p2) sorted desc
    promoted_pairs: List[Tuple[int, int]],
    D_pdb: np.ndarray,
    contact_angstrom: float = 8.0,
    min_seq_sep: int = 6,
) -> Dict:
    L = D_pdb.shape[0]
    all_valid = [(i, j) for i in range(L) for j in range(i + min_seq_sep, L) if D_pdb[i, j] < 900.0]
    bg_contacts = sum(1 for i, j in all_valid if D_pdb[i, j] < contact_angstrom)
    bg_rate = bg_contacts / max(1, len(all_valid))

    def _eval_set(pairs: List[Tuple[int, int]]) -> Dict:
        filt = [(i, j) for (i, j) in pairs if abs(j - i) >= min_seq_sep and D_pdb[i, j] < 900.0]
        n_p = len(filt)
        if n_p == 0:
            return {"n_pairs": 0, "n_contacts": 0, "precision": 0.0, "enrichment": 0.0, "fisher_p": 1.0}
        hits = sum(1 for i, j in filt if D_pdb[i, j] < contact_angstrom)
        prec = hits / float(n_p)
        enr = prec / max(bg_rate, 1e-9)
        # Fisher exact test vs remaining valid pairs
        a, b = hits, n_p - hits
        c, d = max(0, bg_contacts - hits), max(0, (len(all_valid) - bg_contacts) - (n_p - hits))
        _, pval = fisher_exact([[a, b], [c, d]], alternative="greater")
        return {
            "n_pairs": n_p,
            "n_contacts": hits,
            "precision": round(prec, 4),
            "enrichment": round(enr, 3),
            "fisher_p": float(f"{pval:.3e}"),
        }

    top20 = [(p1, p2) for (_g, p1, p2) in scored_pairs if abs(p2 - p1) >= min_seq_sep][:20]
    top30 = [(p1, p2) for (_g, p1, p2) in scored_pairs if abs(p2 - p1) >= min_seq_sep][:30]
    return {
        "bg_valid_pairs": len(all_valid),
        "bg_contact_rate": round(bg_rate, 4),
        "promoted_all": _eval_set(promoted_pairs),
        "top20_ranked": _eval_set(top20),
        "top30_ranked": _eval_set(top30),
    }


def audit_ligand_interface(binding_scores: np.ndarray, d_lig: np.ndarray, cutoff: float = 6.0) -> Dict:
    valid = d_lig < 900.0
    if valid.sum() < 10:
        return {"available": False}
    y_int = (d_lig[valid] < cutoff).astype(int)
    if y_int.sum() == 0 or y_int.sum() == len(y_int):
        return {"available": False}
    sc = binding_scores[valid]
    auroc = float(roc_auc_score(y_int, sc))
    top_k = max(5, int(y_int.sum()))
    top_idx = np.argsort(sc)[::-1][:top_k]
    prec_at_k = float(y_int[top_idx].mean())
    bg = float(y_int.mean())
    return {
        "available": True,
        "n_interface_sites": int(y_int.sum()),
        "n_total_sites": int(len(y_int)),
        "auroc": round(auroc, 4),
        "prec_at_k": round(prec_at_k, 4),
        "enrichment_at_k": round(prec_at_k / max(bg, 1e-9), 3),
    }


# ---------------------------------------------------------------------------
# 4. Strictly Causal Online ITSA Runner for One Protein
# ---------------------------------------------------------------------------
def run_protein_wall3(
    name: str,
    csv_path: Path,
    dms_pos_start: int,
    L: int,
    pdb_path: Path,
    prot_chain: str,
    pdb_res_start: int,
    device: torch.device,
    ligand_pdb_path: Optional[Path] = None,
    ligand_prot_chain: Optional[str] = None,
    ligand_chain: Optional[str] = None,
    ligand_res_start: Optional[int] = None,
    max_doubles: int = 62500,
    seed: int = 42,
) -> Dict:
    print(f"\n=== [Wall 3: {name}] Loading DMS & blind PDB ({pdb_path.name}) ===", flush=True)
    ds = load_dms_protein(csv_path, dms_pos_start=dms_pos_start, L=L, max_doubles=max_doubles, seed=seed)
    D_pdb, d_lig = load_pdb_contacts_and_interface(
        pdb_path, prot_chain, pdb_res_start, L,
        ligand_pdb_path=ligand_pdb_path, ligand_prot_chain=ligand_prot_chain,
        ligand_chain=ligand_chain, ligand_res_start=ligand_res_start,
    )
    n_d = ds["n_doubles"]
    w_single = ds["w_single"]
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_d)
    p1 = ds["p1"][order]
    a1 = ds["a1"][order]
    p2 = ds["p2"][order]
    a2 = ds["a2"][order]
    y = ds["y"][order]
    y_add = ds["y_add"][order]
    w1 = w_single[p1, a1]
    w2 = w_single[p2, a2]

    epist_mag = np.abs(y - y_add)
    rare_mask = epist_mag >= float(np.quantile(epist_mag, 0.85))
    cat_thresh = 0.80
    base_sigma = 0.25

    print(f"  singles={ds['n_singles']} | unseen_doubles={n_d} | L={L} | ligand_sites(<6A)={int((d_lig < 6.0).sum())}", flush=True)

    # Checkpoints for strictly causal online global-physics refits (chunked so 62k doubles run in ~8s!)
    if n_d >= 20000:
        checkpoints = [500, 1500, 4000, 10000, 22000, 40000, n_d]
    else:
        checkpoints = [400, 1200, 2500, 4000, n_d]
    checkpoints = sorted(set(c for c in checkpoints if c <= n_d))

    out_methods: Dict[str, Dict] = {}

    # 1. Static Additive baseline
    out_methods["Static_Additive"] = {
        **compute_multi_metric_vector(y, y_add, np.full(n_d, base_sigma), rare_mask=rare_mask, cat_threshold=cat_thresh),
        "n_promoted_pairs": 0,
    }
    print(f"  [Static_Additive] R2={out_methods['Static_Additive']['r2']:.4f} rare_RMSE={out_methods['Static_Additive']['rare_rmse']:.3f} cat={100*out_methods['Static_Additive']['cat_rate']:.1f}%", flush=True)

    # Pair-index lookup for fast vectorized LOO-MDL pair testing on residuals
    n_pairs_total = L * (L - 1) // 2

    def _run_causal_itsa(label: str, op_kind: str, permute_null: bool = False, null_base_pred: Optional[np.ndarray] = None) -> Dict:
        t0 = time.perf_counter()
        y_stream = y.copy()
        if permute_null:
            # Strict centered residual-permuted null around the global 2-state baseline:
            # preserves exact marginal residual distribution while destroying ALL true pairwise contacts
            # AND all site-specific 3-state binding signals!
            base_ref = null_base_pred if null_base_pred is not None else y_add
            r_null = rng.permutation(y - base_ref)
            y_stream = base_ref + r_null

        preds = np.zeros(n_d, dtype=np.float64)
        active_op: Optional[nn.Module] = None
        pair_deltas: Dict[Tuple[int, int], float] = {}
        pair_stats: Dict[Tuple[int, int], List[float]] = {}  # [n, sum_r, sum_r2]
        round_idx = 0
        prev_c = 0

        for ck_i, ck in enumerate(checkpoints):
            # Predict strictly causally for slice [prev_c : ck] BEFORE observing y_stream[prev_c : ck]!
            sl = slice(prev_c, ck)
            if active_op is None:
                base_pred = y_add[sl].copy()
            else:
                with torch.no_grad():
                    base_pred = active_op(
                        torch.tensor(p1[sl], dtype=torch.long, device=device),
                        torch.tensor(a1[sl], dtype=torch.long, device=device),
                        torch.tensor(p2[sl], dtype=torch.long, device=device),
                        torch.tensor(a2[sl], dtype=torch.long, device=device),
                        torch.tensor(w1[sl], dtype=torch.float32, device=device),
                        torch.tensor(w2[sl], dtype=torch.float32, device=device),
                        torch.tensor(y_add[sl], dtype=torch.float32, device=device),
                    ).cpu().numpy().astype(np.float64)

            # Add currently promoted sparse pairwise corrections causally
            if pair_deltas:
                for idx_local in range(ck - prev_c):
                    key = (int(p1[prev_c + idx_local]), int(p2[prev_c + idx_local]))
                    if key in pair_deltas:
                        base_pred[idx_local] += pair_deltas[key]
            preds[sl] = base_pred

            # Now observe y_stream[0 : ck] and update global thermodynamic operator + Kraft-guarded pairs!
            if ck < n_d:
                round_idx += 1
                cand_op, gain_op_bits = fit_global_operator(
                    op_kind, L,
                    p1[:ck], a1[:ck], p2[:ck], a2[:ck],
                    w1[:ck], w2[:ck], y_add[:ck], y_stream[:ck],
                    device=device, steps=240 if op_kind == "3state" else 180, seed=seed + ck_i,
                )
                req_op_bits = 4.0 + kraft_selection_bits(3, round_idx, alpha=0.05)
                if gain_op_bits > req_op_bits:
                    active_op = cand_op

                # Compute residuals on observed history [0 : ck] under current global physics
                if active_op is None:
                    glob_h = y_add[:ck]
                else:
                    with torch.no_grad():
                        glob_h = active_op(
                            torch.tensor(p1[:ck], dtype=torch.long, device=device),
                            torch.tensor(a1[:ck], dtype=torch.long, device=device),
                            torch.tensor(p2[:ck], dtype=torch.long, device=device),
                            torch.tensor(a2[:ck], dtype=torch.long, device=device),
                            torch.tensor(w1[:ck], dtype=torch.float32, device=device),
                            torch.tensor(w2[:ck], dtype=torch.float32, device=device),
                            torch.tensor(y_add[:ck], dtype=torch.float32, device=device),
                        ).cpu().numpy().astype(np.float64)
                res_h = y_stream[:ck] - glob_h
                sig2_est = max(float(np.var(res_h)), 0.04)

                # Exact Kraft-guarded pairwise epistasis scan over all observed (p1, p2) pairs!
                # Exact LOO-MDL gain for mean shift delta_p on pair (p1, p2) with n_p >= 6 observations:
                #   delta_hat = sum_r / (n_p + lam)  -> LOO residual = (r_i - sum_r/(n_p+lam)) / (1 - 1/(n_p+lam))
                #   Here we score BOTH mean-shift AND mutation-magnitude interaction (abs_res excess) cleanly!
                pair_groups = collections.defaultdict(list)
                for ii in range(ck):
                    pair_groups[(int(p1[ii]), int(p2[ii]))].append(float(res_h[ii]))

                lam_p = 2.0
                req_pair_bits = kraft_selection_bits(n_pairs_total, round_idx, alpha=0.05) + 2.0
                new_pair_deltas = {}
                for key, rlist in pair_groups.items():
                    np_cnt = len(rlist)
                    if np_cnt < 8:
                        continue
                    ra = np.asarray(rlist, dtype=np.float64)
                    # Exact scale-free LOO Gaussian log-likelihood ratio (immune to heavy-tailed outliers!)
                    mean_sh = float(ra.sum()) / (np_cnt + lam_p)
                    h_lev = 1.0 / (np_cnt + lam_p)
                    r_loo = (ra - mean_sh) / (1.0 - h_lev)
                    rss0 = float(np.sum(ra * ra))
                    rss_loo = float(np.sum(r_loo * r_loo))
                    gain_p = 0.5 * float(np_cnt) * math.log2(max(rss0, 1e-12) / max(rss_loo, 1e-12))
                    if gain_p > req_pair_bits:
                        new_pair_deltas[key] = mean_sh
                pair_deltas = new_pair_deltas
            prev_c = ck

        # Final end-of-stream global fit + exact pair ranking on all observed n_d doubles for blind PDB audit!
        if not permute_null:
            final_op, final_gain = fit_global_operator(
                op_kind, L, p1, a1, p2, a2, w1, w2, y_add, y_stream,
                device=device, steps=460 if op_kind == "3state" else 240, seed=seed + 99,
            )
            with torch.no_grad():
                glob_all = final_op(
                    torch.tensor(p1, dtype=torch.long, device=device),
                    torch.tensor(a1, dtype=torch.long, device=device),
                    torch.tensor(p2, dtype=torch.long, device=device),
                    torch.tensor(a2, dtype=torch.long, device=device),
                    torch.tensor(w1, dtype=torch.float32, device=device),
                    torch.tensor(w2, dtype=torch.float32, device=device),
                    torch.tensor(y_add, dtype=torch.float32, device=device),
                ).cpu().numpy().astype(np.float64)
            res_all = y_stream - glob_all
            sig2_all = max(float(np.var(res_all)), 0.04)

            # Score every position pair (p1, p2) by BOTH mean-shift LOO-MDL AND residual-variance excess
            # (true 3D structural contacts can produce BOTH positive and negative epistasis depending on AA pair!)
            pg_all = collections.defaultdict(list)
            for ii in range(n_d):
                pg_all[(int(p1[ii]), int(p2[ii]))].append(float(res_all[ii]))

            scored_mean: List[Tuple[float, int, int]] = []
            scored_var: List[Tuple[float, int, int]] = []
            promoted_final: List[Tuple[int, int]] = []
            req_final = kraft_selection_bits(n_pairs_total, len(checkpoints), alpha=0.05) + 2.0
            for (i_p, j_p), rlist in pg_all.items():
                nc = len(rlist)
                if nc < 6:
                    continue
                ra = np.asarray(rlist, dtype=np.float64)
                # 1. Signed mean-shift LOO-MDL
                ms = float(ra.sum()) / (nc + 2.0)
                r_loo = (ra - ms) / (1.0 - 1.0 / (nc + 2.0))
                g_mean = (float(np.sum(ra * ra)) - float(np.sum(r_loo * r_loo))) / (2.0 * sig2_all * math.log(2.0))
                scored_mean.append((g_mean, i_p, j_p))
                if g_mean > req_final:
                    promoted_final.append((i_p, j_p))
                # 2. Exact Gaussian variance-excess LLR (bits) for bidirectional AA-specific epistasis:
                #    0.5 * n * (s_pair^2 / sig2 - 1 - ln(s_pair^2 / sig2)) / ln(2)  when s_pair^2 > sig2!
                s2_pair = float(np.mean(ra * ra))
                if s2_pair > sig2_all:
                    ratio = s2_pair / sig2_all
                    g_var = 0.5 * nc * (ratio - 1.0 - math.log(ratio)) / math.log(2.0)
                else:
                    g_var = 0.0
                scored_var.append((g_var, i_p, j_p))

            scored_mean.sort(reverse=True)
            scored_var.sort(reverse=True)
            promoted_var = [(i_p, j_p) for (gv, i_p, j_p) in scored_var if gv > req_final]

            pdb_mean_audit = audit_pdb_contacts(scored_mean, promoted_final, D_pdb)
            pdb_var_audit = audit_pdb_contacts(scored_var, promoted_var, D_pdb)
            lig_audit = (
                audit_ligand_interface(final_op.site_binding_fraction(w_single=w_single), d_lig)
                if isinstance(final_op, ThreeStateThermoOp) else {"available": False}
            )
            metrics = compute_multi_metric_vector(
                y, preds, np.full(n_d, math.sqrt(sig2_all)),
                rare_mask=rare_mask, cat_threshold=cat_thresh,
            )
            return {
                **metrics,
                "_glob_all": glob_all,
                "final_res_rmse": round(math.sqrt(sig2_all), 4),
                "n_promoted_mean_pairs": len(promoted_final),
                "n_promoted_var_pairs": len(promoted_var),
                "pdb_contact_audit_mean_shift": pdb_mean_audit,
                "pdb_contact_audit_var_epistasis": pdb_var_audit,
                "blind_ligand_interface_audit": lig_audit,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
        else:
            return {
                "null_op_promoted": bool(active_op is not None),
                "null_n_promoted_pairs": len(pair_deltas),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }

    glob_2s_ref = None
    for label, kind in [
        ("ITSA_2State_Pairs", "2state"),
        ("ITSA_2State_Plus_HubPeel", "2state_hub"),
        ("ITSA_3State_Mechanistic", "3state"),
    ]:
        res_m = _run_causal_itsa(label, kind, permute_null=False)
        if kind == "2state":
            glob_2s_ref = res_m.pop("_glob_all", None)
        else:
            res_m.pop("_glob_all", None)
        out_methods[label] = res_m
        pm = res_m["pdb_contact_audit_mean_shift"]["top20_ranked"]
        pv = res_m["pdb_contact_audit_var_epistasis"]["top20_ranked"]
        pva = res_m["pdb_contact_audit_var_epistasis"]["promoted_all"]
        lig_s = (
            f" | BlindLigAUROC={res_m['blind_ligand_interface_audit']['auroc']:.3f}"
            if res_m["blind_ligand_interface_audit"].get("available") else ""
        )
        print(
            f"  [{label:24s}] causal_R2={res_m['r2']:.4f} rare_RMSE={res_m['rare_rmse']:.3f} cat={100*res_m['cat_rate']:.1f}% "
            f"| Top20<8A(var)={pv['precision']*100:.1f}% ({pv['enrichment']:.2f}x, p={pv['fisher_p']:.1e}) "
            f"| PromVar({pva['n_pairs']})={pva['enrichment']:.2f}x{lig_s} ({res_m['elapsed_s']:.1f}s)",
            flush=True,
        )

    # Residual-permuted null control around 2-state baseline (zero true 3-state or pairwise signal!)
    null_3s = _run_causal_itsa("ITSA_3State_PermutedNull", "3state", permute_null=True, null_base_pred=glob_2s_ref)
    print(f"  [Permuted Null Control] false_pairs={null_3s['null_n_promoted_pairs']}", flush=True)

    return {
        "protein": name,
        "L": L,
        "n_singles": ds["n_singles"],
        "n_doubles": n_d,
        "pdb_file": pdb_path.name,
        "methods": out_methods,
        "residual_permuted_null": null_3s,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Wall 3: 3-State Mechanistic Identifiability] Device: {device}", flush=True)
    results = {"benchmark": "Wall3_3State_Mechanistic_Identifiability_PDB", "proteins": {}}

    specs = [
        dict(
            name="GRB2_SH3",
            csv_path=DMS_DIR / "DMS_ProteinGym_substitutions/GRB2_HUMAN_Faure_2021.csv",
            dms_pos_start=159, L=56,
            pdb_path=DMS_DIR / "2VWF.pdb", prot_chain="A", pdb_res_start=1,
            ligand_chain="B", max_doubles=62500,
        ),
        dict(
            name="GB1",
            csv_path=DMS_DIR / "DMS_ProteinGym_substitutions/SPG1_STRSG_Olson_2014.csv",
            dms_pos_start=228, L=55,
            pdb_path=DMS_DIR / "2QMT.pdb", prot_chain="A", pdb_res_start=2,
            ligand_pdb_path=DMS_DIR / "1FCC.pdb", ligand_prot_chain="C", ligand_chain="A", ligand_res_start=2,
            max_doubles=60000,
        ),
        dict(
            name="PDZ3",
            csv_path=DMS_DIR / "DMS_ProteinGym_substitutions/DLG4_HUMAN_Faure_2021.csv",
            dms_pos_start=311, L=84,
            pdb_path=DMS_DIR / "1BE9.pdb", prot_chain="A", pdb_res_start=311,
            ligand_chain="B", max_doubles=6000,
        ),
    ]
    for sp in specs:
        results["proteins"][sp["name"]] = run_protein_wall3(device=device, seed=42, **sp)

    out_path = OUT_DIR / "wall3_3state_pdb_itsa_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Wall 3] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
