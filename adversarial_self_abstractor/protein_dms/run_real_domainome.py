"""Track 2B Real Multi-Homolog Domainome 1.0 Benchmark: Human Homeodomains (PF00046, 29 domains, L=56).

Zero-leakage WHOLE-DOMAIN generalization benchmark on Beltran et al. (Domainome 1.0, Zenodo 14356805):
  - 29 gaplessly aligned human TF homeodomains (exact length L=56, conserved WFQNRR recognition helix)
  - Train on 19 human homeodomains, validate on 4 unseen human homeodomains, test on 6 COMPLETELY
    UNSEEN human homeodomains (zero sequence overlap, zero domain-ID leakage!).

Tests whether equilibrium folding thermodynamics + sparse 3D-contact epistasis (1ENH.pdb) derived
from first principles can predict mutational stability effects on brand-new human proteins:
  - f_BB1: ProteinDilatedCNN (taking [mut_seq, mut_seq - wt_seq] channels)
  - f_BB2: CrossHomologAttentionNet (full-sequence + WT-delta Transformer)
  - H1: Universal additive ddG_i(x_i) - ddG_i(wt_i) (background-independent)
  - H2: Two-state Boltzmann folding across homologs: a * (sigmoid(-dG(x)) - sigmoid(-dG(wt)))
        where dG(wt) is predicted purely from the unseen homolog's 56-aa sequence!
  - H3: Two-latent-state (3-state U <-> F <-> D) equilibrium across homologs
  - H4: Additive + 3D-contact pairwise couplings J_ij(x_i, x_j) - J_ij(wt_i, wt_j) (1ENH.pdb)
  - H5: Composed Boltzmann folding + sparse residual-flagged 3D-contact couplings!
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_SAN_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))

from adversarial_self_abstractor.models_e2e import pearson_r
from adversarial_self_abstractor.protein_dms.encoding import (
    AA_ALPHABET,
    AA_PROPS,
    N_AA,
    encode_aa_indices,
    load_pdb_distance_matrix,
)
from adversarial_self_abstractor.protein_dms.loop import extract_contact_pairs
from adversarial_self_abstractor.protein_dms.models_e2e import _make_protein_features, _ProtResBlock


def load_domainome_pfam(tsv_path: Path, pfam: str = "PF00046", target_len: int = 56, min_input: float = 10.0):
    """Load all gaplessly aligned domains of exact length `target_len` from Domainome Table 2."""
    by_dom = collections.defaultdict(list)
    with open(tsv_path) as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if f"_{pfam}_" not in row["domain_ID"]:
                continue
            if row["STOP"] == "TRUE":
                continue
            seq = row["aa_seq"].strip().upper()
            if len(seq) != target_len or not (set(seq) <= set(AA_ALPHABET)):
                continue
            try:
                inp = float(row["mean_input_count"])
                fit = float(row["normalized_fitness"])
            except (ValueError, TypeError):
                continue
            if inp < min_input or not np.isfinite(fit):
                continue
            by_dom[row["domain_ID"]].append((seq, fit))

    records = []
    dom_wts = {}
    for did, items in sorted(by_dom.items()):
        if len(items) < 200:
            continue
        seqs = [s for s, _ in items]
        wt = "".join(collections.Counter(s[i] for s in seqs).most_common(1)[0][0] for i in range(target_len))
        dom_wts[did] = wt
        for s, y in items:
            if s != wt:
                records.append((did, s, wt, y))
    return records, dom_wts


def load_homeodomain_dist_56(pdb_path: Path) -> np.ndarray:
    """Embed 54-aa 1ENH.pdb C-beta distance matrix into 56x56 (exact 1:1 alignment on residues 0..53)."""
    d54 = load_pdb_distance_matrix(pdb_path, chain="A")
    d56 = np.full((56, 56), 99.0, dtype=np.float64)
    n = min(d54.shape[0], 56)
    d56[:n, :n] = d54[:n, :n]
    np.fill_diagonal(d56, 0.0)
    return d56


# --------------------------------------------------------------------------- Cross-Homolog Black Boxes

def _make_pair_features(mut_seqs, wt_seqs) -> np.ndarray:
    """(N, 50, L): [mut_features (25), mut_features - wt_features (25)] so BB sees BOTH background & mutation."""
    fm = _make_protein_features(mut_seqs)
    fw = _make_protein_features(wt_seqs)
    return np.concatenate([fm, fm - fw], axis=1).astype(np.float32)


class CrossHomologCNN(nn.Module):
    """Black Box #1: Dilated 1D ResNet over [mut_seq, delta_from_wt] channels."""
    def __init__(self, hidden=48, dropout=0.15):
        super().__init__()
        self.stem = nn.Conv1d(51, hidden, kernel_size=5, padding=2)
        self.blocks = nn.ModuleList([_ProtResBlock(hidden, k=5, dilation=d, dropout=dropout) for d in (1, 2, 4)])
        self.head = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, x):
        B, _, L = x.shape
        pos = torch.linspace(-1.0, 1.0, L, device=x.device, dtype=x.dtype).view(1, 1, L).expand(B, 1, L)
        h = F.gelu(self.stem(torch.cat([x, pos], dim=1)))
        for blk in self.blocks:
            h = blk(h)
        pooled = torch.cat([h.mean(dim=-1), h.max(dim=-1).values], dim=-1)
        return self.head(pooled).squeeze(-1)


class CrossHomologTransformer(nn.Module):
    """Black Box #2 & Residual Hunter: Transformer attending over full homolog sequence + mutated site."""
    def __init__(self, seq_len=56, d_model=48, n_heads=4, n_layers=2, dropout=0.15, zero_init_head=False):
        super().__init__()
        self.in_proj = nn.Linear(50, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.03)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 3,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, 1))
        if zero_init_head:
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        # x: (B, 50, L); channels 25..44 are delta one-hot!
        L = x.shape[2]
        is_mut = (x[:, 25:45, :].abs().sum(dim=1) > 0.5).unsqueeze(-1).float()  # (B, L, 1)
        h = self.in_proj(x.transpose(1, 2)) + self.pos_emb[:, :L, :]
        h = self.norm(self.encoder(h))
        h_mut = (h * is_mut).sum(dim=1)
        h_bg = h.mean(dim=1)
        return self.head(torch.cat([h_mut, h_bg], dim=-1)).squeeze(-1)


def train_homolog_nn(model, x_tr, y_tr, x_va, y_va, epochs=18, batch_size=256, lr=2e-3, wd=3e-4, seed=0, dev=None):
    dev = dev or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(dev)
    xt = torch.from_numpy(x_tr)
    yt = torch.from_numpy(np.asarray(y_tr, dtype=np.float32))
    xv = torch.from_numpy(x_va)
    yv = np.asarray(y_va, dtype=np.float64)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    rng = np.random.default_rng(seed)

    def _pred(arr):
        model.eval()
        out = []
        with torch.no_grad():
            for a in range(0, len(arr), 512):
                out.append(model(arr[a : a + 512].to(dev)).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    best_mse = float(np.mean((_pred(xv) - yv) ** 2))
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(xt))
        for a in range(0, len(xt), batch_size):
            idx = perm[a : a + batch_size]
            loss = F.mse_loss(model(xt[idx].to(dev)), yt[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        mse = float(np.mean((_pred(xv) - yv) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return model, _pred


# --------------------------------------------------------------------------- Cross-Homolog Biophysical Portfolio

class CrossHomologBiophysModel(nn.Module):
    """Unified family-level biophysical hypothesis for multi-homolog Domainome DMS.

    mode:
      - 'H1_additive'       : y = y0 + (E(x) - E(wt))
      - 'H2_boltzmann'      : y = y0 + amp * (sigmoid(-dG(x)) - sigmoid(-dG(wt)))
      - 'H3_three_state'    : y = y0 + amp * (p_fold_active(x) - p_fold_active(wt)) with 2 latent energies
      - 'H4_add_contacts'   : additive + 3D-contact pairwise energy difference (J(x) - J(wt))
      - 'H5_composed'       : Boltzmann / 3-state folding + sparse 3D-contact pairwise couplings in dG!
    """
    def __init__(self, L: int, mode: str, pairs: list[tuple[int, int]] | None = None, l2_single: float = 2e-3, l2_pair: float = 5e-3):
        super().__init__()
        self.L = L
        self.mode = mode
        self.pairs = [(int(i), int(j)) for (i, j) in (pairs or [])]
        self.l2_single = l2_single
        self.l2_pair = l2_pair
        self.register_buffer("aa_props", torch.from_numpy(AA_PROPS))  # (20, 5)

        self.y0 = nn.Parameter(torch.tensor(0.0))
        self.log_amp = nn.Parameter(torch.tensor(0.2))
        self.dg0 = nn.Parameter(torch.tensor(-1.2))
        # Hierarchical physical-property + residue table (mean-centered per position for identifiability)
        self.w_phys = nn.Parameter(torch.zeros(L, 5))
        self.delta = nn.Parameter(torch.zeros(L, N_AA))

        if mode in ("H3_three_state", "H5_composed_3state"):
            self.dg2_0 = nn.Parameter(torch.tensor(-0.8))
            self.w_phys2 = nn.Parameter(torch.zeros(L, 5))
            self.delta2 = nn.Parameter(torch.zeros(L, N_AA))
        else:
            self.w_phys2 = None

        n_p = len(self.pairs)
        if n_p > 0:
            self.M = nn.Parameter(torch.zeros(n_p, 5, 5))
            self.U = nn.Parameter(torch.randn(n_p, N_AA, 2) * 0.02)
            self.V = nn.Parameter(torch.randn(n_p, N_AA, 2) * 0.02)
            self.register_buffer("pair_i", torch.tensor([p[0] for p in self.pairs], dtype=torch.long))
            self.register_buffer("pair_j", torch.tensor([p[1] for p in self.pairs], dtype=torch.long))
        else:
            self.M = None

    def _site_tbl(self, w, d):
        raw = w @ self.aa_props.T + d
        return raw - raw.mean(dim=1, keepdim=True)

    def _pair_energy(self, idx: torch.Tensor) -> torch.Tensor:
        if self.M is None or not self.pairs:
            return torch.zeros(idx.shape[0], device=idx.device)
        P = len(self.pairs)
        p_idx = torch.arange(P, device=idx.device).unsqueeze(0)
        aa_i = idx[:, self.pair_i]
        aa_j = idx[:, self.pair_j]
        phi_i = self.aa_props[aa_i]
        phi_j = self.aa_props[aa_j]
        e_phys = torch.einsum("bpk,pkl,bpl->b", phi_i, self.M, phi_j)
        U0 = self.U - self.U.mean(dim=1, keepdim=True)
        V0 = self.V - self.V.mean(dim=1, keepdim=True)
        e_res = (U0[p_idx, aa_i] * V0[p_idx, aa_j]).sum(dim=(1, 2))
        return e_phys + e_res

    def _eval_state(self, idx: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(self.L, device=idx.device).unsqueeze(0)
        # Scale sum slightly so initial 56-site steps never saturate sigmoid into dead gradients
        e1 = self.dg0 + self._site_tbl(self.w_phys, self.delta)[pos, idx].sum(dim=1) + self._pair_energy(idx)
        if self.mode in ("H1_additive", "H4_add_contacts"):
            return e1
        e1 = e1.clamp(-10.0, 10.0)
        if self.w_phys2 is None:
            return torch.sigmoid(-e1)
        e2 = (self.dg2_0 + self._site_tbl(self.w_phys2, self.delta2)[pos, idx].sum(dim=1)).clamp(-10.0, 10.0)
        logits = torch.stack([torch.zeros_like(e1), -e1, -(e1 + e2)], dim=1)
        return F.softmax(logits, dim=1)[:, 2]

    def forward(self, mut_idx: torch.Tensor, wt_idx: torch.Tensor) -> torch.Tensor:
        sm = self._eval_state(mut_idx)
        sw = self._eval_state(wt_idx)
        if self.mode in ("H1_additive", "H4_add_contacts"):
            return self.y0 + (sm - sw)
        return self.y0 + torch.exp(self.log_amp.clamp(-1.5, 2.5)) * (sm - sw)

    def reg_loss(self) -> torch.Tensor:
        loss = self.l2_single * (0.25 * (self.w_phys ** 2).mean() + 2.0 * (self.delta ** 2).mean())
        if self.w_phys2 is not None:
            loss = loss + self.l2_single * (0.25 * (self.w_phys2 ** 2).mean() + 2.0 * (self.delta2 ** 2).mean())
        if self.M is not None:
            loss = loss + self.l2_pair * (0.3 * (self.M ** 2).mean() + 3.0 * ((self.U ** 2).mean() + (self.V ** 2).mean()))
        return loss

    @torch.no_grad()
    def pair_coupling_norms(self):
        if self.M is None or not self.pairs:
            return []
        U0 = self.U - self.U.mean(dim=1, keepdim=True)
        V0 = self.V - self.V.mean(dim=1, keepdim=True)
        out = []
        for k, pair in enumerate(self.pairs):
            J_k = self.aa_props @ self.M[k] @ self.aa_props.T + U0[k] @ V0[k].T
            out.append((pair, float(torch.linalg.norm(J_k).item())))
        out.sort(key=lambda x: -x[1])
        return out


def fit_homolog_biophys(model, tr_mi, tr_wi, tr_y, va_mi, va_wi, va_y, epochs=450, lr=0.015, seed=0, dev=None):
    dev = dev or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    model = model.to(dev)
    t_mi = torch.from_numpy(tr_mi).long().to(dev)
    t_wi = torch.from_numpy(tr_wi).long().to(dev)
    t_y = torch.from_numpy(np.asarray(tr_y, dtype=np.float32)).to(dev)
    v_mi = torch.from_numpy(va_mi).long().to(dev)
    v_wi = torch.from_numpy(va_wi).long().to(dev)
    v_y = torch.from_numpy(np.asarray(va_y, dtype=np.float32)).to(dev)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_v = float("inf")
    best_st = None
    for ep in range(epochs):
        model.train()
        loss = F.mse_loss(model(t_mi, t_wi), t_y) + model.reg_loss()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if ep % 5 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                vl = float(F.mse_loss(model(v_mi, v_wi), v_y).item())
            if vl < best_v:
                best_v = vl
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(dev) for k, v in best_st.items()})
    model.eval()
    return model, best_v


@torch.no_grad()
def pred_homolog_biophys(model, mi, wi, dev=None) -> np.ndarray:
    dev = dev or next(model.parameters()).device
    model.eval()
    return model(torch.from_numpy(mi).long().to(dev), torch.from_numpy(wi).long().to(dev)).cpu().numpy().astype(np.float64)


def detect_homolog_epistatic_contacts(tr_mi, tr_wi, tr_resid, dist_mat, cutoff_A=7.5, top_k=15):
    """Train-only localization of 3D contacts (i, j) where mutating i has background-dependent residuals
    strongly correlated with the background residue identity at 3D-neighboring site j!"""
    is_mut = tr_mi != tr_wi  # (N, L)
    mut_pos = is_mut.argmax(axis=1)  # each Domainome variant is a single mutant at pos i
    contacts = extract_contact_pairs(dist_mat, cutoff_A=cutoff_A, min_seq_sep=3)
    scored = []
    for (i, j) in contacts:
        # Check mutations at i conditioned on background residue at j, AND mutations at j conditioned on background at i
        stat = 0.0
        n_obs = 0
        for m_site, bg_site in ((i, j), (j, i)):
            mask = mut_pos == m_site
            if mask.sum() < 20:
                continue
            r_sub = tr_resid[mask]
            bg_aa = tr_wi[mask, bg_site]
            # Between-group variance of residuals explained by background residue identity at 3D neighbor!
            tot_var = float(np.var(r_sub)) + 1e-6
            expl = 0.0
            for aa in np.unique(bg_aa):
                sub = r_sub[bg_aa == aa]
                if len(sub) >= 5:
                    expl += (len(sub) / len(r_sub)) * ((float(np.mean(sub)) - float(np.mean(r_sub))) ** 2)
            stat += (expl / tot_var) * np.sqrt(mask.sum())
            n_obs += int(mask.sum())
        if n_obs > 0:
            scored.append({"pair": (i, j), "score": float(stat), "dist_A": round(float(dist_mat[i, j]), 2), "n_obs": n_obs})
    scored.sort(key=lambda d: -d["score"])
    return scored[:top_k]


def run_domainome_campaign(tsv_path: Path, pdb_path: Path, out_dir: Path, seed: int = 42):
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sha = hashlib.sha256(tsv_path.read_bytes()).hexdigest()[:16]
    print(f"[Track 2B Real Domainome 1.0] PF00046 Human Homeodomains (sha256={sha}) + {pdb_path.name} on {dev}")

    records, dom_wts = load_domainome_pfam(tsv_path, pfam="PF00046", target_len=56, min_input=10.0)
    dist_mat = load_homeodomain_dist_56(pdb_path)
    all_doms = sorted(dom_wts.keys())
    rng = np.random.default_rng(seed)
    perm_d = rng.permutation(len(all_doms))
    tr_doms = set(all_doms[i] for i in perm_d[:19])
    va_doms = set(all_doms[i] for i in perm_d[19:23])
    te_doms = set(all_doms[i] for i in perm_d[23:])
    print(f"Loaded {len(records)} variants across {len(all_doms)} human homeodomains (L=56)")
    print(f"ZERO-LEAKAGE WHOLE-DOMAIN SPLIT: train={len(tr_doms)} domains, val={len(va_doms)} domains, test={len(te_doms)} UNSEEN domains")
    print(f"  Held-out unseen human homeodomains: {sorted(te_doms)}")

    def _pack(dom_set):
        sub = [r for r in records if r[0] in dom_set]
        dids = [r[0] for r in sub]
        ms = [r[1] for r in sub]
        ws = [r[2] for r in sub]
        ys = np.array([r[3] for r in sub], dtype=np.float64)
        return dids, ms, ws, ys, encode_aa_indices(ms), encode_aa_indices(ws), _make_pair_features(ms, ws)

    tr_d, tr_m, tr_w, tr_y, tr_mi, tr_wi, tr_x = _pack(tr_doms)
    va_d, va_m, va_w, va_y, va_mi, va_wi, va_x = _pack(va_doms)
    te_d, te_m, te_w, te_y, te_mi, te_wi, te_x = _pack(te_doms)
    print(f"Variant counts: train={len(tr_y)}, val={len(va_y)}, test={len(te_y)}")

    def _eval(pred):
        r_all = pearson_r(te_y, pred)
        r2_all = 1.0 - float(np.mean((te_y - pred) ** 2) / max(float(np.var(te_y)), 1e-12))
        per_dom = {}
        for did in sorted(te_doms):
            mask = np.array([d == did for d in te_d])
            per_dom[did] = round(pearson_r(te_y[mask], pred[mask]), 4)
        return {
            "test_r": round(r_all, 4),
            "test_r2": round(r2_all, 4),
            "mean_unseen_domain_r": round(float(np.mean(list(per_dom.values()))), 4),
            "per_domain_r": per_dom,
        }

    # 1. Black-box baselines (f_BB1 CNN, f_BB2 Transformer)
    f_bb1, pred1 = train_homolog_nn(CrossHomologCNN(hidden=48), tr_x, tr_y, va_x, va_y, epochs=18, seed=seed, dev=dev)
    f_bb2, pred2 = train_homolog_nn(CrossHomologTransformer(seq_len=56, d_model=48), tr_x, tr_y, va_x, va_y, epochs=18, seed=seed + 1, dev=dev)
    p_bb1 = pred1(torch.from_numpy(te_x))
    p_bb2 = pred2(torch.from_numpy(te_x))
    bb_baselines = {
        "f_BB1_cnn": _eval(p_bb1),
        "f_BB2_transformer": _eval(p_bb2),
        "bb_ensemble": _eval(0.5 * (p_bb1 + p_bb2)),
    }
    print(
        f"[Black-Box Baselines] f_BB1(CNN) r={bb_baselines['f_BB1_cnn']['test_r']} (mean_dom={bb_baselines['f_BB1_cnn']['mean_unseen_domain_r']}) | "
        f"f_BB2(Trans) r={bb_baselines['f_BB2_transformer']['test_r']} (mean_dom={bb_baselines['f_BB2_transformer']['mean_unseen_domain_r']})"
    )

    def _run_rbb(p_tr, p_va, p_te, r_seed):
        r_tr, r_va, r_te = tr_y - p_tr, va_y - p_va, te_y - p_te
        rbb, pr = train_homolog_nn(
            CrossHomologTransformer(seq_len=56, d_model=48, zero_init_head=True),
            tr_x, r_tr, va_x, r_va, epochs=14, lr=2e-3, wd=5e-4, seed=r_seed, dev=dev,
        )
        te_rp = pr(torch.from_numpy(te_x))
        bio_mse = float(np.mean(r_te ** 2))
        joint_mse = float(np.mean((r_te - te_rp) ** 2))
        tot_var = float(np.var(te_y))
        res_r2 = 1.0 - joint_mse / max(float(np.var(r_te)), 1e-12)
        return {
            "residual_test_r": round(pearson_r(r_te, te_rp), 4),
            "residual_test_r2": round(res_r2, 4),
            "blackbox_var_fraction_remaining": round(max(0.0, (bio_mse - joint_mse) / max(tot_var, 1e-12)), 4),
            "bio_only_test_r": round(pearson_r(te_y, p_te), 4),
            "bio_plus_residual_test_r": round(pearson_r(te_y, p_te + te_rp), 4),
        }

    # 2. First-Principles Biophysical Hypothesis Portfolio (H1..H4)
    contacts_3d = extract_contact_pairs(dist_mat, cutoff_A=7.5, min_seq_sep=3)
    specs = [
        ("H1_additive", []),
        ("H2_boltzmann", []),
        ("H3_three_state", []),
        ("H4_add_contacts", contacts_3d),
    ]
    portfolio = {}
    fitted = {}
    for k, (mode, pairs) in enumerate(specs):
        mod, vmse = fit_homolog_biophys(
            CrossHomologBiophysModel(56, mode=mode, pairs=pairs),
            tr_mi, tr_wi, tr_y, va_mi, va_wi, va_y, epochs=480, lr=0.015, seed=seed + k, dev=dev,
        )
        p_tr = pred_homolog_biophys(mod, tr_mi, tr_wi, dev=dev)
        p_va = pred_homolog_biophys(mod, va_mi, va_wi, dev=dev)
        p_te = pred_homolog_biophys(mod, te_mi, te_wi, dev=dev)
        rinfo = _run_rbb(p_tr, p_va, p_te, seed + 10 + k)
        ev = _eval(p_te)
        portfolio[mode] = {"val_mse": round(vmse, 5), **ev, "residual_hunter": rinfo}
        fitted[mode] = (mod, vmse)
        print(
            f"[Portfolio {mode:<18}] val_mse={vmse:.5f} | test_r={ev['test_r']:.4f} (mean_dom={ev['mean_unseen_domain_r']:.4f}) | "
            f"r_BB_resR2={rinfo['residual_test_r2']:.4f} var_left={rinfo['blackbox_var_fraction_remaining']:.4f}"
        )

    # 3. Falsify & Compose: select best backbone among H1/H2/H3 on VAL + add residual-flagged 3D contacts
    best_bb_mode = min(("H1_additive", "H2_boltzmann", "H3_three_state"), key=lambda m: fitted[m][1])
    cur_mod, cur_vmse = fitted[best_bb_mode]
    comp_mode = (
        "H5_composed_3state" if best_bb_mode == "H3_three_state"
        else ("H5_composed_2state" if best_bb_mode == "H2_boltzmann" else "H4_add_contacts")
    )
    active_pairs = []
    compose_history = []
    print(f"\n[Compose] Selected backbone={best_bb_mode} (val_mse={cur_vmse:.5f})")

    for rnd in range(1, 3):
        tr_res = tr_y - pred_homolog_biophys(cur_mod, tr_mi, tr_wi, dev=dev)
        cands = detect_homolog_epistatic_contacts(tr_mi, tr_wi, tr_res, dist_mat, cutoff_A=7.5, top_k=20)
        new_p = [c["pair"] for c in cands if c["pair"] not in active_pairs][:10]
        if not new_p:
            break
        trial_pairs = active_pairs + new_p
        trial, t_vmse = fit_homolog_biophys(
            CrossHomologBiophysModel(56, mode=comp_mode, pairs=trial_pairs, l2_single=2e-3, l2_pair=1e-2),
            tr_mi, tr_wi, tr_y, va_mi, va_wi, va_y, epochs=500, lr=0.015, seed=seed + 100 + rnd, dev=dev,
        )
        acc = t_vmse < cur_vmse - 2e-4
        rec = {
            "round": rnd,
            "proposed_pairs": [list(p) for p in new_p],
            "total_pairs": len(trial_pairs),
            "val_mse_before": round(cur_vmse, 5),
            "val_mse_after": round(t_vmse, 5),
            "accepted": acc,
        }
        if acc:
            cur_mod, cur_vmse, active_pairs = trial, t_vmse, trial_pairs
            p_tr = pred_homolog_biophys(cur_mod, tr_mi, tr_wi, dev=dev)
            p_va = pred_homolog_biophys(cur_mod, va_mi, va_wi, dev=dev)
            p_te = pred_homolog_biophys(cur_mod, te_mi, te_wi, dev=dev)
            rinfo = _run_rbb(p_tr, p_va, p_te, seed + 200 + rnd)
            ev = _eval(p_te)
            rec["test_metrics"] = ev
            rec["residual_hunter"] = rinfo
            print(
                f"[Compose Round {rnd}] ACCEPTED +{len(new_p)} contacts | val_mse={t_vmse:.5f} | "
                f"test_r={ev['test_r']:.4f} (mean_dom={ev['mean_unseen_domain_r']:.4f}) | "
                f"r_BB_resR2={rinfo['residual_test_r2']:.4f} var_left={rinfo['blackbox_var_fraction_remaining']:.4f}"
            )
            compose_history.append(rec)
        else:
            print(f"[Compose Round {rnd}] REJECTED +{len(new_p)} contacts (val_mse {t_vmse:.5f} vs {cur_vmse:.5f})")
            compose_history.append(rec)
            break

    top_couplings = [
        {"pair_0idx": list(p), "norm": round(v, 3), "cb_dist_A": round(float(dist_mat[p[0], p[1]]), 2)}
        for (p, v) in cur_mod.pair_coupling_norms()[:10]
    ]
    summary = {
        "dataset": "Domainome 1.0 (Beltran et al., Zenodo 14356805) — PF00046 Human Homeodomains (L=56)",
        "sha256_prefix": sha,
        "pdb": pdb_path.name,
        "split_domains": {"train": sorted(tr_doms), "val": sorted(va_doms), "test_unseen": sorted(te_doms)},
        "split_variants": {"train": len(tr_y), "val": len(va_y), "test": len(te_y)},
        "black_box_baselines": bb_baselines,
        "portfolio": portfolio,
        "compose_history": compose_history,
        "top_learned_3d_contacts": top_couplings,
    }
    (out_dir / "domainome_pf00046_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {out_dir / 'domainome_pf00046_summary.json'}")
    return summary


if __name__ == "__main__":
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data")
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("adversarial_self_abstractor/runs/protein_dms_domainome_pf00046")
    run_domainome_campaign(
        data_dir / "Extended_data_Table_2_fitness_scores_normalized_domainranks.txt",
        data_dir / "1ENH.pdb",
        out_dir,
    )
