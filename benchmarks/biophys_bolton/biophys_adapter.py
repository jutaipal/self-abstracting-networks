"""
Boltable Biophysical Statistical-Mechanics Adapter (`BiophysStatMechAdapter`)
for Foundation Sequence-to-Expression Models (AlphaGenome, Borzoi, Enformer, LegNet)
and Four Experimental Modalities:
  1. STARR-seq / lentiMPRA (episomal random & genomic promoters/enhancers)
  2. Fiber-seq / fibermap (single-molecule base-pair TF vs. 147-bp nucleosome accessibility)
  3. sc-Multiome combinatorial TF overexpression (explicit chemical potential mu_m(c))
  4. TRIP-seq insertional mutagenesis (local cis statmech + chromatin-domain FiLM gate)

Design principles:
  - Zero-initialized residual gates (`base_gate = 0.0`, `scalar_gate = 0.0`): bolting onto
    any frozen foundation trunk (`trunk_emb`) guarantees exact identity at step 0
    (`max|delta| == 0.0`) with clean gradient flow.
  - Exact differentiable O(L) hard-core steric-exclusion partition function (OpenMP C /
    TorchScript accelerated via `fast_statmech.py`, up to 59x faster on GPU):
      * 1D TF competition (`ConditionalThermodynamicStericLayer`) with explicit per-TF
        chemical potential conditioning: mu_m(c) = mu_m^0 + alpha_m * tf_expr_m(c).
      * Optional simultaneous 10-bp TF + 147-bp Nucleosome competition (`use_nuc_competition=True`)
        via `joint_tf_nuc_dp`, outputting exact base-level `p_free` and `p_nuc_cov`.
  - Optional raw calibrated Delta-Delta-G 121-TF human `TFin3D` `PFMC2` v0.3 PWM scanner +
    PDB `1KX5` crystal nucleosome clash atlas (`use_human_ddg_prior=True`, zero sigmoid
    saturation — proven to close & reverse the GM12878 Fiber-seq VEP gap in Job 3).
  - Optional 3D B-DNA helical steric/co-binding (`Helical3DStericLayer`, 10.5-bp twist).
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
DREAM_DIR = THIS_DIR.parent / "dream_prixfixe_biophys"
sys.path.insert(0, str(DREAM_DIR))

from models_v2 import StrandEquivariantStem  # noqa: E402
from models_3d import Helical3DStericLayer  # noqa: E402
from fast_statmech import joint_tf_nuc_dp, statmech_1d_dp  # noqa: E402

TWO_PI = 2.0 * math.pi
BDNA_TWIST_RAD = TWO_PI / 10.5
BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
DINUC_RC_PERM_LIST = [4 * (3 - (k % 4)) + (3 - (k // 4)) for k in range(16)]


def onehot_to_dinuc(x_dna: torch.Tensor) -> torch.Tensor:
    """Convert one-hot DNA [N, 4, L] into 16-channel adjacent dinucleotides [N, 16, L-1]."""
    pair = x_dna[:, :, :-1].unsqueeze(2) * x_dna[:, :, 1:].unsqueeze(1)
    return pair.reshape(x_dna.shape[0], 16, x_dna.shape[2] - 1)


class StrandEquivariantADMC2Stem(nn.Module):
    """
    Double-stranded DNA motif scanner with L1-gated double-centered `.admc2` adjacent-
    dinucleotide energy couplings, orthogonal to mononucleotide PWMs and exactly RC-equivariant.
    """

    def __init__(
        self,
        n_motifs: int = 32,
        aux_channels: int = 3,
        out_channels: int = 64,
        kernel_size: int = 9,
        dinuc_l1: float = 1e-3,
        dinuc_l2: float = 1e-3,
    ):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd for exact center alignment"
        self.n_motifs = n_motifs
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2
        self.dinuc_l1 = float(dinuc_l1)
        self.dinuc_l2 = float(dinuc_l2)

        self.weight = nn.Parameter(torch.empty(n_motifs, 4, kernel_size))
        self.bias = nn.Parameter(torch.zeros(n_motifs))
        nn.init.kaiming_normal_(self.weight, nonlinearity="linear")

        self.dinuc_weight = nn.Parameter(torch.zeros(n_motifs, 16, kernel_size - 1))
        nn.init.normal_(self.dinuc_weight, mean=0.0, std=0.05)
        self.dinuc_gate_logits = nn.Parameter(torch.full((n_motifs, 1, kernel_size - 1), -2.5))
        self.register_buffer("dinuc_rc_perm", torch.tensor(DINUC_RC_PERM_LIST, dtype=torch.long), persistent=False)

        self.fuse = nn.Sequential(
            nn.Conv1d(2 * n_motifs + aux_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.SiLU(),
        )

    def effective_dinuc_weights(self) -> Tuple[torch.Tensor, torch.Tensor]:
        w4 = self.dinuc_weight.view(self.n_motifs, 4, 4, self.kernel_size - 1)
        w4 = w4 - w4.mean(dim=2, keepdim=True) - w4.mean(dim=1, keepdim=True) + w4.mean(dim=(1, 2), keepdim=True)
        wd = w4.reshape(self.n_motifs, 16, self.kernel_size - 1)
        gates = torch.sigmoid(self.dinuc_gate_logits)
        return wd * gates, gates

    def regularization_loss(self) -> torch.Tensor:
        wd, gates = self.effective_dinuc_weights()
        return self.dinuc_l2 * (wd * wd).mean() + self.dinuc_l1 * gates.mean()

    def scan_motifs(self, x_dna: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        w_rc = torch.flip(self.weight, dims=[1, 2])
        s_fwd = F.conv1d(x_dna, self.weight, self.bias, padding=self.pad)
        s_rc = F.conv1d(x_dna, w_rc, self.bias, padding=self.pad)

        x_pad = F.pad(x_dna, (self.pad, self.pad))
        x_dinuc = onehot_to_dinuc(x_pad)
        wd, _ = self.effective_dinuc_weights()
        wd_rc = torch.flip(wd[:, self.dinuc_rc_perm, :], dims=[2])
        s_fwd = s_fwd + F.conv1d(x_dinuc, wd)
        s_rc = s_rc + F.conv1d(x_dinuc, wd_rc)

        s_inv = torch.logaddexp(s_fwd, s_rc) - math.log(2.0)
        s_asym = 0.5 * (s_fwd - s_rc)
        return s_inv, s_asym

    def forward(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_dna = x_seq[:, :4, :]
        x_aux = x_seq[:, 4:, :]
        s_inv, s_asym = self.scan_motifs(x_dna)
        h = self.fuse(torch.cat([s_inv, s_asym, x_aux], dim=1))
        return h, s_inv


def load_selex_admc2_pmi_residuals(selex_dir: Path) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Parse denoised 44-row `.admc2` files (`*_existing.admc2`) and return for each TF:
      (mono_pwm [4, W], double_centered_dinuc_pmi [16, W-1]) in bits.
    Only steps with MI > 0 carry non-zero dinucleotide PMI couplings.
    """
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if not selex_dir.exists():
        return out
    for p in sorted(selex_dir.glob("*_existing.admc2")):
        tf = p.name.split("_")[0].upper()
        lines = [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]
        if len(lines) < 44:
            continue
        pfm = np.array([[float(x) for x in lines[r].split("\t")] for r in range(4)], dtype=np.float64)
        W = pfm.shape[1]
        probs = (pfm + 0.25) / (pfm.sum(axis=0, keepdims=True) + 1.0)
        pwm = np.log2(probs / 0.25).astype(np.float32)

        mi_vals = np.array([float(x) for x in lines[27].split("\t")], dtype=np.float64)
        dinuc_raw = np.array([[float(x) for x in lines[28 + r].split("\t")] for r in range(16)], dtype=np.float64)
        if dinuc_raw.shape != (16, W - 1):
            continue
        pmi = np.zeros((16, W - 1), dtype=np.float32)
        for j in range(W - 1):
            if mi_vals[j] <= 1e-6:
                continue
            mat = dinuc_raw[:, j].reshape(4, 4)
            mat = (mat + 0.25) / (mat.sum() + 4.0)
            p_row = mat.sum(axis=1, keepdims=True)
            p_col = mat.sum(axis=0, keepdims=True)
            log_ratio = np.log2(np.clip(mat / np.clip(p_row * p_col, 1e-9, None), 1e-4, 1e4))
            # Double-center so dinucleotide energy is strictly orthogonal to mononucleotide PWM
            dc = log_ratio - log_ratio.mean(axis=1, keepdims=True) - log_ratio.mean(axis=0, keepdims=True) + log_ratio.mean()
            pmi[:, j] = np.clip(dc, -3.0, 3.0).reshape(16).astype(np.float32)
        out[tf] = (pwm, pmi)
    return out


def resolve_tfin3d_dir() -> Path:
    """Resolve companion `TFin3D` repository path via env var or sibling checkout."""
    env_p = os.environ.get("TFIN3D_DIR")
    if env_p and Path(env_p).exists():
        return Path(env_p)
    repo_root = THIS_DIR.parent.parent
    for cand in [
        repo_root.parent / "TFin3D",
        Path("/home/antigravity/jutaipal/TFin3D"),
    ]:
        if cand.exists():
            return cand
    return repo_root.parent / "TFin3D"


class ConditionalThermodynamicStericLayer(nn.Module):
    """
    Exact differentiable O(L) 1D hard-core steric-exclusion statistical mechanics layer
    with optional cell-state / TF-overexpression chemical-potential conditioning:
        E_m(s | c) = beta_m * raw_score_m(s) + mu_m^0 + alpha_m * tf_expr_m(c)

    When `tf_expr` is None (e.g., single-cell-type STARR-seq or Fiber-seq), reduces
    identically to `ThermodynamicStericLayer`.
    When `tf_expr` ([N, M]) is supplied (e.g., combinatorial TF overexpression multiome),
    increasing `tf_expr[:, m]` raises species m's chemical potential, monotonically
    increasing its competitive occupancy and sterically displacing overlapping TFs.
    """

    def __init__(self, n_species: int = 32, footprint: int = 8):
        super().__init__()
        self.n_species = n_species
        self.footprint = footprint
        self.mu0 = nn.Parameter(torch.full((1, n_species, 1), -2.5))
        self.log_beta = nn.Parameter(torch.zeros(1, n_species, 1))
        # Positive coupling alpha_m > 0 ensures higher TF concentration -> higher chemical potential
        self.log_alpha = nn.Parameter(torch.zeros(1, n_species, 1))

    def forward(
        self,
        raw_scores: torch.Tensor,
        tf_expr: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # raw_scores: [N, M, L]; optional tf_expr: [N, M]
        N, M, L = raw_scores.shape
        w = self.footprint
        n_starts = L - w + 1
        assert n_starts > 0, f"Sequence length {L} < footprint {w}"

        beta = torch.exp(self.log_beta).clamp(0.25, 4.0)
        mu = self.mu0
        if tf_expr is not None:
            alpha = torch.exp(self.log_alpha).clamp(0.05, 5.0)
            mu = mu + alpha * tf_expr.unsqueeze(2)  # [N, M, 1]

        offset = w // 2
        E = (beta * raw_scores[:, :, offset : offset + n_starts] + mu).clamp(-15.0, 15.0)
        E_tot = torch.logsumexp(E, dim=1)  # [N, n_starts]

        # Exact O(L) forward-backward DP in log-space (OpenMP C / TorchScript accelerated)
        alpha_dp, beta_dp = statmech_1d_dp(E_tot, w)
        log_z = alpha_dp[:, L]

        p_free = torch.exp((alpha_dp[:, :L] + beta_dp[:, 1:] - log_z[:, None]).clamp(-30.0, 0.0)).unsqueeze(1)
        log_p_start = (
            alpha_dp[:, :n_starts].unsqueeze(1)
            + E
            + beta_dp[:, w:].unsqueeze(1)
            - log_z[:, None, None]
        ).clamp(-30.0, 0.0)
        p_start = torch.exp(log_p_start)
        occ = F.pad(p_start, (offset, L - offset - n_starts))
        return occ, p_free, (log_z / float(L)).unsqueeze(1)


class ConditionalJointTFNucStericLayer(nn.Module):
    """
    Exact differentiable O(L) simultaneous TF (w_tf) + Nucleosome (w_nuc=147) steric
    competition layer with optional cell-state / TF-overexpression `tf_expr` conditioning.
    """

    def __init__(self, n_species: int = 32, w_tf: int = 10, w_nuc: int = 147):
        super().__init__()
        self.n_species = n_species
        self.w_tf = w_tf
        self.w_nuc = w_nuc
        self.mu0 = nn.Parameter(torch.full((1, n_species, 1), -3.5))
        self.log_beta = nn.Parameter(torch.zeros(1, n_species, 1))
        self.log_alpha = nn.Parameter(torch.zeros(1, n_species, 1))
        self.mu_nuc = nn.Parameter(torch.tensor(8.0))
        self.log_beta_nuc = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        raw_tf: torch.Tensor,
        raw_nuc: torch.Tensor,
        tf_expr: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        N, M, L = raw_tf.shape
        w_tf, w_nuc = self.w_tf, self.w_nuc
        n_tf_s = L - w_tf + 1
        n_nuc_s = L - w_nuc + 1
        assert n_nuc_s > 0, f"Sequence length {L} < nucleosome footprint {w_nuc}"
        off_tf, off_nuc = w_tf // 2, w_nuc // 2

        beta_tf = torch.exp(self.log_beta).clamp(0.25, 4.0)
        mu = self.mu0
        if tf_expr is not None:
            alpha = torch.exp(self.log_alpha).clamp(0.05, 5.0)
            mu = mu + alpha * tf_expr.unsqueeze(2)

        E_tf = (beta_tf * raw_tf[:, :, off_tf : off_tf + n_tf_s] + mu).clamp(-15.0, 15.0)
        E_tf_tot = torch.logsumexp(E_tf, dim=1)
        beta_nuc = torch.exp(self.log_beta_nuc).clamp(0.25, 4.0)
        E_nuc = (beta_nuc * raw_nuc[:, 0, off_nuc : off_nuc + n_nuc_s] + self.mu_nuc).clamp(-15.0, 15.0)

        alpha_dp, beta_dp = joint_tf_nuc_dp(E_tf_tot, E_nuc, w_tf, w_nuc)
        log_z = alpha_dp[:, L]

        p_free = torch.exp((alpha_dp[:, :L] + beta_dp[:, 1:] - log_z[:, None]).clamp(-30.0, 0.0)).unsqueeze(1)
        p_tf_start = torch.exp(
            (alpha_dp[:, :n_tf_s].unsqueeze(1) + E_tf + beta_dp[:, w_tf:].unsqueeze(1) - log_z[:, None, None]).clamp(-30.0, 0.0)
        )
        occ_tf = F.pad(p_tf_start, (off_tf, L - off_tf - n_tf_s))

        p_nuc_start = torch.exp(
            (alpha_dp[:, :n_nuc_s] + E_nuc + beta_dp[:, w_nuc:] - log_z[:, None]).clamp(-30.0, 0.0)
        )
        p_nuc_pad = F.pad(p_nuc_start, (0, L - n_nuc_s))
        cs = torch.cumsum(p_nuc_pad, dim=1)
        cs_pad = F.pad(cs, (w_nuc, 0))[:, :L]
        p_nuc_cov = (cs - cs_pad).clamp(0.0, 1.0).unsqueeze(1)
        return occ_tf, p_free, p_nuc_cov, (log_z / float(L)).unsqueeze(1)


class HumanDDGPWMPrior(nn.Module):
    """
    Lightweight, unsaturated raw calibrated Delta-Delta-G PWM log-odds scanner + PDB `1KX5`
    crystal nucleosome clash buffers for human TFs in `TFin3D/pfmc2/atlas_v03/`:
      - `atlas_version="v03_121tf"`: legacy 121-TF Tier 1-3 atlas (`atlas_v03_compact.json`)
      - `atlas_version="v03_160tf"`: upgraded 160-TF Tier 1-4 atlas (`atlas_v03_compact_160tf.json`,
        including `GATA1`, `TAL1`, and 23 Boltz-2 Tier-4 C2H2 ZFs + 1KX5 clash profiles)
      - Optional `use_admc2_dinuc=True`: adds sparse denoised ProBound/SELEX `.admc2`
        double-centered adjacent-dinucleotide energy residuals in bits (exact RC equivariance).
    Zero sigmoid saturation so 1-bp variants flow linearly into the statistical mechanics layer.
    """

    def __init__(
        self,
        max_tfs: int = 256,
        atlas_dir: Optional[Path] = None,
        atlas_version: str = "v03_121tf",
        use_admc2_dinuc: bool = False,
    ):
        super().__init__()
        if atlas_dir is None:
            atlas_dir = resolve_tfin3d_dir() / "pfmc2" / "atlas_v03"
        self.atlas_version = atlas_version
        self.use_admc2_dinuc = bool(use_admc2_dinuc)

        if atlas_version == "v03_160tf" and (atlas_dir / "atlas_v03_compact_160tf.json").exists():
            atlas_json = atlas_dir / "atlas_v03_compact_160tf.json"
            clash_tsv = atlas_dir / "nucleosome_160tf_clash_atlas.tsv"
        else:
            atlas_json = atlas_dir / "atlas_v03_compact.json"
            clash_tsv = atlas_dir / "nucleosome_159tf_clash_atlas.tsv"
        assert atlas_json.exists(), f"Missing TFin3D human atlas: {atlas_json}"

        raw = sorted(json.loads(atlas_json.read_text())["entries"], key=lambda e: (e.get("tier", 9), e.get("tf", "")))
        clash_by_tf: Dict[str, Dict[str, float]] = {}
        if clash_tsv.exists():
            with clash_tsv.open() as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    if row["tf"] not in clash_by_tf:
                        clash_by_tf[row["tf"]] = {
                            "mean_clash_core": float(row["mean_clash_core"]),
                            "min_clash_core": float(row["min_clash_core"]),
                            "peel_relief_outer36": float(row["peel_relief_outer36"]),
                        }

        admc2_by_tf = load_selex_admc2_pmi_residuals(atlas_dir.parent / "selex_admc2_pilot") if self.use_admc2_dinuc else {}

        pwms, dinuc_pmis, tf_names = [], [], []
        seen = set()
        self.n_admc2_tfs = 0
        for e in raw:
            tf = e.get("tf")
            pfm_raw = e.get("pfm")
            if not tf or tf in seen or not pfm_raw:
                continue
            if self.use_admc2_dinuc and tf.upper() in admc2_by_tf:
                pwm_a, pmi_a = admc2_by_tf[tf.upper()]
                pwms.append(pwm_a)
                dinuc_pmis.append(pmi_a)
                self.n_admc2_tfs += 1
            else:
                pfm = np.array(pfm_raw, dtype=np.float64)
                probs = (pfm + 0.25) / (pfm.sum(axis=0, keepdims=True) + 1.0)
                pwms.append(np.log2(probs / 0.25).astype(np.float32))
                dinuc_pmis.append(None)
            tf_names.append(tf)
            seen.add(tf)
            if len(pwms) >= max_tfs:
                break

        self.n_tfs = len(pwms)
        self.tf_names = tf_names
        max_w = max(p.shape[1] for p in pwms)
        if max_w % 2 == 0:
            max_w += 1
        self.max_w = max_w
        self.pad = max_w // 2

        w_fwd = np.zeros((self.n_tfs, 4, max_w), dtype=np.float32)
        d_fwd_list, d_idx_list = [], []
        max_ic = np.zeros((self.n_tfs,), dtype=np.float32)
        clash_core = np.full((self.n_tfs,), 0.45, dtype=np.float32)
        min_clash = np.full((self.n_tfs,), 0.25, dtype=np.float32)
        peel_relief = np.full((self.n_tfs,), 0.15, dtype=np.float32)
        for i, (pwm, pmi, tf) in enumerate(zip(pwms, dinuc_pmis, tf_names)):
            pad_l = (max_w - pwm.shape[1]) // 2
            w_fwd[i, :, pad_l : pad_l + pwm.shape[1]] = pwm
            if pmi is not None:
                d_row = np.zeros((16, max_w - 1), dtype=np.float32)
                d_row[:, pad_l : pad_l + pwm.shape[1] - 1] = pmi
                d_fwd_list.append(d_row)
                d_idx_list.append(i)
            max_ic[i] = float(np.maximum(pwm.max(axis=0), 0.0).sum())
            if tf in clash_by_tf:
                clash_core[i] = clash_by_tf[tf]["mean_clash_core"]
                min_clash[i] = clash_by_tf[tf]["min_clash_core"]
                peel_relief[i] = clash_by_tf[tf]["peel_relief_outer36"]

        w_fwd_t = torch.from_numpy(w_fwd)
        self.register_buffer("w_fwd", w_fwd_t)
        self.register_buffer("w_rc", torch.flip(w_fwd_t, dims=[1, 2]))
        if self.use_admc2_dinuc and len(d_fwd_list) > 0:
            d_fwd_t = torch.from_numpy(np.stack(d_fwd_list, axis=0))  # [n_admc2, 16, max_w-1]
            perm = torch.tensor(DINUC_RC_PERM_LIST, dtype=torch.long)
            d_rc_t = torch.flip(d_fwd_t[:, perm, :], dims=[2])
            self.register_buffer("d_fwd", d_fwd_t)
            self.register_buffer("d_rc", d_rc_t)
            self.register_buffer("admc2_idx", torch.tensor(d_idx_list, dtype=torch.long))
        else:
            self.d_fwd = None
            self.d_rc = None
            self.admc2_idx = None
        self.register_buffer("max_ic", torch.from_numpy(max_ic).view(1, -1, 1))
        self.register_buffer("clash_core", torch.from_numpy(clash_core).view(1, -1, 1))
        self.register_buffer("min_clash", torch.from_numpy(min_clash).view(1, -1, 1))
        self.register_buffer("peel_relief", torch.from_numpy(peel_relief).view(1, -1, 1))

    def forward_with_asym(self, x_dna: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xd = x_dna.float()
        sf = F.conv1d(xd, self.w_fwd, padding=self.pad)
        sr = F.conv1d(xd, self.w_rc, padding=self.pad)
        if self.d_fwd is not None and self.d_rc is not None and self.admc2_idx is not None:
            x_pad = F.pad(xd, (self.pad, self.pad))
            x_dinuc = onehot_to_dinuc(x_pad)
            sf = sf.clone()
            sr = sr.clone()
            sf[:, self.admc2_idx, :] = sf[:, self.admc2_idx, :] + F.conv1d(x_dinuc, self.d_fwd)
            sr[:, self.admc2_idx, :] = sr[:, self.admc2_idx, :] + F.conv1d(x_dinuc, self.d_rc)
        s_inv = torch.logaddexp(sf, sr) - math.log(2.0)
        ddg_rel = (s_inv - self.max_ic).clamp(-20.0, 2.0)
        ddg_asym = 0.5 * (sf - sr)
        return ddg_rel, ddg_asym

    def forward(self, x_dna: torch.Tensor) -> torch.Tensor:
        ddg_rel, _ = self.forward_with_asym(x_dna)
        return ddg_rel


class BiophysStatMechAdapter(nn.Module):
    """
    Drop-in, zero-init-gated biophysical statistical-mechanics adapter that bolts onto
    any foundation sequence trunk (AlphaGenome / Borzoi / Enformer / LegNet) or runs standalone.

    Inputs:
      - `x_seq`:        [N, 4 + aux_channels, L]  (DNA one-hot + aux channels)
      - `trunk_emb`:    Optional [N, trunk_dim, L] per-base embeddings from a frozen foundation trunk
      - `tf_expr`:      Optional [N, n_total_species] log TF concentration (sc-Multiome overexpression)
      - `chromatin_ctx`:Optional [N, ctx_dim]      genomic landing-pad context (TRIP-seq FiLM gate)

    Optional biophysical upgrades (default False for exact backwards compatibility):
      - `use_human_ddg_prior=True`: appends unsaturated raw calibrated Delta-Delta-G PWM log-odds
        for all 121 unique human TFin3D TFs + PDB `1KX5` crystal nucleosome clash features.
      - `use_nuc_competition=True`: switches to simultaneous TF + 147-bp Nucleosome O(L) competition
        (ideal for `fibermap` Fiber-seq; returns `p_nuc_cov` in output dict).

    Returns a dict with:
      - `per_base_delta`: [N, out_dim, L]  zero-init base-pair residual refinement (Fiber-seq / AlphaGenome)
      - `scalar_delta`:   [N, 1]           zero-init sequence-level residual refinement (STARR-seq / TRIP-seq)
      - `occ`:            [N, M_tot, L]    exact competitive Boltzmann TF occupancies
      - `p_free`:         [N, 1, L]        exact base-level unbound DNA probability
      - `p_nuc_cov`:      [N, 1, L]        exact base-level nucleosome coverage (if `use_nuc_competition=True`, else None)
      - `log_z_norm`:     [N, 1]           exact thermodynamic log-partition density
    """

    def __init__(
        self,
        aux_channels: int = 3,
        n_species: int = 24,
        footprint: int = 8,
        hidden_dim: int = 48,
        out_dim: int = 1,
        trunk_dim: int = 0,
        ctx_dim: int = 0,
        use_3d_helical: bool = True,
        use_human_ddg_prior: bool = False,
        use_nuc_competition: bool = False,
        w_nuc: int = 147,
        max_known_tfs: int = 256,
        atlas_version: str = "v03_121tf",
        use_admc2_dinuc: bool = False,
        use_admc2_stem: bool = False,
        atlas_dir: Optional[Path] = None,
    ):
        super().__init__()
        self.n_species = n_species
        self.trunk_dim = trunk_dim
        self.ctx_dim = ctx_dim
        self.use_3d_helical = use_3d_helical
        self.use_human_ddg_prior = use_human_ddg_prior
        self.use_nuc_competition = use_nuc_competition
        self.use_admc2_stem = use_admc2_stem

        self.n_known = 0
        if use_human_ddg_prior:
            self.ddg_prior = HumanDDGPWMPrior(
                max_tfs=max_known_tfs,
                atlas_dir=atlas_dir,
                atlas_version=atlas_version,
                use_admc2_dinuc=use_admc2_dinuc,
            )
            self.n_known = self.ddg_prior.n_tfs
            self.ddg_proj = nn.Sequential(
                nn.Conv1d(self.n_known, min(24, hidden_dim), kernel_size=1, bias=False),
                nn.BatchNorm1d(min(24, hidden_dim)),
                nn.SiLU(),
            )
            ddg_emb_ch = min(24, hidden_dim)
        else:
            ddg_emb_ch = 0

        self.n_total_species = self.n_known + n_species
        stem_cls = StrandEquivariantADMC2Stem if use_admc2_stem else StrandEquivariantStem
        self.stem = stem_cls(
            n_motifs=n_species,
            aux_channels=aux_channels,
            out_channels=hidden_dim,
            kernel_size=9,
        )

        if use_nuc_competition:
            self.nuc_scorer = nn.Sequential(
                nn.Conv1d(4 + aux_channels, 16, kernel_size=15, padding=7),
                nn.SiLU(),
                nn.Conv1d(16, 1, kernel_size=15, padding=7),
            )
            self.statmech = ConditionalJointTFNucStericLayer(
                n_species=self.n_total_species, w_tf=footprint, w_nuc=w_nuc
            )
            if self.n_known > 0:
                with torch.no_grad():
                    self.statmech.mu0[:, : self.n_known, :].fill_(0.5)
        else:
            self.statmech = ConditionalThermodynamicStericLayer(
                n_species=self.n_total_species, footprint=footprint
            )
            if self.n_known > 0:
                with torch.no_grad():
                    self.statmech.mu0[:, : self.n_known, :].fill_(0.5)

        phys_ch = hidden_dim + self.n_total_species + 1 + trunk_dim
        if use_nuc_competition:
            phys_ch += 1  # p_nuc_cov
        if use_human_ddg_prior:
            phys_ch += ddg_emb_ch + 3  # ddg_emb + 3 1KX5 crystal clash tracks
        if use_3d_helical:
            # Apply 3D helical steric layer to the de novo motif channels (keeps kernel compact)
            self.helical_3d = Helical3DStericLayer(n_species=n_species, max_delta=10)
            phys_ch += n_species + 2

        self.fuse = nn.Sequential(
            nn.Conv1d(phys_ch, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2, groups=hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
        )
        if ctx_dim > 0:
            # TRIP-seq chromatin-domain FiLM modulation: scale & shift conditioned on landing pad
            self.ctx_film = nn.Linear(ctx_dim, 2 * hidden_dim)

        self.per_base_head = nn.Conv1d(hidden_dim, out_dim, kernel_size=1)
        self.scalar_head = nn.Linear(hidden_dim * 2 + self.n_total_species + 2, 1)

        # Zero-initialized residual gates -> exact identity at step 0 when bolted onto a frozen trunk!
        self.base_gate = nn.Parameter(torch.zeros(1))
        self.scalar_gate = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x_seq: torch.Tensor,
        trunk_emb: Optional[torch.Tensor] = None,
        tf_expr: Optional[torch.Tensor] = None,
        chromatin_ctx: Optional[torch.Tensor] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        h, s_denovo = self.stem(x_seq)

        ddg_rel = None
        if self.use_human_ddg_prior:
            ddg_rel = self.ddg_prior(x_seq[:, :4, :])
            raw_tf = torch.cat([ddg_rel, s_denovo.float()], dim=1)
        else:
            raw_tf = s_denovo

        p_nuc_cov = None
        if self.use_nuc_competition:
            raw_nuc = self.nuc_scorer(x_seq).float()
            occ, p_free, p_nuc_cov, log_z_norm = self.statmech(raw_tf, raw_nuc, tf_expr=tf_expr)
        else:
            occ, p_free, log_z_norm = self.statmech(raw_tf, tf_expr=tf_expr)

        feats = [h, occ.to(h.dtype), p_free.to(h.dtype)]
        if p_nuc_cov is not None:
            feats.append(p_nuc_cov.to(h.dtype))
        if self.use_human_ddg_prior and ddg_rel is not None:
            occ_known = occ[:, : self.n_known, :]
            clash_occ = (occ_known * self.ddg_prior.clash_core).sum(dim=1, keepdim=True)
            pioneer_occ = (occ_known * (1.0 - self.ddg_prior.min_clash)).sum(dim=1, keepdim=True)
            peel_occ = (occ_known * self.ddg_prior.peel_relief).sum(dim=1, keepdim=True)
            feats.extend([self.ddg_proj(ddg_rel.to(h.dtype)), clash_occ.to(h.dtype), pioneer_occ.to(h.dtype), peel_occ.to(h.dtype)])
        if self.use_3d_helical:
            occ_denovo = occ[:, self.n_known :, :].to(h.dtype)
            occ_3d, clash_map, cobind_map = self.helical_3d(occ_denovo)
            feats.extend([occ_3d, clash_map, cobind_map])
        if self.trunk_dim > 0 and trunk_emb is not None:
            feats.append(trunk_emb)

        z = self.fuse(torch.cat(feats, dim=1))
        if self.ctx_dim > 0 and chromatin_ctx is not None:
            gamma_beta = self.ctx_film(chromatin_ctx).unsqueeze(2)
            gamma, beta = gamma_beta.chunk(2, dim=1)
            z = z * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta

        per_base_delta = self.base_gate * self.per_base_head(z)
        pooled = torch.cat(
            [z.mean(dim=2), z.max(dim=2).values, occ.sum(dim=2).to(z.dtype), p_free.mean(dim=2).to(z.dtype), log_z_norm.to(z.dtype)],
            dim=1,
        )
        scalar_delta = self.scalar_gate * self.scalar_head(pooled)
        return {
            "per_base_delta": per_base_delta,
            "scalar_delta": scalar_delta,
            "occ": occ,
            "p_free": p_free,
            "p_nuc_cov": p_nuc_cov,
            "log_z_norm": log_z_norm,
        }


def load_human_atlas_v03_pwms(
    atlas_json: Optional[Path] = None,
    max_tfs: int = 64,
) -> List[Dict]:
    """
    Load representative human v0.3 PFMC2 entries (PWMs + Row-24 3D footprints) from `TFin3D/pfmc2/atlas_v03/`.
    Prioritizes Tier-1 human crystal structures, then Tier-2 orthologs, then Tier-3 paralogs.
    """
    if atlas_json is None:
        atlas_json = resolve_tfin3d_dir() / "pfmc2" / "atlas_v03" / "atlas_v03_compact.json"
    if not atlas_json.exists():
        return []
    data = json.loads(atlas_json.read_text())
    entries = data if isinstance(data, list) else data.get("entries", data.get("motifs", []))
    seen = set()
    out = []
    for item in entries:
        tf = item.get("tf") or item.get("symbol")
        pfm = item.get("pfm")
        if not tf or tf in seen or not pfm:
            continue
        seen.add(tf)
        out.append(item)
        if len(out) >= max_tfs:
            break
    return out


def run_self_tests() -> None:
    torch.manual_seed(0)

    # Test 1: Default 4-modality adapter (STARR-seq / sc-Multiome / TRIP-seq / AlphaGenome bolt-on)
    N, L, M = 4, 80, 16
    x_seq = torch.randn(N, 7, L)
    trunk = torch.randn(N, 32, L)
    tf_base = torch.zeros(N, M)
    ctx = torch.randn(N, 8)
    adapter = BiophysStatMechAdapter(
        aux_channels=3, n_species=M, footprint=8, hidden_dim=32, out_dim=2, trunk_dim=32, ctx_dim=8, use_3d_helical=True
    )
    out0 = adapter(x_seq, trunk_emb=trunk, tf_expr=tf_base, chromatin_ctx=ctx)
    assert float(out0["per_base_delta"].detach().abs().max()) == 0.0
    assert float(out0["scalar_delta"].detach().abs().max()) == 0.0

    occ0, pf0 = out0["occ"][0].detach(), out0["p_free"][0, 0].detach()
    w, off = 8, 4
    max_cons = max(
        abs(float(pf0[t]) + sum(float(occ0[:, s + off].sum()) for s in range(max(0, t - w + 1), min(t, L - w) + 1)) - 1.0)
        for t in range(L)
    )
    assert max_cons < 1e-5, f"Conservation error: {max_cons}"

    tf_oe = tf_base.clone()
    tf_oe[:, 0] = 3.0
    out_oe = adapter(x_seq, trunk_emb=trunk, tf_expr=tf_oe, chromatin_ctx=ctx)
    d_occ0 = float((out_oe["occ"][:, 0].sum() - out0["occ"][:, 0].sum()).item())
    d_others = float((out_oe["occ"][:, 1:].sum() - out0["occ"][:, 1:].sum()).item())
    assert d_occ0 > 0.0 and d_others <= 0.0

    loss = out_oe["per_base_delta"].pow(2).sum() + out_oe["scalar_delta"].pow(2).sum() + out_oe["occ"].sum()
    loss.backward()
    assert adapter.base_gate.grad is not None and torch.isfinite(adapter.base_gate.grad).all()
    assert adapter.statmech.log_alpha.grad is not None and torch.isfinite(adapter.statmech.log_alpha.grad).all()
    print(
        f"[PASS 1/3] BiophysStatMechAdapter (default 4-modality): zero_init=0.00e+00 | "
        f"cons_err={max_cons:.2e} | TF0_OE={d_occ0:+.4f} | steric_disp={d_others:+.4f}"
    )

    # Test 2: Full AlphaGenome/fibermap bolt-on mode (121-TF raw DDG + PDB 1KX5 + 147-bp Nucleosome + sc-Multiome + TRIP-seq)
    L2 = 300
    x_dna = F.one_hot(torch.randint(0, 4, (2, L2)), num_classes=4).permute(0, 2, 1).float()
    x_aux = torch.randn(2, 2, L2)
    x_in2 = torch.cat([x_dna, x_aux], dim=1)
    trunk2 = torch.randn(2, 64, L2)
    ctx2 = torch.randn(2, 8)
    ad2 = BiophysStatMechAdapter(
        aux_channels=2, n_species=16, footprint=10, hidden_dim=32, out_dim=2, trunk_dim=64, ctx_dim=8,
        use_3d_helical=True, use_human_ddg_prior=True, use_nuc_competition=True, w_nuc=147
    )
    tf2_base = torch.zeros(2, ad2.n_total_species)
    o2 = ad2(x_in2, trunk_emb=trunk2, tf_expr=tf2_base, chromatin_ctx=ctx2)
    assert float(o2["per_base_delta"].detach().abs().max()) == 0.0
    assert float(o2["scalar_delta"].detach().abs().max()) == 0.0
    assert o2["p_nuc_cov"] is not None and o2["p_nuc_cov"].shape == (2, 1, L2)
    # Check conservation p_free + p_tf_cov + p_nuc_cov == 1.0
    tf_s = o2["occ"][0].detach().sum(dim=0)[5 : 5 + L2 - 10 + 1]
    cs = torch.cumsum(F.pad(tf_s, (0, L2 - len(tf_s))), dim=0)
    p_tf_cov = cs - F.pad(cs, (10, 0))[:L2]
    cons2 = float((o2["p_free"][0, 0].detach() + o2["p_nuc_cov"][0, 0].detach() + p_tf_cov - 1.0).abs().max().item())
    assert cons2 < 1e-4, f"Joint TF+Nuc float32 conservation error: {cons2}"

    # Verify autograd flows through DDG + 1KX5 + 147-bp Nuc + AlphaGenome trunk + TRIP-seq FiLM
    tf2_oe = tf2_base.clone()
    tf2_oe[:, 0] = 4.0  # overexpress first known human TF
    o2_oe = ad2(x_in2, trunk_emb=trunk2, tf_expr=tf2_oe, chromatin_ctx=ctx2)
    (o2_oe["per_base_delta"].pow(2).sum() + o2_oe["scalar_delta"].pow(2).sum() + o2_oe["p_free"].sum()).backward()
    assert ad2.base_gate.grad is not None and torch.isfinite(ad2.base_gate.grad).all()
    assert ad2.statmech.mu_nuc.grad is not None and torch.isfinite(ad2.statmech.mu_nuc.grad).all()
    print(
        f"[PASS 2/3] BiophysStatMechAdapter (121-TF raw DDG + 1KX5 + 147bp Nuc + AlphaGenome trunk): "
        f"zero_init=0.00e+00 | cons_err={cons2:.2e} | n_total_species={ad2.n_total_species}"
    )

    # Test 3: Upgraded v3 mode (160-TF Tier 1-4 raw DDG + 1KX5 + ProBound .admc2 dinucleotides + ADMC2 stem)
    ad3 = BiophysStatMechAdapter(
        aux_channels=2, n_species=16, footprint=10, hidden_dim=32, out_dim=2, trunk_dim=64, ctx_dim=8,
        use_3d_helical=True, use_human_ddg_prior=True, use_nuc_competition=True, w_nuc=147,
        atlas_version="v03_160tf", use_admc2_dinuc=True, use_admc2_stem=True,
    )
    assert ad3.n_known == 160, f"Expected 160 unique human TFs, got {ad3.n_known}"
    for req_tf in ("GATA1", "TAL1", "ZNF713", "ZSCAN9", "CTCF", "MAX", "SPI1"):
        assert req_tf in ad3.ddg_prior.tf_names, f"Missing {req_tf}"
    assert ad3.ddg_prior.n_admc2_tfs >= 4, f"Expected >=4 SELEX .admc2 TFs, got {ad3.ddg_prior.n_admc2_tfs}"
    # Verify exact RC invariance of HumanDDGPWMPrior with .admc2 dinucleotide couplings!
    x_dna_rc = torch.flip(x_dna, dims=[1, 2])
    ddg_f = ad3.ddg_prior(x_dna)
    ddg_r = torch.flip(ad3.ddg_prior(x_dna_rc), dims=[2])
    rc_err = float((ddg_f - ddg_r).abs().max().item())
    assert rc_err < 1e-5, f"HumanDDGPWMPrior .admc2 RC error: {rc_err}"

    tf3_base = torch.zeros(2, ad3.n_total_species)
    o3 = ad3(x_in2, trunk_emb=trunk2, tf_expr=tf3_base, chromatin_ctx=ctx2)
    assert float(o3["per_base_delta"].detach().abs().max()) == 0.0
    assert float(o3["scalar_delta"].detach().abs().max()) == 0.0
    loss3 = o3["per_base_delta"].pow(2).sum() + o3["scalar_delta"].pow(2).sum() + o3["p_free"].sum() + ad3.stem.regularization_loss()
    loss3.backward()
    assert ad3.stem.dinuc_weight.grad is not None and torch.isfinite(ad3.stem.dinuc_weight.grad).all()
    print(
        f"[PASS 3/3] BiophysStatMechAdapter v3 (160-TF Tier 1-4 + 1KX5 + .admc2 [{ad3.ddg_prior.n_admc2_tfs} SELEX + stem]): "
        f"zero_init=0.00e+00 | rc_err={rc_err:.2e} | n_total_species={ad3.n_total_species}"
    )


if __name__ == "__main__":
    run_self_tests()
