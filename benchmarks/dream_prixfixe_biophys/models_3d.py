"""
3D B-DNA Helical & Real Yeast PFMC2 (v0.3) Upgrades on top of PrixFixeLegNetStatMechV2.

Three clean, apples-to-apples architectures:
  1. `PrixFixeLegNetStatMechV21` (Clean 1D pruned baseline):
     Removes the redundant `pos_lse_pool` discovered in the 7-way ablation, keeping
     `StrandEquivariantStem` + exact O(L) `ThermodynamicStericLayer` + `bio_channels_2d`
     + `bio_skip_20d` + directional `binned avg_pool + global max_pool`.
  2. `PrixFixeLegNet3DDeNovo`:
     Adds a differentiable de novo 3D B-DNA cylindrical `Helical3DStericLayer`:
     each learned motif species m has learnable cylindrical coordinates
     (phi_m, half_span_m, z_half_m, r_m) on B-DNA (10.5 bp/turn = 2*pi/10.5 rad/bp).
     Computes differentiable 3D same-face steric clash pressure (allowing opposite-face
     co-binding at close spacing!) and 3D sterically compatible helical-phase co-binding.
  3. `YeastPFMC2PriorExtractor` + `PrixFixeLegNet3DYeastPFMC2`:
     Loads the real *S. cerevisiae* v0.3 `.pfmc2` files extracted by `TFin3D`
     (`pfmc2/yeast_atlas/`), scans their real JASPAR PWMs across both strands while
     preserving 5'->3' TSS coordinates, and computes exact 3D dual-shell B-DNA
     cylindrical steric clash & sterically compatible co-binding tracks directly
     from each TF's experimental PDB/cryo-EM Row 24 footprint (`body_pos_min/max`,
     `phi_start`, `phi_span`, `r_min_A`, `r_max_A`).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import LegNetBlock
from models_v2 import StrandEquivariantStem, ThermodynamicStericLayer

TWO_PI = 2.0 * math.pi
BDNA_TWIST_RAD = TWO_PI / 10.5  # 34.2857 deg per bp
BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}


# ---------------------------------------------------------------------------
# 1. Real S. cerevisiae 3D PFMC2 (v0.3) Reader & 3D Helical Occupancy Extractor
# ---------------------------------------------------------------------------

@dataclass
class YeastPFMC2Entry:
    tf: str
    motif_id: str
    pdb: str
    pwm: np.ndarray          # [4, W] log-odds PWM (bits)
    width: int
    body_min: float          # relative to motif center (bp)
    body_max: float          # relative to motif center (bp)
    phi_center_rad: float    # azimuthal center (radians)
    phi_half_rad: float      # azimuthal half-span (radians)
    r_min_A: float
    r_max_A: float


def load_yeast_pfmc2_atlas(atlas_dir: Path) -> List[YeastPFMC2Entry]:
    """Load all verified *S. cerevisiae* v0.3 `.pfmc2` files from `yeast_atlas_manifest.tsv`."""
    manifest = atlas_dir / "yeast_atlas_manifest.tsv"
    if not manifest.exists():
        return []
    entries: List[YeastPFMC2Entry] = []
    with manifest.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            p = atlas_dir / row["pfmc2_file"]
            if not p.exists():
                continue
            lines = [ln.rstrip("\n").split("\t") for ln in p.read_text().splitlines() if ln.strip()]
            if len(lines) < 24:
                continue
            pfm = np.array([[float(x) for x in lines[b]] for b in range(4)], dtype=np.float64)
            col_sum = pfm.sum(axis=0, keepdims=True)
            probs = (pfm + 0.25) / (col_sum + 1.0)
            pwm = np.log2(probs / 0.25).astype(np.float32)  # [4, W]
            W = pwm.shape[1]
            center = 0.5 * (W + 1.0)

            bmin = float(row["body_pos_min"]) - center
            bmax = float(row["body_pos_max"]) - center
            phi_start_deg = float(row["phi_start"])
            phi_span_deg = float(row["phi_span"])
            phi_center_rad = math.radians((phi_start_deg + 0.5 * phi_span_deg) % 360.0)
            phi_half_rad = math.radians(min(180.0, max(10.0, 0.5 * phi_span_deg)))
            r_min = float(row["r_min_A"])
            r_max = float(row["r_max_A"])

            entries.append(
                YeastPFMC2Entry(
                    tf=row["tf"],
                    motif_id=row["motif_id"],
                    pdb=row["pdb"],
                    pwm=pwm,
                    width=W,
                    body_min=bmin,
                    body_max=bmax,
                    phi_center_rad=phi_center_rad,
                    phi_half_rad=phi_half_rad,
                    r_min_A=r_min,
                    r_max_A=r_max,
                )
            )
    return entries


def build_pfmc2_3d_clash_kernel(entries: List[YeastPFMC2Entry], max_delta: int = 12) -> np.ndarray:
    """
    Precompute exact 3D B-DNA cylindrical steric clash matrix K[m1, m2, delta + max_delta] in [0, 1]
    from real experimental PDB/cryo-EM Row 24 dual-shell footprints:
      - Axial overlap: [body_min_1, body_max_1] intersects [body_min_2 + delta, body_max_2 + delta]
      - Radial shell overlap: [r_min_1, r_max_1] intersects [r_min_2, r_max_2]
      - Azimuthal wedge overlap after B-DNA 10.5-bp helical rotation:
            dphi = wrap(phi_2 + (2*pi/10.5)*delta - phi_1)
            |dphi| < phi_half_1 + phi_half_2
    """
    M = len(entries)
    K = np.zeros((M, M, 2 * max_delta + 1), dtype=np.float32)
    for i, e1 in enumerate(entries):
        for j, e2 in enumerate(entries):
            # Radial shell overlap
            r_ov = min(e1.r_max_A, e2.r_max_A) - max(e1.r_min_A, e2.r_min_A)
            if r_ov <= 0.0:
                continue
            for d_idx, delta in enumerate(range(-max_delta, max_delta + 1)):
                if i == j and delta == 0:
                    continue
                # Axial body overlap (bp)
                z_ov = min(e1.body_max, e2.body_max + delta) - max(e1.body_min, e2.body_min + delta)
                if z_ov <= 0.0:
                    continue
                # Azimuthal wedge overlap under 10.5-bp B-DNA helical twist
                dphi = (e2.phi_center_rad + BDNA_TWIST_RAD * delta - e1.phi_center_rad + math.pi) % TWO_PI - math.pi
                ang_ov = (e1.phi_half_rad + e2.phi_half_rad) - abs(dphi)
                if ang_ov <= 0.0:
                    continue
                # Smooth clash intensity in (0, 1] proportional to axial & angular overlap
                z_frac = min(1.0, z_ov / 3.0)
                a_frac = min(1.0, ang_ov / (math.pi / 4.0))
                K[i, j, d_idx] = float(z_frac * a_frac)
    return K


def compute_yeast_pfmc2_3d_tracks(
    dna_list: List[str],
    entries: List[YeastPFMC2Entry],
    clash_kernel: np.ndarray,
    max_delta: int = 12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    For a list of equal-length 80-bp yeast promoters, compute using real PDB/cryo-EM `.pfmc2`
    footprints:
      - `tracks`: [N, 4, L] per-base 3D physics channels:
          0: total real-TF Boltzmann occupancy (sum_m p_m(t))
          1: 3D steric-clash-adjusted occupancy (sum_m p_m(t) * exp(-clash_m(t)))
          2: 3D steric-clash density (sum_m p_m(t) * clash_m(t))
          3: 3D sterically-compatible close co-binding density (pairs within +-12 bp with K==0)
      - `summary`: [N, M + 3] global features (per-TF logsumexp occupancy + total clash + total 3D co-bind + max occ)
    """
    N = len(dna_list)
    L = len(dna_list[0])
    M = len(entries)
    if M == 0:
        return torch.zeros((N, 4, L), dtype=torch.float32), torch.zeros((N, 3), dtype=torch.float32)

    # One-hot encode [N, 4, L]
    oh = np.zeros((N, 4, L), dtype=np.float32)
    for i, seq in enumerate(dna_list):
        for j, ch in enumerate(seq):
            idx = BASE_TO_IDX.get(ch, -1)
            if idx >= 0:
                oh[i, idx, j] = 1.0
    oh_t = torch.from_numpy(oh)

    # Scan each real yeast PWM on both strands (preserving 5'->3' TSS coordinate)
    occ_list = []
    lse_list = []
    for e in entries:
        w_fwd = torch.from_numpy(e.pwm).unsqueeze(0)  # [1, 4, W]
        w_rc = torch.flip(w_fwd, dims=[1, 2])
        pad_l = (e.width - 1) // 2
        pad_r = e.width - 1 - pad_l
        x_pad = F.pad(oh_t, (pad_l, pad_r))
        s_fwd = F.conv1d(x_pad, w_fwd)  # [N, 1, L]
        s_rc = F.conv1d(x_pad, w_rc)
        # Strand-invariant log-odds (bits) calibrated relative to max motif IC
        max_ic = float(np.maximum(e.pwm.max(axis=0), 0.0).sum()) + 1e-6
        score = torch.maximum(s_fwd, s_rc)  # [N, 1, L]
        # Convert to biophysical binding probability proxy centered at 65% of max IC
        logit = (score - 0.65 * max_ic) * 1.2
        p_m = torch.sigmoid(logit)  # [N, 1, L]
        occ_list.append(p_m)
        lse_list.append(torch.logsumexp(logit, dim=2))  # [N, 1]

    occ = torch.cat(occ_list, dim=1)       # [N, M, L]
    lse_tf = torch.cat(lse_list, dim=1)    # [N, M]

    # Exact 3D steric clash pressure via Conv1d with precomputed Row-24 cylindrical kernel
    k_clash = torch.from_numpy(clash_kernel)  # [M, M, 2*max_delta+1]
    clash_pressure = F.conv1d(occ, k_clash, padding=max_delta)  # [N, M, L]

    # Sterically compatible close co-binding kernel: within +-12 bp AND K_clash == 0 (opposite helical face / non-overlapping!)
    k_compat = torch.ones_like(k_clash)
    k_compat[:, :, max_delta] = 0.0  # exclude exact self-overlap
    k_compat = k_compat * (k_clash < 0.05).float()
    compat_pressure = F.conv1d(occ, k_compat, padding=max_delta)  # [N, M, L]

    occ_tot = occ.sum(dim=1, keepdim=True)                                     # [N, 1, L]
    occ_3d_adj = (occ * torch.exp(-1.5 * clash_pressure)).sum(dim=1, keepdim=True)
    clash_dens = (occ * clash_pressure).sum(dim=1, keepdim=True)
    cobind_3d = (occ * compat_pressure).sum(dim=1, keepdim=True) / max(1.0, float(M))

    tracks = torch.cat([occ_tot, occ_3d_adj, clash_dens, cobind_3d], dim=1)    # [N, 4, L]
    summary = torch.cat(
        [
            lse_tf,
            clash_dens.mean(dim=2),
            cobind_3d.mean(dim=2),
            occ_tot.max(dim=2).values,
        ],
        dim=1,
    )  # [N, M + 3]
    return tracks, summary


# ---------------------------------------------------------------------------
# 2. Differentiable De Novo 3D B-DNA Helical Steric & Co-Binding Layer
# ---------------------------------------------------------------------------

class Helical3DStericLayer(nn.Module):
    """
    Differentiable de novo 3D B-DNA cylindrical `PFMC2` interaction layer.

    Each of the M learned motif channels gets 4 learnable 3D cylindrical geometry parameters:
      - phi_m      in (-pi, pi): azimuthal angle around the B-DNA helix
      - half_span  in (15 deg, 120 deg): azimuthal steric wedge half-width
      - z_half     in (1.5 bp, 6.0 bp): axial steric body half-width
      - r_shell    in (0, 1): radial shell coordinate (major-groove vs outer-body)

    For every pair (m1, m2) and axial offset delta in [-max_delta, +max_delta]:
      dphi = wrap(phi_m2 - phi_m1 + (2*pi/10.5) * delta)
      clash_3d(m1, m2, delta)  = soft_axial_overlap * soft_azimuthal_overlap * soft_radial_overlap
      cobind_3d(m1, m2, delta) = proximity(delta) * (1 - clash_3d) * (0.5 + 0.5 * cos(dphi))

    Only 4*M + 2 physics parameters (for M=24: just 98 parameters!) generating a full
    [M, M, 2*max_delta+1] 3D helical interaction kernel constrained strictly by B-DNA geometry.
    """

    def __init__(self, n_species: int = 24, max_delta: int = 10):
        super().__init__()
        self.n_species = n_species
        self.max_delta = max_delta
        # Spread initial azimuthal angles around the helix so species start covering all faces
        init_phi = torch.linspace(-math.pi, math.pi, n_species + 1)[:-1]
        self.phi = nn.Parameter(init_phi)
        self.raw_span = nn.Parameter(torch.zeros(n_species))     # sigmoid -> ~60 deg
        self.raw_zhalf = nn.Parameter(torch.zeros(n_species))    # sigmoid -> ~3.75 bp
        self.raw_r = nn.Parameter(torch.zeros(n_species))        # sigmoid -> ~0.5
        self.log_clash_strength = nn.Parameter(torch.zeros(1))
        self.register_buffer("deltas", torch.arange(-max_delta, max_delta + 1, dtype=torch.float32))

    def build_3d_kernels(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (K_clash, K_cobind), each [M, M, 2*max_delta+1]."""
        M = self.n_species
        deltas = self.deltas  # [D]
        D = deltas.shape[0]
        half_span = 0.25 + 1.85 * torch.sigmoid(self.raw_span)   # [0.25, 2.10] rad (~14..120 deg)
        z_half = 1.5 + 4.5 * torch.sigmoid(self.raw_zhalf)       # [1.5, 6.0] bp
        r_shell = torch.sigmoid(self.raw_r)                      # [0, 1]

        # Pairwise broadcast: [M, M, D]
        abs_d = deltas.abs()[None, None, :]                      # [1, 1, D]
        z_sum = z_half[:, None, None] + z_half[None, :, None]    # [M, M, 1]
        axial_ov = torch.sigmoid(2.0 * (z_sum - abs_d))

        # 10.5-bp B-DNA helical twist angle difference
        dphi_raw = self.phi[None, :, None] - self.phi[:, None, None] + BDNA_TWIST_RAD * deltas[None, None, :]
        # Smooth wrapped cosine distance: cos(dphi) == 1 when same face, -1 when opposite face
        cos_dphi = torch.cos(dphi_raw)
        span_sum = (half_span[:, None, None] + half_span[None, :, None]).clamp(max=math.pi)
        ang_ov = torch.sigmoid(3.5 * (cos_dphi - torch.cos(span_sum)))

        r_dist = (r_shell[:, None, None] - r_shell[None, :, None]).abs()
        radial_ov = torch.sigmoid(4.0 * (0.45 - r_dist))

        k_clash = axial_ov * ang_ov * radial_ov
        # Zero out exact self-interaction at delta == 0
        eye = torch.eye(M, device=deltas.device, dtype=deltas.dtype)
        zero_mask = torch.ones((M, M, D), device=deltas.device, dtype=deltas.dtype)
        zero_mask[:, :, self.max_delta] = 1.0 - eye
        k_clash = k_clash * zero_mask

        # Close-range sterically compatible 3D co-binding (helical-phase modulated)
        prox = torch.exp(-0.5 * (abs_d / 5.0) ** 2) * zero_mask
        k_cobind = prox * (1.0 - k_clash) * (0.5 + 0.5 * cos_dphi)
        return k_clash, k_cobind

    def forward(self, occ: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        occ: [N, M, L] competitive motif occupancies from `ThermodynamicStericLayer`
        Returns:
          occ_3d_adj: [N, M, L]  3D helical-steric-modulated occupancies
          clash_map:  [N, 1, L]  total 3D same-face clash density
          cobind_map: [N, 1, L]  total 3D sterically-compatible helical co-binding density
        """
        k_clash, k_cobind = self.build_3d_kernels()
        clash_p = F.conv1d(occ, k_clash, padding=self.max_delta)    # [N, M, L]
        cobind_p = F.conv1d(occ, k_cobind, padding=self.max_delta)  # [N, M, L]

        gamma = torch.exp(self.log_clash_strength).clamp(0.1, 5.0)
        occ_3d_adj = occ * torch.exp(-gamma * clash_p)
        clash_map = (occ * clash_p).sum(dim=1, keepdim=True)
        cobind_map = (occ * cobind_p).sum(dim=1, keepdim=True) / float(self.n_species)
        return occ_3d_adj, clash_map, cobind_map


# ---------------------------------------------------------------------------
# 3. Unified V2.1 / 3D De Novo / Real Yeast PFMC2 Architectures
# ---------------------------------------------------------------------------

class PrixFixeLegNetStatMechV21(nn.Module):
    """
    Pruned Clean 1D StatMech V2.1 (removes redundant pos-LSE pooling, keeps directional
    avg_pool + max_pool, StrandEquivariantStem, exact O(L) ThermodynamicStericLayer,
    per-base polyAT/GC channels, and 20-dim bio skip).
    Optionally enables:
      - `use_3d_denovo=True`: differentiable de novo 3D B-DNA `Helical3DStericLayer`
      - `pfmc2_summary_dim > 0`: real *S. cerevisiae* 3D `.pfmc2` tracks (4 ch) + summary
    """

    def __init__(
        self,
        bio_dim: int = 20,
        channels: int = 48,
        n_blocks: int = 2,
        kernel_size: int = 7,
        n_bins: int = 4,
        n_statmech_species: int = 24,
        footprint: int = 8,
        use_3d_denovo: bool = False,
        pfmc2_track_dim: int = 0,
        pfmc2_summary_dim: int = 0,
    ):
        super().__init__()
        self.n_bins = n_bins
        self.use_3d_denovo = use_3d_denovo
        self.pfmc2_track_dim = pfmc2_track_dim
        self.pfmc2_summary_dim = pfmc2_summary_dim

        self.stem = StrandEquivariantStem(
            n_motifs=n_statmech_species,
            aux_channels=3 + pfmc2_track_dim,
            out_channels=channels,
            kernel_size=9,
        )
        self.statmech = ThermodynamicStericLayer(n_species=n_statmech_species, footprint=footprint)

        occ_in = n_statmech_species + 1
        if use_3d_denovo:
            self.helical_3d = Helical3DStericLayer(n_species=n_statmech_species, max_delta=10)
            occ_in += n_statmech_species + 2  # occ_3d_adj + clash_map + cobind_map

        self.occ_proj = nn.Sequential(
            nn.Conv1d(occ_in, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([LegNetBlock(channels, kernel_size=kernel_size) for _ in range(n_blocks)])

        head_in = channels * (n_bins + 1) + n_statmech_species + 2 + bio_dim + pfmc2_summary_dim
        if use_3d_denovo:
            head_in += 2  # mean clash_map + mean cobind_map
        self.head_norm = nn.LayerNorm(head_in)
        self.head = nn.Sequential(
            nn.Linear(head_in, channels),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(channels, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        x_bio: torch.Tensor,
        pfmc2_tracks: torch.Tensor | None = None,
        pfmc2_summary: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_in = torch.cat([x, pfmc2_tracks], dim=1) if (self.pfmc2_track_dim > 0 and pfmc2_tracks is not None) else x
        h, s_inv = self.stem(x_in)
        occ, p_free, log_z_norm = self.statmech(s_inv)

        occ_feats = [occ, p_free]
        extra_global = [occ.sum(dim=2), p_free.mean(dim=2), log_z_norm]
        if self.use_3d_denovo:
            occ_3d, clash_map, cobind_map = self.helical_3d(occ)
            occ_feats.extend([occ_3d, clash_map, cobind_map])
            extra_global.extend([clash_map.mean(dim=2), cobind_map.mean(dim=2)])

        h = h + self.occ_proj(torch.cat(occ_feats, dim=1))
        for blk in self.blocks:
            h = blk(h)

        binned = F.adaptive_avg_pool1d(h, self.n_bins).flatten(1)
        gmax = h.max(dim=2).values
        parts = [binned, gmax] + extra_global + [x_bio]
        if self.pfmc2_summary_dim > 0 and pfmc2_summary is not None:
            parts.append(pfmc2_summary)
        return self.head(self.head_norm(torch.cat(parts, dim=1))).squeeze(-1)
