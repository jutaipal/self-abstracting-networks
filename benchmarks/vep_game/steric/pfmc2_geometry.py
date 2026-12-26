"""3D B-DNA helical geometry, PFMC2 atlas loader, and differentiable steric competitive occupancy.

Loads clean calibrated human PFMC2 v0.2 records from jutaipal/TFin3D (branch
`pfmc2-homology-transfer`) without modifying the TFin3D working tree, maps any motif placement
(m, strand, pos) into a shared global B-DNA cylindrical frame (3.4 A/bp rise, 360/10.5 deg/bp
twist), constructs the translation-invariant 3D steric clash kernel C[m1, s1, m2, s2, dp],
and provides both NumPy and differentiable PyTorch competitive-occupancy solvers.
"""
from __future__ import annotations

import csv
import io
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

B_RISE = 3.4
B_TWIST = 360.0 / 10.5  # 34.285714... deg/bp
B_TWIST_RAD = math.radians(B_TWIST)

# Default DBD steric radius (A) by structural family when per-atom radius is absent in PFMC2.
# Calibrated to typical DNA-binding domain heavy-atom extent (~10-14 A radius => 20-28 A diameter
# between COMs of adjacent same-face binders; opposite-face COMs at r~11-15 A are ~22-30 A apart
# and do not clash at 180 deg).
FAMILY_RADIUS_A: dict[str, float] = {
    'Homeodomain': 9.5,
    'Ets': 10.5,
    'Forkhead': 10.5,
    'HMG': 9.0,
    'Nuclear receptor': 10.5,
    'POU': 10.5,
    'bZIP': 10.0,
    'IRF': 10.5,
    'TBX': 11.0,
    'E2F': 10.0,
    'bHLH': 10.5,
    'C2H2 ZF': 10.0,
}
DEFAULT_RADIUS_A = 10.0


@dataclass(frozen=True)
class Pfmc2Motif:
    tf: str
    motif_id: str
    family: str
    tier_category: str
    evidence_flag: int
    source_path: str
    counts: np.ndarray        # (4, W) float64 A,C,G,T counts
    pwm: np.ndarray           # (4, W) float64 log2 odds (pseudocount=0.5)
    width: int
    ic_bits: float
    pfm_position: float       # 1-based continuous PFM column of protein COM
    phi_deg: float            # azimuth (0-360 deg) relative to motif base 1
    r_A: float                # radial distance from DNA axis (A)
    z_A: float                # axial distance from motif base 1 (A)
    major_base_hb: np.ndarray  # (W,) float64 direct major-groove base H-bond counts (fwd+rev)
    minor_base_hb: np.ndarray  # (W,) float64 direct minor-groove base H-bond counts (fwd+rev)
    radius_A: float           # parametric DBD steric radius (A)


def parse_pfmc2_text(
    text: str,
    tf: str,
    motif_id: str,
    family: str,
    tier_category: str,
    evidence_flag: int,
    source_path: str,
) -> Pfmc2Motif | None:
    lines = [ln.rstrip('\r\n') for ln in text.splitlines() if ln.strip()]
    if len(lines) < 21:
        return None
    counts = np.array([[float(x) for x in lines[r].split('\t')] for r in range(4)], dtype=np.float64)
    width = counts.shape[1]
    p = counts + 0.5
    probs = p / p.sum(axis=0, keepdims=True)
    pwm = np.log2(4.0 * probs)
    ic_bits = float(np.sum(probs * np.log2(np.clip(4.0 * probs, 1e-12, None))))

    # Rows 9-12 (0-indexed 8..11): fwd major base, fwd minor base, rev minor base, rev major base.
    def _parse_hb(row_idx: int) -> np.ndarray:
        toks = lines[row_idx].split('\t')
        out = np.zeros(width, dtype=np.float64)
        for j, tok in enumerate(toks[:width]):
            if tok != 'ND':
                out[j] = float(tok)
        return out

    major_hb = _parse_hb(8) + _parse_hb(11)
    minor_hb = _parse_hb(9) + _parse_hb(10)

    # Row 17 (0-indexed 16): pfm_position, phi_deg, r_A, z_A.
    r17 = lines[16].split('\t')
    if any(tok == 'ND' for tok in r17[:3]):
        return None
    pfm_pos = float(r17[0])
    phi_deg = float(r17[1]) % 360.0
    r_A = float(r17[2])
    z_A = float(r17[3]) if len(r17) > 3 and r17[3] != 'ND' else (pfm_pos - 1.0) * B_RISE
    if not (math.isfinite(pfm_pos) and math.isfinite(phi_deg) and math.isfinite(r_A)):
        return None
    if r_A < 1.0 or r_A > 45.0:
        return None

    radius = FAMILY_RADIUS_A.get(family, DEFAULT_RADIUS_A)
    return Pfmc2Motif(
        tf=tf,
        motif_id=motif_id,
        family=family,
        tier_category=tier_category,
        evidence_flag=evidence_flag,
        source_path=source_path,
        counts=counts,
        pwm=pwm,
        width=width,
        ic_bits=ic_bits,
        pfm_position=pfm_pos,
        phi_deg=phi_deg,
        r_A=r_A,
        z_A=z_A,
        major_base_hb=major_hb,
        minor_base_hb=minor_hb,
        radius_A=radius,
    )


def default_tfin3d_repo() -> Path:
    """Locate sibling TFin3D repository portably across cloud VM and local GPU containers."""
    import os
    env = os.environ.get('TFIN3D_REPO')
    if env:
        return Path(env)
    candidates = [
        Path(__file__).resolve().parents[4] / 'TFin3D',
        Path('/workspace/TFin3D'),
        Path('/home/antigravity/jutaipal/TFin3D'),
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def load_tfin3d_clean_atlas(
    tfin3d_repo: Path | str | None = None,
    git_ref: str = 'origin/pfmc2-homology-transfer',
) -> tuple[list[Pfmc2Motif], str]:
    """Load one clean calibrated PFMC2 record per clean motif from TFin3D git ref."""
    repo = str(default_tfin3d_repo() if tfin3d_repo is None else tfin3d_repo)
    commit_sha = subprocess.check_output(['git', '-C', repo, 'rev-parse', git_ref], text=True).strip()

    def git_show(rel_path: str) -> str:
        return subprocess.check_output(['git', '-C', repo, 'show', f'{git_ref}:{rel_path}'], text=True)

    cov_rows = list(csv.DictReader(io.StringIO(git_show('pfmc2/tiered_atlas/atlas_coverage.tsv')), delimiter='\t'))
    all_files = subprocess.check_output(
        ['git', '-C', repo, 'ls-tree', '-r', '--name-only', git_ref, 'pfmc2/'], text=True
    ).splitlines()

    by_dir: dict[str, list[str]] = {}
    for f in all_files:
        if not f.endswith('.pfmc2'):
            continue
        parent = f.rsplit('/', 1)[0]
        by_dir.setdefault(parent, []).append(f)

    motifs: list[Pfmc2Motif] = []
    for row in cov_rows:
        cat = row['tier_category']
        ev = int(row['evidence_flag']) if row['evidence_flag'].isdigit() else 0
        if cat == 'tier1_human_clean':
            folder = f"pfmc2/catalogue_v4/run/{row['tf']}_{row['motif_id']}"
        elif cat == 'tier2_ortholog_clean':
            folder = f"pfmc2/tiered_atlas/tier2/{row['tf']}_{row['motif_id']}"
        elif cat == 'tier3_paralog_dbd':
            folder = f"pfmc2/tiered_atlas/tier3/{row['tf']}_{row['motif_id']}"
        else:
            continue
        cands = sorted(by_dir.get(folder, []))
        if not cands:
            continue
        # Prefer primary_source PDB if mentioned in filename.
        primary = row.get('primary_source', '').split(':')[-1].split('(')[0]
        ordered = [c for c in cands if primary and primary in c] + [c for c in cands if not (primary and primary in c)]
        parsed = None
        for rel in ordered:
            parsed = parse_pfmc2_text(
                git_show(rel),
                tf=row['tf'],
                motif_id=row['motif_id'],
                family=row['family'],
                tier_category=cat,
                evidence_flag=ev,
                source_path=rel,
            )
            if parsed is not None:
                break
        if parsed is not None:
            motifs.append(parsed)
    return motifs, commit_sha


def global_com_xyz(
    pos0: float,
    strand: int,
    width: int,
    pfm_position: float,
    phi_deg: float,
    r_A: float,
) -> np.ndarray:
    """Map motif placement (0-based pos0, strand 0='+' / 1='-') into global B-DNA 3D coords (A).

    Verified against B-DNA C2 dyad symmetry:
      - Forward (+): z = (pos0 + pfm_position - 1) * B_RISE, phi = pos0 * B_TWIST + phi_deg
      - Reverse (-): z = (pos0 + width - pfm_position) * B_RISE,
                     phi = (pos0 + width - 1) * B_TWIST - phi_deg + 180
    """
    if strand == 0:
        z = (pos0 + pfm_position - 1.0) * B_RISE
        phi = math.radians(pos0 * B_TWIST + phi_deg)
    else:
        z = (pos0 + width - pfm_position) * B_RISE
        phi = math.radians((pos0 + width - 1.0) * B_TWIST - phi_deg + 180.0)
    return np.array([r_A * math.cos(phi), r_A * math.sin(phi), z], dtype=np.float64)


def groove_contacts_clash(m1: Pfmc2Motif, s1: int, m2: Pfmc2Motif, s2: int, dp: int) -> bool:
    """True if m1 at 0 and m2 at dp share direct base H-bonds in the same groove on any base pair."""
    maj1 = m1.major_base_hb if s1 == 0 else m1.major_base_hb[::-1]
    min1 = m1.minor_base_hb if s1 == 0 else m1.minor_base_hb[::-1]
    maj2 = m2.major_base_hb if s2 == 0 else m2.major_base_hb[::-1]
    min2 = m2.minor_base_hb if s2 == 0 else m2.minor_base_hb[::-1]

    lo = max(0, dp)
    hi = min(m1.width, dp + m2.width)
    if lo >= hi:
        return False
    a1 = slice(lo, hi)
    a2 = slice(lo - dp, hi - dp)
    same_major = np.any((maj1[a1] > 0) & (maj2[a2] > 0))
    same_minor = np.any((min1[a1] > 0) & (min2[a2] > 0))
    return bool(same_major or same_minor)


def build_3d_clash_kernel(
    motifs: list[Pfmc2Motif],
    max_dp: int = 14,
    radius_scale: float = 0.85,
    soft_temp_A: float = 1.5,
    use_groove_hb: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build translation-invariant 3D steric clash kernel C and distance tensor D.

    Channels are indexed c = strand * M + motif_idx in [0, 2*M).
    Kernel layout matches PyTorch conv1d weight (2*M, 2*M, 2*max_dp + 1):
      For channel i at position p and channel j at position p + dp (dp in [-max_dp, +max_dp]),
      C[i, j, dp + max_dp] in [0, 1] is the steric clash weight, with C[i, i, max_dp] = 0.
    """
    M = len(motifs)
    K = 2 * max_dp + 1
    C = np.zeros((2 * M, 2 * M, K), dtype=np.float32)
    D = np.full((2 * M, 2 * M, K), 999.0, dtype=np.float32)

    for m1 in range(M):
        for s1 in (0, 1):
            c1 = s1 * M + m1
            xyz1 = global_com_xyz(0.0, s1, motifs[m1].width, motifs[m1].pfm_position,
                                  motifs[m1].phi_deg, motifs[m1].r_A)
            for m2 in range(M):
                d_cut = radius_scale * (motifs[m1].radius_A + motifs[m2].radius_A)
                for s2 in (0, 1):
                    c2 = s2 * M + m2
                    for dp in range(-max_dp, max_dp + 1):
                        if c1 == c2 and dp == 0:
                            D[c1, c2, dp + max_dp] = 0.0
                            C[c1, c2, dp + max_dp] = 0.0
                            continue
                        xyz2 = global_com_xyz(float(dp), s2, motifs[m2].width, motifs[m2].pfm_position,
                                              motifs[m2].phi_deg, motifs[m2].r_A)
                        dist = float(np.linalg.norm(xyz1 - xyz2))
                        D[c1, c2, dp + max_dp] = dist
                        # Smooth logistic transition around steric clash diameter d_cut.
                        logit = (d_cut - dist) / max(soft_temp_A, 1e-4)
                        val = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
                        if val < 0.02:
                            val = 0.0
                        if use_groove_hb and groove_contacts_clash(motifs[m1], s1, motifs[m2], s2, dp):
                            val = max(val, 0.98)
                        C[c1, c2, dp + max_dp] = float(val)
    return C, D


def build_1d_clash_kernel(
    n_motifs: int,
    footprint_half: int = 6,
    max_dp: int = 14,
) -> np.ndarray:
    """Naive 1D steric clash kernel: all channels clash uniformly whenever |dp| <= footprint_half."""
    K = 2 * max_dp + 1
    C = np.zeros((2 * n_motifs, 2 * n_motifs, K), dtype=np.float32)
    lo = max(0, max_dp - footprint_half)
    hi = min(K, max_dp + footprint_half + 1)
    C[:, :, lo:hi] = 1.0
    idx = np.arange(2 * n_motifs)
    C[idx, idx, max_dp] = 0.0
    return C


def build_differentiable_3d_clash_kernel(
    pfm_pos: torch.Tensor,
    phi_rad: torch.Tensor,
    r_A: torch.Tensor,
    radius_A: torch.Tensor,
    width: int,
    max_dp: int = 14,
    soft_temp_A: float = 2.0,
) -> torch.Tensor:
    """Differentiable 3D B-DNA helical clash kernel from 4 scalars per filter (pos, phi, r, R).

    Args:
      pfm_pos:  (M,) continuous 1-based PFM column of COM
      phi_rad:  (M,) azimuth in radians
      r_A:      (M,) radial distance from DNA axis (A), positive
      radius_A: (M,) steric clash radius (A), positive
    Returns:
      C: (2*M, 2*M, 2*max_dp + 1) steric clash weight tensor with zero self-center diagonal.
    """
    M = pfm_pos.shape[0]
    device = pfm_pos.device
    dtype = pfm_pos.dtype
    dps = torch.arange(-max_dp, max_dp + 1, device=device, dtype=dtype)  # (K,)
    K = dps.shape[0]

    # Compute base-0 xyz for both strands (2*M, 3) and shifted xyz for every dp (2*M, K, 3).
    # Forward strand (s=0): z = (dp + pfm_pos - 1)*B_RISE, phi = dp*B_TWIST_RAD + phi_rad
    # Reverse strand (s=1): z = (dp + width - pfm_pos)*B_RISE, phi = (dp + width - 1)*B_TWIST_RAD - phi_rad + pi
    z_f = (dps[None, :] + pfm_pos[:, None] - 1.0) * B_RISE
    ang_f = dps[None, :] * B_TWIST_RAD + phi_rad[:, None]
    x_f = r_A[:, None] * torch.cos(ang_f)
    y_f = r_A[:, None] * torch.sin(ang_f)
    xyz_f = torch.stack([x_f, y_f, z_f], dim=-1)  # (M, K, 3)

    z_r = (dps[None, :] + (width - pfm_pos[:, None])) * B_RISE
    ang_r = (dps[None, :] + (width - 1.0)) * B_TWIST_RAD - phi_rad[:, None] + math.pi
    x_r = r_A[:, None] * torch.cos(ang_r)
    y_r = r_A[:, None] * torch.sin(ang_r)
    xyz_r = torch.stack([x_r, y_r, z_r], dim=-1)  # (M, K, 3)

    xyz_all = torch.cat([xyz_f, xyz_r], dim=0)        # (2M, K, 3)
    xyz_ref = xyz_all[:, max_dp, :]                   # (2M, 3) at dp=0
    diff = xyz_ref[:, None, None, :] - xyz_all[None, :, :, :]  # (2M, 2M, K, 3)
    dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-6)        # (2M, 2M, K)

    rad_all = torch.cat([radius_A, radius_A], dim=0)  # (2M,)
    d_cut = rad_all[:, None, None] + rad_all[None, :, None]
    C = torch.sigmoid((d_cut - dist) / soft_temp_A)
    # Zero out exact self-position (i == j, dp == 0).
    eye = torch.eye(2 * M, device=device, dtype=dtype)
    mask = torch.ones((2 * M, 2 * M, K), device=device, dtype=dtype)
    mask[:, :, max_dp] = 1.0 - eye
    return C * mask


def competitive_occupancy_torch(
    energy: torch.Tensor,
    clash_kernel: torch.Tensor,
    n_iters: int = 4,
    damping: float = 0.5,
    clash_scale: float = 1.0,
) -> torch.Tensor:
    """Differentiable competitive steric occupancy solver via exact clique-Langmuir fixed point.

    For energy E in R^{B x 2M x P} (log Boltzmann weight log(a)) and clash kernel C in
    R^{2M x 2M x (2*max_dp+1)} with C[i, i, max_dp] = 0:
      - Exact on every disjoint clique: p_i = sigma(E_i) * (1 - sum_{j != i} C_ij p_j)
        has fixed point p_i = a_i / (1 + sum_{k in clique} a_k).
      - On chains / overlapping 3D graphs, strong sites suppress weak flanking neighbors
        and free non-clashing downstream sites in a few damped conv1d steps.
    """
    e_clamped = energy.clamp(-12.0, 12.0)
    sig = torch.sigmoid(e_clamped)
    if clash_scale <= 0.0:
        return sig
    pad = clash_kernel.shape[-1] // 2
    a = torch.exp(e_clamped)
    comp0 = clash_scale * F.conv1d(a, clash_kernel, padding=pad)
    p = a / (1.0 + a + comp0)
    for _ in range(n_iters):
        blocked = clash_scale * F.conv1d(p, clash_kernel, padding=pad)
        free = torch.clamp(1.0 - blocked, min=0.0, max=1.0)
        p_next = sig * free
        p = (1.0 - damping) * p + damping * p_next
    return p


def competitive_occupancy_1d_fast(
    energy: torch.Tensor,
    footprint_half: int = 6,
    n_iters: int = 4,
    damping: float = 0.5,
    clash_scale: float = 1.0,
) -> torch.Tensor:
    """Exact O(M) equivalent of competitive_occupancy_torch for uniform 1D footprint |dp| <= footprint_half."""
    e_clamped = energy.clamp(-12.0, 12.0)
    sig = torch.sigmoid(e_clamped)
    if clash_scale <= 0.0:
        return sig
    k = 2 * footprint_half + 1
    ones = torch.ones((1, 1, k), device=energy.device, dtype=energy.dtype)
    a = torch.exp(e_clamped)
    tot_a = F.conv1d(a.sum(dim=1, keepdim=True), ones, padding=footprint_half)
    comp0 = clash_scale * (tot_a - a).clamp(min=0.0)
    p = a / (1.0 + a + comp0)
    for _ in range(n_iters):
        tot_p = F.conv1d(p.sum(dim=1, keepdim=True), ones, padding=footprint_half)
        blocked = clash_scale * (tot_p - p).clamp(min=0.0)
        free = torch.clamp(1.0 - blocked, min=0.0, max=1.0)
        p_next = sig * free
        p = (1.0 - damping) * p + damping * p_next
    return p


def pad_pfm_to_width(pwm: np.ndarray, target_w: int) -> tuple[np.ndarray, int]:
    """Center-pad (or center-crop if wider) a (4, W) PWM to target_w; returns (padded_pwm, left_pad)."""
    w = pwm.shape[1]
    if w == target_w:
        return pwm.copy(), 0
    if w < target_w:
        left = (target_w - w) // 2
        out = np.zeros((4, target_w), dtype=np.float64)
        out[:, left:left + w] = pwm
        return out, left
    # Center-crop keeping highest-IC window of length target_w.
    ic = np.abs(pwm).sum(axis=0)
    best_s = max(range(w - target_w + 1), key=lambda s: float(ic[s:s + target_w].sum()))
    return pwm[:, best_s:best_s + target_w].copy(), -best_s
