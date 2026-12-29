"""VisionaryCaller v2: Human-Calibrated Automated 0–100% Visionarity Scorer.

Scores ANY RGB image on 6 orthogonal, interpretable Zero-NN mathematical axes discovered
across Stages 7–16 and calibrated directly against Stage 16 blind human dilettante ratings:
  1. `ur_knn5` (Compositional OOD Novelty): 600-D `Ur-Autoseed` graph distance from natural
     photos — separates safe/derivative clichés from genuinely novel spatial compositions.
  2. `ur_taboo` (Taboo Relational Tension): Excess occupancy of statistically depleted spatial
     dyads (Z < -2.5 under permuted_labels null) — rewards coherent rule-breaking constellations
     including subtle topological / dimensional spikes (e.g., V14's two-stemmed apple!).
  3. `fg_tension` (Figure-Ground Hierarchy): Spatial heterogeneity of local gradient activity —
     kills flat wallpaper and uniform chaos; rewards quiet voids + crisp focal drama.
  4. `sharpness_gate` (v2 Human Fix for V16 Blurry Fog): Hard minimum edge-sharpness floor
     (`sharp95`) so soft, blurry low-contrast fog can never sneak through via `clutter = 0`.
  5. `iso_clutter` (v2 Human Fix for V19 Engraving/Woodcut): Splits *isotropic messy clutter*
     from *coherent oriented linework* using local structure-tensor anisotropy (`orient_coh`),
     preserving fine intaglio/etching craft while still killing Rube-Goldberg noise & chaos!
  6. `chroma_discipline` (Anti-Slop Chromatic Restraint): Generic AI slop & broken chroma leaks
     suffer hyper-saturated neon HSV clipping (`S > 0.78`); disciplined museum works balance
     deep tonal anchors with restrained pigment chroma.

Outputs calibrated `visionarity_pct` in [0, 100] and discrete call (`VISIONARY`, `FAILED_BUD`,
`SLOP_OR_DERIVATIVE`) with full axis breakdown.
"""
from __future__ import annotations

import math
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


class VisionaryCaller:
    """Zero-NN mathematical Visionarity Caller v2 (0–100%) calibrated on 600-D Ur-Autoseed space."""

    def __init__(self, ur_op, ur_cfg, obs_z_t: torch.Tensor, device: str = "cuda"):
        self.ur_op = ur_op
        self.ur_cfg = ur_cfg
        self.obs_z_t = obs_z_t.to(device)
        self.device = device
        self.taboo_mask = (ur_cfg["z_rel"] < -2.5).float().to(device)

    @torch.no_grad()
    def call(self, pil_im: Image.Image) -> dict:
        im128 = np.asarray(
            pil_im.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS),
            dtype=np.float32,
        ) / 255.0

        # 1. 600-D Ur-Autoseed Compositional OOD & Taboo Relational Tension
        xb = torch.from_numpy(im128).permute(2, 0, 1)[None].to(self.device)
        dy, _, _ = self.ur_op.encode_dyads(xb, self.ur_cfg)
        ez = (dy[0] - self.ur_cfg["mu_rel"]) / self.ur_cfg["sd_rel"]
        dists = torch.norm(self.obs_z_t - ez[None, :], dim=1) / math.sqrt(ez.numel())
        ur_knn5 = float(torch.topk(dists, k=5, largest=False).values.mean().item())
        ur_taboo = float((ez * self.taboo_mask).sum().item() / (self.taboo_mask.sum().item() + 1e-6))

        # 2. Figure-Ground Tension, Sharpness & Structure-Tensor Orientation Coherence (v2!)
        lum = 0.299 * im128[:, :, 0] + 0.587 * im128[:, :, 1] + 0.114 * im128[:, :, 2]
        gy, gx = np.gradient(lum)
        gmag = np.sqrt(gx * gx + gy * gy + 1e-8)
        g_t = torch.from_numpy(gmag)[None, None]
        loc = F.avg_pool2d(g_t, 16, stride=8)
        fg_tension = float((loc.std() / (loc.mean() + 1e-5)).item())
        clutter_frac = float(np.mean(gmag > 0.075))
        sharp95 = float(np.quantile(gmag, 0.95))

        # Local structure tensor J = [[Jxx, Jxy], [Jxy, Jyy]] smoothed over 7x7 window
        # Coherence C = ((Jxx - Jyy)^2 + 4*Jxy^2)^0.5 / (Jxx + Jyy + eps) in [0, 1]
        # High C = deliberate oriented strokes / woodcut hatching / clean contours;
        # Low C = isotropic noise / Rube-Goldberg chaotic clutter!
        gx_t = torch.from_numpy(gx.astype(np.float32))[None, None]
        gy_t = torch.from_numpy(gy.astype(np.float32))[None, None]
        jxx = F.avg_pool2d(gx_t * gx_t, 7, stride=1, padding=3)
        jyy = F.avg_pool2d(gy_t * gy_t, 7, stride=1, padding=3)
        jxy = F.avg_pool2d(gx_t * gy_t, 7, stride=1, padding=3)
        trace = jxx + jyy + 1e-8
        diff_sq = (jxx - jyy) ** 2 + 4.0 * (jxy ** 2)
        coh_map = (torch.sqrt(diff_sq + 1e-12) / trace)[0, 0].numpy()
        # Energy-weighted orientation coherence across active edge pixels
        w_edge = np.maximum(gmag - 0.03, 0.0)
        if w_edge.sum() > 1e-5:
            orient_coh = float(np.sum(coh_map * w_edge) / np.sum(w_edge))
        else:
            orient_coh = 0.0
        # Isotropic clutter discounts coherent woodcut/engraving hatching!
        iso_clutter = float(clutter_frac * (1.0 - 0.65 * orient_coh))

        # 3. Natural 1/f Spectral Physics
        F2 = np.abs(np.fft.fftshift(np.fft.fft2(lum - lum.mean()))) ** 2
        yy, xx = np.ogrid[:128, :128]
        rad = np.sqrt((yy - 64) ** 2 + (xx - 64) ** 2)
        rs, ps = [], []
        for r in range(2, 46):
            m = (rad >= r - 0.5) & (rad < r + 0.5)
            if m.any():
                rs.append(math.log(r))
                ps.append(math.log(float(F2[m].mean()) + 1e-12))
        slope_1f = -float(np.polyfit(rs, ps, 1)[0])
        nat_1f = float(math.exp(-0.5 * ((slope_1f - 2.30) / 0.90) ** 2))

        # 4. Anti-Slop Chromatic Restraint (penalizes garish neon AI-slop hyper-saturation!)
        cmax = np.max(im128, axis=2)
        cmin = np.min(im128, axis=2)
        sat = (cmax - cmin) / (cmax + 1e-5)
        neon_slop_frac = float(np.mean((sat > 0.78) & (cmax > 0.45)))
        chroma_disc = float(np.clip(1.0 - 2.2 * max(0.0, neon_slop_frac - 0.10), 0.0, 1.0))

        # 5. Calibrated Sub-Scores -> 0–100% Visionarity Score (v2!)
        s_ood = float(1.0 - math.exp(-max(0.0, ur_knn5 - 0.42) / 0.65))
        s_taboo = float(np.clip((ur_taboo + 0.60) / 2.50, 0.0, 1.0))
        s_fg = float(np.clip(fg_tension / 0.88, 0.0, 1.0))
        s_sharp = float(np.clip(sharp95 / 0.15, 0.0, 1.0))
        s_clean = float(np.clip(1.0 - 2.6 * max(0.0, iso_clutter - 0.14), 0.0, 1.0))
        s_coh = float(np.clip((orient_coh - 0.25) / 0.55, 0.0, 1.0))

        # Hard v2 Sharpness Gate (kills blurry fog like V16 even when clutter=0 & UrKNN high!)
        if sharp95 < 0.060:
            sharp_gate = float(np.clip((sharp95 / 0.060) ** 1.6, 0.12, 1.0))
        else:
            sharp_gate = 1.0

        # Penalty for extreme flat blur or white-noise spectral inversion
        # Note: allow fine engraving slope down to 0.95 when orient_coh >= 0.45!
        slope_min = 0.92 if orient_coh >= 0.45 else 1.15
        phys_ok = 1.0 if (slope_min <= slope_1f <= 3.75 and lum.std() >= 0.10) else 0.40

        raw = phys_ok * sharp_gate * (
            0.25 * s_ood
            + 0.18 * s_taboo
            + 0.19 * s_fg
            + 0.14 * (0.45 * nat_1f + 0.35 * s_sharp + 0.20 * s_coh)
            + 0.14 * s_clean
            + 0.10 * chroma_disc
        )
        # Smooth logistic stretch onto 3%..97% intuitive scale
        pct = float(np.clip(100.0 * (1.0 / (1.0 + math.exp(-5.8 * (raw - 0.47)))), 3.0, 97.0))

        if pct >= 62.0:
            verdict = "VISIONARY"
        elif pct >= 38.0:
            verdict = "FAILED_BUD"
        else:
            verdict = "SLOP_OR_DERIVATIVE"

        return dict(
            visionarity_pct=round(pct, 1),
            verdict=verdict,
            raw_score=round(raw, 4),
            ur_knn5=round(ur_knn5, 3),
            ur_taboo=round(ur_taboo, 3),
            fg_tension=round(fg_tension, 3),
            sharp95=round(sharp95, 3),
            orient_coh=round(orient_coh, 3),
            clutter=round(clutter_frac, 3),
            iso_clutter=round(iso_clutter, 3),
            slope_1f=round(slope_1f, 2),
            neon_slop_frac=round(neon_slop_frac, 3),
            chroma_discipline=round(chroma_disc, 3),
        )
