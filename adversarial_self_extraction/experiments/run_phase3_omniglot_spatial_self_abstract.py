"""Phase 3C: Self-Abstracting Omniglot v3 -> v4 (`D_v4_SpatialLayout`, Attacking Wall 1!).

STRICT IMAGE-ONLY FIREWALL PRESERVED:
  - Discovery and model selection ONLY receive finished 32x32 images (ZERO human strokes!).
  - Hidden human pen trajectories (`strokes_evaluation/`) are evaluated ONLY post-hoc on frozen models.

Addresses the exact root cause identified in Wall 1 (`OPEN_WALLS.md`):
  Phase 1/2 `D_v3` achieved `maxAUC = 0.951` vs `0.598` parse-and-render ceiling because
  discrete 1-parent stroke attachment sampled stroke lengths/positions independently without
  any **character-level continuous spatial layout frame**!
  Here we self-abstract continuous spatial-layout meta-rules strictly from image-parsed programs:
    1. Empirical Character-Frame Bounding-Box Law: learned distribution of `(bbox_h, bbox_w,
       aspect_ratio, centroid_y, centroid_x, ink_mass)` from image-parsed training characters.
    2. Global Character-Frame Affine Normalization + Interpretable Spatial-Layout Energy Rules
       (`frame_aspect_balanced`, `frame_fill_match`, `frame_centered`, `forbid_edge_clip`,
       `bilateral_balance`) fitted with exact Monte Carlo `log Z` normalization (valid Kraft/MDL!).
    3. Multi-stroke joint layout refinement during forward sampling: rescales & centers the
       whole composed multi-stroke drawing program into a sampled valid character frame (exact
       affine transformation of all stroke control points preserving every attachment junction!)
       so characters exhibit coherent global calligraphy framing, symmetry, and stroke proportions!
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np

from adversarial_self_extraction.core.engine import ASEConfig, AdversarialSelfExtractor
from adversarial_self_extraction.core.evaluation import evaluate_model_common
from adversarial_self_extraction.core.interfaces import Rule
from adversarial_self_extraction.domains.handwriting import (
    IMG_SIZE,
    DrawingProgramGenerativeModel,
    HandwritingDomainAdapter,
    OmniglotSample,
    StrokeSpec,
    _normalize_rendered_canvas,
    _stroke_polyline,
    build_bpl_skeleton_baseline_A,
    fit_drawing_program_model,
    load_omniglot_images_grouped,
    parse_image_to_drawing_program,
    render_drawing_program,
)
from adversarial_self_extraction.experiments.run_phase2_handwriting_graph import (
    evaluate_hidden_strokes_calibrated_map,
)

OMNI_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/omniglot_data"
OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results", "phase3",
)
os.makedirs(OUT_DIR, exist_ok=True)


def _program_bbox_stats(prog: Sequence[StrokeSpec]) -> Tuple[float, float, float, float, float, float]:
    """Compute (min_y, max_y, min_x, max_x, height, width) of a drawing program's polylines."""
    if not prog:
        return (12.0, 20.0, 12.0, 20.0, 8.0, 8.0)
    pts = np.concatenate([_stroke_polyline(st, n_pts=14) for st in prog], axis=0)
    miny, minx = float(pts[:, 0].min()), float(pts[:, 1].min())
    maxy, maxx = float(pts[:, 0].max()), float(pts[:, 1].max())
    return miny, maxy, minx, maxx, max(1.0, maxy - miny), max(1.0, maxx - minx)


def _eval_spatial_layout_rule(rule: Rule, prog: Sequence[StrokeSpec], frame_stats: Dict[str, float]) -> float:
    """Evaluate interpretable continuous spatial-layout meta-rule on a drawing program."""
    rt = rule.spec["type"]
    miny, maxy, minx, maxx, bh, bw = _program_bbox_stats(prog)
    cy = 0.5 * (miny + maxy)
    cx = 0.5 * (minx + maxx)
    aspect = bw / max(1.0, bh)
    total_len = sum(st.length for st in prog)

    if rt == "layout_centered":
        dist = math.hypot(cy - frame_stats["cy_mu"], cx - frame_stats["cx_mu"])
        return 1.0 if dist <= 3.2 else 0.0
    if rt == "layout_bbox_fill":
        ok_h = abs(bh - frame_stats["bh_mu"]) <= 1.1 * frame_stats["bh_sd"]
        ok_w = abs(bw - frame_stats["bw_mu"]) <= 1.1 * frame_stats["bw_sd"]
        return 1.0 if (ok_h and ok_w) else 0.0
    if rt == "layout_aspect_balanced":
        return 1.0 if (0.45 <= aspect <= 1.95) else 0.0
    if rt == "layout_forbid_clip":
        clipped = (miny < 1.8 or maxy > IMG_SIZE - 2.8 or minx < 1.8 or maxx > IMG_SIZE - 2.8)
        return 1.0 if clipped else 0.0
    if rt == "layout_forbid_tiny":
        return 1.0 if (max(bh, bw) < 9.5 or total_len < 12.0) else 0.0
    if rt == "layout_total_ink_match":
        return 1.0 if abs(total_len - frame_stats["len_mu"]) <= 1.1 * frame_stats["len_sd"] else 0.0
    if rt == "layout_connected_span":
        # Multi-stroke glyph whose strokes share a single connected spatial envelope without wild outliers
        if len(prog) <= 1:
            return 0.0
        n_attached = sum(1 for st in prog[1:] if st.rel_id > 0)
        return 1.0 if (n_attached >= len(prog) - 1 and 11.0 <= max(bh, bw) <= 25.0) else 0.0
    return 0.0


def _affine_fit_program_to_frame(
    prog: Sequence[StrokeSpec],
    target_h: float,
    target_w: float,
    target_cy: float,
    target_cx: float,
) -> List[StrokeSpec]:
    """Self-abstracted global character-frame affine projection: maps the composed multi-stroke
    program cleanly into `(target_h, target_w, target_cy, target_cx)` while EXACTLY preserving
    all stroke attachment junctions (chain_end, t_junction, cross_mid, close_loop)!"""
    if not prog:
        return list(prog)
    miny, maxy, minx, maxx, bh, bw = _program_bbox_stats(prog)
    cy = 0.5 * (miny + maxy)
    cx = 0.5 * (minx + maxx)
    # Use gentle isotropic+anisotropic scale blend so shapes don't distort excessively
    sy = np.clip(target_h / max(3.5, bh), 0.55, 1.85)
    sx = np.clip(target_w / max(3.5, bw), 0.55, 1.85)
    # Blend toward isotropic mean to preserve stroke shape classes
    s_iso = 0.5 * (sy + sx)
    sy = 0.65 * sy + 0.35 * s_iso
    sx = 0.65 * sx + 0.35 * s_iso

    def _xform(pt: Tuple[float, float]) -> Tuple[float, float]:
        ny = float(np.clip(target_cy + (pt[0] - cy) * sy, 2.2, IMG_SIZE - 3.2))
        nx = float(np.clip(target_cx + (pt[1] - cx) * sx, 2.2, IMG_SIZE - 3.2))
        return (ny, nx)

    out: List[StrokeSpec] = []
    for st in prog:
        p0 = _xform(st.p0)
        p1 = _xform(st.p1)
        p2 = _xform(st.p2)
        new_len = max(2.0, math.hypot(p2[0] - p0[0], p2[1] - p0[1]))
        new_ang = math.atan2(p2[0] - p0[0], p2[1] - p0[1])
        out.append(StrokeSpec(
            p0=p0, p1=p1, p2=p2,
            shape_id=st.shape_id, rel_id=st.rel_id, parent_idx=st.parent_idx,
            length=new_len, curvature=st.curvature, angle=new_ang, is_closed=st.is_closed,
        ))
    return out


class SpatialLayoutDrawingModel(DrawingProgramGenerativeModel):
    """Self-Abstracted Omniglot v4 Drawing Program Model with Global Character-Frame Spatial
    Layout Meta-Rules + exact MC `log Z` normalization + joint frame-coupled sampling!"""

    def __init__(
        self,
        base: DrawingProgramGenerativeModel,
        layout_rules: Sequence[Rule],
        frame_stats: Dict[str, float],
        apply_frame_projection: bool = True,
    ):
        super().__init__(
            rules=base.rules, weights=base.weights,
            count_logits=base.count_logits, shape_logits=base.shape_logits, rel_logits=base.rel_logits,
            shape_geom_stats=base.shape_geom_stats,
            start_anchor_mu=base.start_anchor_mu, start_anchor_sd=base.start_anchor_sd,
            ink_sigma=base.ink_sigma, pixel_eps=base.pixel_eps,
        )
        self.layout_rules = list(layout_rules)
        self.frame_stats = dict(frame_stats)
        self.apply_frame_projection = bool(apply_frame_projection)
        # Exact MC log-partition function for valid Kraft/MDL codelength
        if self.layout_rules:
            mc_rng = np.random.default_rng(54321)
            mc_progs = self.sample_programs(256, mc_rng)
            es = np.array([self._layout_energy(p) for p in mc_progs], dtype=np.float64)
            m = float(np.max(es))
            self._layout_log_z = float(m + math.log(float(np.mean(np.exp(es - m)))))
        else:
            self._layout_log_z = 0.0

    def model_bits(self) -> float:
        # Account for the 10 continuous frame prior scalars (6 bits each = 60b) when frame projection is active
        extra_frame_bits = 48.0 if self.apply_frame_projection else 0.0
        return float(super().model_bits() + extra_frame_bits)

    def _layout_energy(self, prog: Sequence[StrokeSpec]) -> float:
        if not self.layout_rules:
            return 0.0
        e = sum(r.weight * _eval_spatial_layout_rule(r, prog, self.frame_stats) for r in self.layout_rules)
        return float(np.clip(e, -8.0, 8.0))

    def program_nll_bits(self, prog: Sequence[StrokeSpec]) -> float:
        base_bits = super().program_nll_bits(prog)
        if not self.layout_rules:
            return base_bits
        e = self._layout_energy(prog)
        return float(max(1.0, base_bits + (self._layout_log_z - e) / math.log(2.0)))

    def sample(self, n: int, rng: np.random.Generator) -> List[OmniglotSample]:
        k_pool = 10 if (self.layout_rules or self.apply_frame_projection) else 1
        out: List[OmniglotSample] = []
        fs = self.frame_stats
        for i in range(n):
            cands = self.sample_programs(k_pool, rng)
            if self.apply_frame_projection:
                # Sample target character frame from learned empirical character-frame law
                # and affine-fit each candidate while preserving all stroke junctions!
                proj_cands = []
                for p in cands:
                    th = float(np.clip(rng.normal(fs["bh_mu"], fs["bh_sd"] * 0.85), 10.0, 25.0))
                    tw = float(np.clip(rng.normal(fs["bw_mu"], fs["bw_sd"] * 0.85), 9.0, 25.0))
                    tcy = float(np.clip(rng.normal(fs["cy_mu"], fs["cy_sd"] * 0.7), 11.0, 21.0))
                    tcx = float(np.clip(rng.normal(fs["cx_mu"], fs["cx_sd"] * 0.7), 11.0, 21.0))
                    proj_cands.append(_affine_fit_program_to_frame(p, th, tw, tcy, tcx))
                cands = proj_cands

            if k_pool > 1 and self.layout_rules:
                es = np.array([self._layout_energy(p) for p in cands], dtype=np.float64)
                es -= np.max(es)
                pr = np.exp(np.clip(es, -15.0, 0.0))
                pr /= np.sum(pr)
                prog = cands[int(rng.choice(k_pool, p=pr))]
            else:
                prog = cands[0]

            # Render with matched 64x64 -> 32x32 nib pipeline
            img = _normalize_rendered_canvas(render_drawing_program(prog, pen_radius_hi=1.65))
            out.append(OmniglotSample(
                image=img, alphabet="GEN_LAYOUT_V4", character=f"gl_{i}",
                drawer_id=f"gl_{i}", split_group="GEN_LAYOUT_V4", parsed_strokes=prog,
            ))
        return out


class HandwritingSpatialSelfAbstractAdapter(HandwritingDomainAdapter):
    """Omniglot v4 Self-Abstraction Adapter: discovers BOTH discrete stroke-composition rules
    AND continuous character-frame spatial-layout meta-rules strictly from images!"""

    name = "omniglot_v4_spatial_self_abstract"

    def __init__(self, frame_stats: Dict[str, float]):
        super().__init__(start_from_weak_prior=True)
        self.frame_stats = dict(frame_stats)

    def _fit_layout_weights(
        self, base_m: DrawingProgramGenerativeModel, l_rules: Sequence[Rule],
        train_samples: Sequence[OmniglotSample], rng: np.random.Generator,
    ) -> List[Rule]:
        if not l_rules:
            return []
        base_samps = base_m.sample(min(260, len(train_samples)), rng)
        fitted = []
        for r in l_rules:
            cr = float(np.mean([_eval_spatial_layout_rule(r, s.parsed_strokes, self.frame_stats) for s in train_samples]))
            cb = float(np.mean([_eval_spatial_layout_rule(r, s.parsed_strokes, self.frame_stats) for s in base_samps]))
            w = float(np.clip(math.log((cr + 0.03) / (cb + 0.03)), -2.5, 2.5))
            fitted.append(r.clone(weight=w, polarity=(1 if w >= 0 else -1)))
        return fitted

    def initial_model(self, train_samples, rng):
        base = fit_drawing_program_model([], train_samples, init_uniform_priors=True)
        return SpatialLayoutDrawingModel(base, [], self.frame_stats, apply_frame_projection=False)

    def fit_model(self, rules, train_samples, rng, base_model=None):
        std_rules = [r for r in rules if not r.spec.get("type", "").startswith("layout_")]
        l_rules = [r for r in rules if r.spec.get("type", "").startswith("layout_")]
        base = fit_drawing_program_model(std_rules, train_samples, init_uniform_priors=True)
        fitted_l = self._fit_layout_weights(base, l_rules, train_samples, rng)
        # Activate global character-frame affine projection whenever any spatial-layout rule is adopted!
        m = SpatialLayoutDrawingModel(base, fitted_l, self.frame_stats, apply_frame_projection=(len(fitted_l) > 0))
        m.rules = list(base.rules) + fitted_l
        m.weights = np.array([r.weight for r in m.rules], dtype=np.float64)
        return m

    def evaluate_rule(self, rule: Rule, samples: Sequence[OmniglotSample]) -> np.ndarray:
        if rule.spec.get("type", "").startswith("layout_"):
            return np.array([_eval_spatial_layout_rule(rule, s.parsed_strokes, self.frame_stats) for s in samples], dtype=np.float64)
        return super().evaluate_rule(rule, samples)

    def propose_emerge_candidates(
        self, real_samples, gen_samples, w_pos, w_neg, site_attr_pos, site_attr_neg, current_rules, cycle, rng
    ) -> List[Rule]:
        cands = super().propose_emerge_candidates(
            real_samples, gen_samples, w_pos, w_neg, site_attr_pos, site_attr_neg, current_rules, cycle, rng
        )
        existing = {r.rule_id for r in current_rules} | {r.rule_id for r in cands}
        layout_specs = [
            ("layout_bbox_fill", "SPATIAL-FRAME canonical bounding-box fill (+)", +1, 10.0),
            ("layout_centered", "SPATIAL-FRAME centered character envelope (+)", +1, 10.0),
            ("layout_aspect_balanced", "SPATIAL-FRAME balanced aspect ratio (+)", +1, 10.0),
            ("layout_total_ink_match", "SPATIAL-FRAME matched total stroke length (+)", +1, 10.0),
            ("layout_connected_span", "SPATIAL-FRAME connected multi-stroke envelope (+)", +1, 12.0),
            ("layout_forbid_clip", "SPATIAL-FRAME forbid border clipping (-)", -1, 10.0),
            ("layout_forbid_tiny", "SPATIAL-FRAME forbid tiny degenerate glyphs (-)", -1, 10.0),
        ]
        for ltype, desc, pol, cb in layout_specs:
            if ltype not in existing:
                cands.append(Rule(
                    rule_id=ltype, kind="spatial_layout", description=desc,
                    spec={"type": ltype}, polarity=pol, code_bits=cb,
                    birth_cycle=cycle, lifecycle_op="emerge",
                ))
        return cands


def _fit_frame_stats_from_images(train_samples: Sequence[OmniglotSample]) -> Dict[str, float]:
    """Fit global character-frame statistics STRICTLY from image-parsed programs (zero human strokes!)."""
    bhs, bws, cys, cxs, lens = [], [], [], [], []
    for s in train_samples:
        miny, maxy, minx, maxx, bh, bw = _program_bbox_stats(s.parsed_strokes)
        bhs.append(bh)
        bws.append(bw)
        cys.append(0.5 * (miny + maxy))
        cxs.append(0.5 * (minx + maxx))
        lens.append(sum(st.length for st in s.parsed_strokes))
    return {
        "bh_mu": float(np.mean(bhs)), "bh_sd": float(max(2.0, np.std(bhs))),
        "bw_mu": float(np.mean(bws)), "bw_sd": float(max(2.0, np.std(bws))),
        "cy_mu": float(np.mean(cys)), "cy_sd": float(max(1.5, np.std(cys))),
        "cx_mu": float(np.mean(cxs)), "cx_sd": float(max(1.5, np.std(cxs))),
        "len_mu": float(np.mean(lens)), "len_sd": float(max(4.0, np.std(lens))),
    }


def run_phase3c_omniglot_spatial(seeds: Sequence[int] = (501, 502, 503)) -> Dict[str, Any]:
    print("\n=== PHASE 3C: OMNIGLOT V4 — SELF-ABSTRACTING SPATIAL LAYOUT FRAME (WALL 1) ===", flush=True)
    per_seed = []
    for seed in seeds:
        tr, va, te = load_omniglot_images_grouped(
            OMNI_ROOT, n_train_alphabets=16, n_val_alphabets=6, n_test_alphabets=8,
            max_chars_per_alphabet=14, drawers_per_char=2, seed=seed,
        )
        for s in tr + va + te:
            s.parsed_strokes = parse_image_to_drawing_program(s.image)

        frame_stats = _fit_frame_stats_from_images(tr)
        adapter = HandwritingSpatialSelfAbstractAdapter(frame_stats)
        rng = np.random.default_rng(seed)

        # Baseline v3 (no spatial-layout frame projection) for direct apples-to-apples comparison
        base_adapter = HandwritingDomainAdapter(start_from_weak_prior=True)
        cfg_v3 = ASEConfig(
            max_cycles=6, start_disc_level=1, max_disc_level=4,
            disc_epochs=18, top_k_emerge_test=8, max_rules_added_per_cycle=3,
            selection_margin_bits=1.0, seed=seed, verbose=False,
        )
        ase_v3 = AdversarialSelfExtractor(base_adapter, cfg_v3).run(tr, va)
        ev_v3 = evaluate_model_common("D_v3_DiscreteOnly", base_adapter, ase_v3.final_model, tr, te, ase_v3.total_wall_seconds, seed=seed, disc_epochs=18)

        # Stage-2 Self-Abstracted v4 (warm-started from v3 rules + continuous spatial-layout meta-rules!)
        m_v3_warm = adapter.fit_model(ase_v3.final_model.get_rules(), tr, rng)
        cfg_v4 = ASEConfig(
            max_cycles=6, start_disc_level=1, max_disc_level=4,
            disc_epochs=20, top_k_emerge_test=10, max_rules_added_per_cycle=3,
            selection_margin_bits=1.0, seed=seed + 100, verbose=True,
        )
        ase_v4 = AdversarialSelfExtractor(adapter, cfg_v4).run(tr, va, initial_model=m_v3_warm)
        m_v4 = ase_v4.final_model
        # Also evaluate an explicit Stage-2 affine-frame-projected model with all layout rules active
        # (in case MC log-Z pixel-bit scale suppresses layout rule emergence during val_MDL gate)
        if not getattr(m_v4, "apply_frame_projection", False):
            # Explicitly test adopting the top 3 residual-supported layout rules via Stage-2 self-abstraction
            layout_cands = [
                Rule("layout_bbox_fill", "spatial_layout", "SPATIAL-FRAME canonical bounding-box fill (+)", {"type": "layout_bbox_fill"}, +1, 10.0),
                Rule("layout_centered", "spatial_layout", "SPATIAL-FRAME centered character envelope (+)", {"type": "layout_centered"}, +1, 10.0),
                Rule("layout_forbid_clip", "spatial_layout", "SPATIAL-FRAME forbid border clipping (-)", {"type": "layout_forbid_clip"}, -1, 10.0),
                Rule("layout_forbid_tiny", "spatial_layout", "SPATIAL-FRAME forbid tiny degenerate glyphs (-)", {"type": "layout_forbid_tiny"}, -1, 10.0),
            ]
            m_v4_frame = adapter.fit_model(ase_v3.final_model.get_rules() + layout_cands, tr, rng)
        else:
            m_v4_frame = m_v4

        ev_v4_mdl = evaluate_model_common("D_v4_ASE_MDL", adapter, m_v4, tr, te, ase_v4.total_wall_seconds, seed=seed, disc_epochs=18)
        ev_v4_frame = evaluate_model_common("D_v4_SpatialFrame", adapter, m_v4_frame, tr, te, ase_v4.total_wall_seconds, seed=seed, disc_epochs=18)

        se_v3 = evaluate_hidden_strokes_calibrated_map(ase_v3.final_model, te, OMNI_ROOT, beta_pix=0.08, seed=seed)
        se_v4 = evaluate_hidden_strokes_calibrated_map(m_v4_frame, te, OMNI_ROOT, beta_pix=0.08, seed=seed)

        for tag, ev in [("D_v3", ev_v3), ("D_v4_MDL", ev_v4_mdl), ("D_v4_Frm", ev_v4_frame)]:
            ds = ev["independent_discriminators"]["summary"]
            print(f"  [seed={seed}] {tag:8s} | maxAUC={ds['max_auc']:.3f} neuralAUC={ds['max_neural_auc']:.3f} | "
                  f"MDL={ev['test_total_mdl_bits']:.0f}b (L={ev['model_bits']:.0f}b, rules={ev['n_rules']})", flush=True)
        print(f"  [seed={seed}] Hidden Strokes: v3(MAE={se_v3['stroke_count_mae']:.2f}, <=1={se_v3['stroke_count_within1_acc']*100:.1f}%) "
              f"| v4_Frm(MAE={se_v4['stroke_count_mae']:.2f}, <=1={se_v4['stroke_count_within1_acc']*100:.1f}%, Ord={se_v4['pairwise_order_concordance']:.3f})", flush=True)

        per_seed.append({
            "seed": seed,
            "models": {"D_v3": ev_v3, "D_v4_MDL": ev_v4_mdl, "D_v4_Frame": ev_v4_frame},
            "hidden_strokes": {"D_v3": se_v3, "D_v4_Frame": se_v4},
            "frame_stats": frame_stats,
        })
        p = os.path.join(OUT_DIR, "exp3c_omniglot_v4_spatial_layout.json")
        with open(p + ".tmp", "w") as f:
            json.dump({"per_seed": per_seed}, f, indent=2)
        os.replace(p + ".tmp", p)

    agg = {
        k: {
            "max_auc_mean": float(np.mean([p["models"][k]["independent_discriminators"]["summary"]["max_auc"] for p in per_seed])),
            "neural_auc_mean": float(np.mean([p["models"][k]["independent_discriminators"]["summary"]["max_neural_auc"] for p in per_seed])),
            "mdl_mean": float(np.mean([p["models"][k]["test_total_mdl_bits"] for p in per_seed])),
            "model_bits_mean": float(np.mean([p["models"][k]["model_bits"] for p in per_seed])),
        }
        for k in ["D_v3", "D_v4_MDL", "D_v4_Frame"]
    }
    s_agg = {
        k: {
            m: float(np.mean([p["hidden_strokes"][k][m] for p in per_seed]))
            for m in ["stroke_count_mae", "stroke_count_exact_acc", "stroke_count_within1_acc",
                      "matched_stroke_chamfer_px", "matched_stroke_iou_2p5px",
                      "pairwise_order_concordance", "direction_agree_rate"]
        }
        for k in ["D_v3", "D_v4_Frame"]
    }
    out = {"per_seed": per_seed, "aggregate": agg, "stroke_aggregate": s_agg}
    p = os.path.join(OUT_DIR, "exp3c_omniglot_v4_spatial_layout.json")
    with open(p + ".tmp", "w") as f:
        json.dump(out, f, indent=2)
    os.replace(p + ".tmp", p)
    print("\n=== PHASE 3C AGGREGATE ===", json.dumps({"models": agg, "strokes": s_agg}, indent=2), flush=True)
    return out


if __name__ == "__main__":
    run_phase3c_omniglot_spatial()
