"""White-box biophysical generative + sequence-to-expression model (G_bio + f_bio).

Wraps motifscan's genint-syntax engine (v2) for sequence generation P(X), and adds an
explicit, interpretable thermodynamic sequence-to-expression readout f_bio(X) using:
  - Per-motif thermodynamic occupancy (Boltzmann / Fermi-Dirac on PWM or ADM scores)
  - Optional TSS / anchor-relative positional activity weighting
  - Pairwise spacing + 4-way orientation cooperativity and 3D steric exclusion features
    (compatible with TFin3D .pfmc2 / .admc2 structural kernels)
Fitted via regularized ridge regression on strictly training splits with explicit
human-readable weights and exact 1-bp VEP evaluation.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

# Ensure local motifscan (genint-syntax branch) is importable
_MOTIFSCAN_ROOT = Path("/home/agy/.gemini/antigravity-cli/scratch/motifscan")
if _MOTIFSCAN_ROOT.is_dir() and str(_MOTIFSCAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_MOTIFSCAN_ROOT))

import tss_motif as tm
from .genint_syntax_ext import (
    _compute_3d_steric_prior,
    _hit_posterior,
    _resolve_anchors,
    _scan_motif_hits,
    _sigmoid,
    compare_syntax_sequences,
    deduplicate_motifs,
    fit_syntax_model,
    generate_syntax_sequences,
)


class BiophysicalModel:
    """Interpretable generative + predictive biophysical model (G_bio + f_bio).

    Configurable capability flags allow the adversarial constructor to upgrade the
    biophysical model step-by-step and verify every edit on validation splits:
      - motifs: list of PWM / ADM / PFMC2 / ADMC2 motif specs
      - use_syntax: enable pairwise spacing & 4-way orientation (genint-syntax v2 vs v1 indep)
      - use_weak_smoothing: enable weak-match hierarchical smoothing for sparse pairs
      - use_anchor: enable two-scale TSS/anchor positional potential
      - affinity_mode: 'pfm' | 'boltzmann' | 'fermi_dirac'
      - cooccurrence: 'empirical' | 'parametric'
      - use_struct3d: enable TFin3D 3D steric/grazing structural priors
      - markov_order: background Markov chain order (1 or 2)
    """

    def __init__(
        self,
        motifs,
        stranded=False,
        anchor=None,
        markov_order=2,
        bg_components=1,
        position_specific_bg=False,
        use_syntax=True,
        use_weak_smoothing=True,
        use_anchor=True,
        affinity_mode="boltzmann",
        cooccurrence="parametric",
        use_struct3d=True,
        strong_pvalue=3.5,
        weak_pvalue=1.9,
        min_pair_counts=60.0,
        max_overlap=3,
        max_spacing=40,
    ):
        self.motifs = list(motifs)
        self.stranded = bool(stranded)
        self.anchor = anchor
        self.markov_order = int(markov_order)
        self.bg_components = int(bg_components)
        self.position_specific_bg = bool(position_specific_bg)
        self.use_syntax = bool(use_syntax)
        self.use_weak_smoothing = bool(use_weak_smoothing)
        self.use_anchor = bool(use_anchor)
        self.affinity_mode = str(affinity_mode)
        self.cooccurrence = str(cooccurrence)
        self.use_struct3d = bool(use_struct3d)
        self.strong_pvalue = float(strong_pvalue)
        self.weak_pvalue = float(weak_pvalue)
        self.min_pair_counts = float(min_pair_counts)
        self.max_overlap = int(max_overlap)
        self.max_spacing = int(max_spacing)

        self.gen_model = None
        self.expr_weights = None
        self.expr_feature_names = None
        self.expr_bias = 0.0
        self.expr_is_binary = False
        self.expr_pair_specs = []  # top active (m1, m2, d, o) interaction features

    def _effective_motifs(self):
        out = []
        for m in self.motifs:
            d = dict(m)
            if not self.use_struct3d:
                d.pop("struct3d", None)
            out.append(d)
        return out

    def fit_generative(self, train_seqs, anchors=None):
        """Fit the generative model G_bio on train_seqs."""
        mots = self._effective_motifs()
        anc = anchors if (self.use_anchor and anchors is not None) else (self.anchor if self.use_anchor else None)

        if not self.use_syntax:
            # v1-style independent placement (still using genint-syntax framework with flat spacing
            # and optional flat anchor so comparisons are apple-to-apple!)
            self.gen_model = fit_syntax_model(
                train_seqs,
                mots,
                markov_order=self.markov_order,
                bg_components=self.bg_components,
                position_specific_bg=self.position_specific_bg,
                anchor=anc,
                stranded=self.stranded,
                strong_pvalue=self.strong_pvalue,
                weak_pvalue=self.strong_pvalue,
                affinity_mode=self.affinity_mode,
                cooccurrence="empirical",
                max_overlap=0,
                max_spacing=self.max_spacing,
                weak_shrinkage=1e6,  # kills pairwise syntax -> pure independent placement
                anchor_prior=1e6 if not self.use_anchor else 5.0,
                anchor_sharp_z=1e6 if not self.use_anchor else 2.5,
                steric_prior_weight=0.0,
            )
        else:
            w_pv = self.weak_pvalue if self.use_weak_smoothing else self.strong_pvalue
            self.gen_model = fit_syntax_model(
                train_seqs,
                mots,
                markov_order=self.markov_order,
                bg_components=self.bg_components,
                position_specific_bg=self.position_specific_bg,
                anchor=anc,
                stranded=self.stranded,
                strong_pvalue=self.strong_pvalue,
                weak_pvalue=w_pv,
                affinity_mode=self.affinity_mode,
                cooccurrence=self.cooccurrence,
                max_overlap=self.max_overlap,
                max_spacing=self.max_spacing,
                min_pair_counts=self.min_pair_counts,
                weak_shrinkage=3.0,
                anchor_prior=5.0 if self.use_anchor else 1e6,
                anchor_sharp_z=2.5 if self.use_anchor else 1e6,
                steric_prior_weight=1.0 if self.use_struct3d else 0.0,
            )
        return self

    def generate(self, n, seed=0, length=None, anchor=None):
        if self.gen_model is None:
            raise RuntimeError("Call fit_generative() first")
        return generate_syntax_sequences(
            self.gen_model,
            n,
            seed=seed,
            length=length,
            anchor=anchor,
            cooccurrence=self.cooccurrence if self.use_syntax else "empirical",
        )

    # ------------------------------------------------------------------ interpretable sequence-to-expression f_bio

    def _select_expression_pairs(self, max_pairs=48):
        """Select interpretable pairwise spacing/orientation interaction terms supported by G_bio."""
        if not self.use_syntax or self.gen_model is None:
            return []
        sp = self.gen_model["spacing"]
        psi = sp["psi"]
        d_min = sp["d_min"]
        M = len(self.gen_model["motifs"])
        # Pick top enriched/depleted (m1, m2, d, o) bins by |psi|
        cands = []
        for a in range(M):
            for b in range(a if not self.stranded else 0, M):
                # Focus on short-to-medium range interactions (d <= 25)
                for di, d in enumerate(sp["d_vals"]):
                    if d > 25:
                        continue
                    for o in range(4):
                        val = float(psi[a, b, di, o])
                        if abs(val) > 0.65:
                            cands.append((abs(val), a, b, int(d), o))
        cands.sort(reverse=True)
        return [(a, b, d, o) for (_, a, b, d, o) in cands[:max_pairs]]

    def extract_expression_features(self, seqs, anchors=None, pair_specs=None):
        """Extract explicit biophysical design matrix Phi(X) for sequence-to-expression.

        Features:
          - Per-motif total thermodynamic occupancy sum_i q_i (M)
          - Per-motif max site occupancy max_i q_i (M)
          - Per-motif saturated site log-odds energy sum (M)
          - If use_anchor: per-motif anchor-weighted occupancy sum_i q_i * sigmoid(phi_m(dx, o)) (M)
          - If use_syntax:
              - Pairwise motif co-occupancy products (M*(M-1)/2)
              - Selected spacing+orientation pair occupancies (len(pair_specs))
              - If use_struct3d: total 3D steric clash & grazing-contact energies (2)
        """
        gm = self.gen_model
        codes = tm.generate._as_codes(seqs)
        N = len(codes)
        motifs = gm["motifs"]
        affs = gm["affinities"]
        apots = gm["anchor_potentials"]
        M = len(motifs)
        lengths = np.array([len(c) for c in codes], dtype=np.int32)
        if anchors is None:
            anc = _resolve_anchors(lengths, gm["anchor_spec"] if gm["anchor_spec"] != "custom" else "center")
        else:
            anc = _resolve_anchors(lengths, anchors)

        if pair_specs is None:
            pair_specs = self.expr_pair_specs
        pair_map = {(a, b, d, o): idx for idx, (a, b, d, o) in enumerate(pair_specs)}
        rc_ori_map = [3, 1, 2, 0]

        # Scan all motifs down to weak_thr
        all_hits = []
        all_q = []
        for m in range(M):
            hs = _scan_motif_hits(codes, motifs[m], gm["weak_thrs"][m])
            qs = []
            for r in range(N):
                if hs[r]:
                    sc = np.array([h[2] for h in hs[r]], dtype=float)
                    qs.append(_hit_posterior(sc, affs[m]))
                else:
                    qs.append(np.zeros(0, dtype=float))
            all_hits.append(hs)
            all_q.append(qs)

        # Build feature names & matrix
        names = []
        for m in range(M):
            nm = gm["names"][m]
            names.extend([f"occ_sum:{nm}", f"occ_max:{nm}", f"score_sum:{nm}"])
        if self.use_anchor:
            for m in range(M):
                names.append(f"anchor_occ:{gm['names'][m]}")
        if self.use_syntax:
            for a in range(M):
                for b in range(a + 1, M):
                    names.append(f"coocc:{gm['names'][a]}*{gm['names'][b]}")
            for (a, b, d, o) in pair_specs:
                ori_s = ("++", "+-", "-+", "--")[o]
                names.append(f"syn:{gm['names'][a]}__{gm['names'][b]}_d{d}_{ori_s}")
            if self.use_struct3d and gm["spacing"]["has_struct"].any():
                names.extend(["struct3d_clash", "struct3d_grazing"])

        F_dim = len(names)
        Phi = np.zeros((N, F_dim), dtype=np.float64)

        sp = gm["spacing"]
        psi0 = sp["psi0_struct"]
        d_min, d_max = sp["d_min"], sp["d_max"]
        has_s3 = self.use_syntax and self.use_struct3d and sp["has_struct"].any()

        for r in range(N):
            col = 0
            occ_sums = np.zeros(M, dtype=float)
            seq_hits = []
            for m in range(M):
                hs = all_hits[m][r]
                qs = all_q[m][r]
                if len(qs) > 0:
                    s_occ = float(qs.sum())
                    m_occ = float(qs.max())
                    s_ene = float(np.sum(qs * np.maximum(np.array([h[2] for h in hs]) - gm["weak_thrs"][m], 0.0)))
                    occ_sums[m] = s_occ
                    Phi[r, col] = s_occ
                    Phi[r, col + 1] = m_occ
                    Phi[r, col + 2] = s_ene
                    for (st, sd, _), q in zip(hs, qs):
                        if q > 0.02:
                            seq_hits.append((st, m, sd, float(q)))
                col += 3

            if self.use_anchor:
                for m in range(M):
                    hs = all_hits[m][r]
                    qs = all_q[m][r]
                    if len(qs) > 0:
                        W = motifs[m]["width"]
                        apot = apots[m]
                        lo, n_dx = apot["dx_min"], apot["phi"].shape[1]
                        val = 0.0
                        for (st, sd, _), q in zip(hs, qs):
                            coord = (st - anc[r]) if self.stranded else (st + 0.5 * (W - 1.0) - anc[r])
                            idx = int(np.clip(round(coord) - lo, 0, n_dx - 1))
                            val += q * float(_sigmoid(apot["phi"][sd, idx] - 1.5))
                        Phi[r, col] = val
                    col += 1

            if self.use_syntax:
                for a in range(M):
                    for b in range(a + 1, M):
                        Phi[r, col] = occ_sums[a] * occ_sums[b]
                        col += 1
                syn_base = col
                col += len(pair_specs)
                clash_col = col if has_s3 else -1
                graz_col = col + 1 if has_s3 else -1

                if len(seq_hits) >= 2:
                    seq_hits.sort(key=lambda x: (x[0], x[1], x[2]))
                    for i in range(len(seq_hits)):
                        st1, m1, sd1, q1 = seq_hits[i]
                        W1 = motifs[m1]["width"]
                        for j in range(i + 1, len(seq_hits)):
                            st2, m2, sd2, q2 = seq_hits[j]
                            d = st2 - (st1 + W1)
                            if d > d_max:
                                break
                            if d < d_min:
                                continue
                            o = 2 * sd1 + sd2
                            key = (m1, m2, int(d), o)
                            idx_p = pair_map.get(key)
                            if idx_p is None and not self.stranded:
                                idx_p = pair_map.get((m2, m1, int(d), rc_ori_map[o]))
                            if idx_p is not None:
                                Phi[r, syn_base + idx_p] += q1 * q2
                            if has_s3 and sp["has_struct"][m1] and sp["has_struct"][m2]:
                                val3 = float(psi0[m1, m2, d - d_min, o])
                                if val3 < 0:
                                    Phi[r, clash_col] += q1 * q2 * (-val3)
                                elif val3 > 0:
                                    Phi[r, graz_col] += q1 * q2 * val3

        return Phi, names

    def fit_expression(self, train_seqs, train_y, anchors=None, l2=1.0, binary=False):
        """Fit explicit interpretable linear-thermodynamic weights (Ridge or L2-Logistic)."""
        if self.gen_model is None:
            self.fit_generative(train_seqs, anchors=anchors)
        self.expr_pair_specs = self._select_expression_pairs(max_pairs=48)
        Phi, names = self.extract_expression_features(train_seqs, anchors=anchors, pair_specs=self.expr_pair_specs)
        y = np.asarray(train_y, dtype=np.float64)
        X = np.hstack([np.ones((len(Phi), 1), dtype=np.float64), Phi])
        reg = np.full(X.shape[1], float(l2), dtype=np.float64)
        reg[0] = 1e-6
        self.expr_is_binary = bool(binary)
        if not binary:
            w = np.linalg.solve(X.T @ X + np.diag(reg), X.T @ y)
        else:
            # IRLS / Newton L2-regularized logistic regression
            w = np.zeros(X.shape[1], dtype=np.float64)
            p0 = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
            w[0] = np.log(p0 / (1.0 - p0))
            for _ in range(25):
                eta = np.clip(X @ w, -20.0, 20.0)
                p = _sigmoid(eta)
                W_d = np.maximum(p * (1.0 - p), 1e-6)
                grad = X.T @ (y - p) - reg * w
                H = (X.T * W_d) @ X + np.diag(reg)
                try:
                    step = np.linalg.solve(H, grad)
                except np.linalg.LinAlgError:
                    break
                w += step
                if float(np.max(np.abs(step))) < 1e-5:
                    break
        self.expr_bias = float(w[0])
        self.expr_weights = w[1:].copy()
        self.expr_feature_names = names
        return self

    def predict_expression(self, seqs, anchors=None):
        if self.expr_weights is None:
            raise RuntimeError("Call fit_expression() first")
        Phi, _ = self.extract_expression_features(seqs, anchors=anchors, pair_specs=self.expr_pair_specs)
        lin = self.expr_bias + Phi @ self.expr_weights
        return _sigmoid(lin) if self.expr_is_binary else lin

    def top_expression_weights(self, k=12):
        if self.expr_weights is None:
            return []
        order = np.argsort(-np.abs(self.expr_weights))[:k]
        return [(self.expr_feature_names[i], float(self.expr_weights[i])) for i in order]
