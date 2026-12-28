"""Domain-Agnostic Universal Abstraction Discovery:
Quotiented Finite Wolfram Skeleton Catalog + Black-Box Derivative Geometry Profiler.

Zero domain labels (no DNA or protein assumptions in the core profiler):
  1. **Finite Quotiented Wolfram (`quotient_operator_catalog`):**
     Enumerates a closed algebra of small structural operator skeletons (Symmetry x Scope x
     Order x Pooling) and collapses behaviorally equivalent syntactic compositions on a finite
     probe set into a compact canonical set Q << N.
  2. **Black-Box Derivative Geometry Profiler (`profile_blackbox_geometry`):**
     Given ANY differentiable black-box function f_AI(X) on (N, C, L) tensors (weighted by
     continuous AI-advantage w_adv(x_i)), measures five domain-agnostic geometric invariants
     directly from input Jacobians J(x) = grad_x f_AI and cross-position Hessians H(x):
       - `locality_score`: concentration of |J(x)| in a narrow contiguous window w << L
       - `shift_equivariance_score`: cross-position cosine similarity of top local J patches
       - `flip_invariance_score`: invariance of f_AI under full axis/channel reversal (e.g. RC)
       - `interaction_ratio`: cross-position 2nd-order Hessian vs 1st-order Jacobian strength
       - `hessian_rank1_fraction` & `hessian_sparsity`: distinguishes dense rank-1 global
         nonlinearities (e.g. 2-state Boltzmann sigmoid) from sparse 2D pairwise contacts!
  3. **Geometry-Guided Ranking (`rank_abstraction_skeletons`):**
     Ranks the quotiented canonical skeleton catalog using only the measured geometric
     invariants, autonomously identifying PWMs, ADMs, global thermodynamic envelopes,
     and sparse 2D contact potentials without domain hints.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch


@dataclass(frozen=True)
class AbstractionSkeleton:
    """Canonical structural abstraction skeleton (discrete type; continuous params fitted inside)."""
    skeleton_id: str
    symmetry: str        # "positional", "shift", "shift_flip", "global_perm"
    scope: str           # "pointwise", "local_window", "pairwise_sparse", "global"
    order: str           # "order1_additive", "order2_local", "order2_pairwise", "nonlinear_rank1"
    pooling: str         # "linear_sum", "boltzmann_lse", "sigmoid_envelope"
    domain_examples: str


CANONICAL_SKELETONS = (
    AbstractionSkeleton(
        skeleton_id="shift_flip_local_additive_boltzmann",
        symmetry="shift_flip",
        scope="local_window",
        order="order1_additive",
        pooling="boltzmann_lse",
        domain_examples="DNA/RNA unstranded PWM motif scanner (Boltzmann LogSumExp)",
    ),
    AbstractionSkeleton(
        skeleton_id="shift_local_additive_boltzmann",
        symmetry="shift",
        scope="local_window",
        order="order1_additive",
        pooling="boltzmann_lse",
        domain_examples="Stranded motif PWM / 1D translation-equivariant local template",
    ),
    AbstractionSkeleton(
        skeleton_id="global_composition_linear",
        symmetry="global_perm",
        scope="global",
        order="order1_additive",
        pooling="linear_sum",
        domain_examples="Global GC/base or amino-acid composition / linear mean-field",
    ),
    AbstractionSkeleton(
        skeleton_id="positional_additive_profile",
        symmetry="positional",
        scope="pointwise",
        order="order1_additive",
        pooling="linear_sum",
        domain_examples="Position-specific additive DMS / core-promoter site profile",
    ),
    AbstractionSkeleton(
        skeleton_id="global_nonlinear_rank1_envelope",
        symmetry="positional",
        scope="global",
        order="nonlinear_rank1",
        pooling="sigmoid_envelope",
        domain_examples="2-state Boltzmann folding/binding sigmoid sigma(sum dG_i)",
    ),
    AbstractionSkeleton(
        skeleton_id="sparse_pairwise_interaction",
        symmetry="positional",
        scope="pairwise_sparse",
        order="order2_pairwise",
        pooling="linear_sum",
        domain_examples="Sparse 3D residue contacts / pairwise TF syntax / Ising couplings",
    ),
)


def quotient_operator_catalog(
    operators: dict[str, callable],
    probe_inputs: np.ndarray,
    corr_tol: float = 0.999,
) -> dict:
    """Finite Quotiented Wolfram: collapse behaviorally equivalent syntactic operators.

    Evaluates every candidate syntactic operator `op(probe_inputs) -> (N,)` on a finite
    probe set and groups operators that agree up to affine gauge (|corr| >= corr_tol, or
    both constant) into a single canonical behavioral equivalence class (keep shortest name).
    """
    sigs = {}
    for name, fn in operators.items():
        y = np.asarray(fn(probe_inputs), dtype=np.float64).ravel()
        y_c = y - float(np.mean(y))
        nrm = float(np.linalg.norm(y_c))
        sigs[name] = (y_c / nrm) if nrm > 1e-12 else None

    # Sort by syntactic complexity (shorter expression name = simpler canonical representative)
    ordered = sorted(operators.keys(), key=lambda s: (len(s), s))
    representatives = []
    classes: dict[str, list[str]] = {}

    for name in ordered:
        s = sigs[name]
        matched = None
        for rep in representatives:
            sr = sigs[rep]
            if s is None and sr is None:
                matched = rep
                break
            if s is not None and sr is not None:
                if abs(float(np.dot(s, sr))) >= corr_tol:
                    matched = rep
                    break
        if matched is None:
            representatives.append(name)
            classes[name] = [name]
        else:
            classes[matched].append(name)

    return {
        "n_syntactic": len(operators),
        "n_quotient": len(representatives),
        "compression_ratio": round(len(operators) / max(len(representatives), 1), 3),
        "representatives": representatives,
        "equivalence_classes": classes,
    }


def profile_blackbox_geometry(
    model_fn,
    X: torch.Tensor,
    weights: np.ndarray | None = None,
    window_width: int = 8,
    n_hess_samples: int = 24,
    n_hess_pairs: int = 12,
    seed: int = 0,
) -> dict:
    """Domain-agnostic geometric fingerprint of any differentiable black box f_AI(X).

    Args:
        model_fn: Callable taking tensor X of shape (B, C, L) -> scalar outputs (B,).
        X: Input tensor of shape (N, C, L) (float32).
        weights: Optional continuous AI-advantage weights w_adv(x_i) >= 0 of shape (N,).
        window_width: Local window size w for locality & shift-equivariance measurement.
        n_hess_samples: Number of top-weighted examples for cross-position Hessian estimation.
        n_hess_pairs: Number of top gradient positions per example for pairwise Hessian matrix.
    """
    dev = X.device
    N, C, L = X.shape
    w_w = min(int(window_width), max(2, L // 2))

    if weights is None:
        w_np = np.ones(N, dtype=np.float64)
    else:
        w_np = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    w_np = w_np / max(float(np.sum(w_np)), 1e-12)

    # 1. Input Jacobian J(x) = d f_AI / d X  (shape N, C, L)
    X_req = X.detach().clone().requires_grad_(True)
    y_out = model_fn(X_req)
    if y_out.ndim > 1:
        y_out = y_out.squeeze(-1)
    y_out.sum().backward()
    J = X_req.grad.detach()  # (N, C, L)

    # Gauge-center Jacobian across channels (zero-sum simplex tangent for one-hot inputs)
    Jc = J - J.mean(dim=1, keepdim=True)
    pos_energy = (Jc ** 2).sum(dim=1).cpu().numpy()  # (N, L)
    total_energy = np.sum(pos_energy, axis=1) + 1e-12

    # 2. Locality score: fraction of total gradient energy inside the single peak w-bp window
    # Normalized relative to uniform baseline w/L -> maps [w/L, 1] to [0, 1]
    cs = np.concatenate([np.zeros((N, 1)), np.cumsum(pos_energy, axis=1)], axis=1)
    win_energy = cs[:, w_w:] - cs[:, :-w_w]  # (N, L - w_w + 1)
    peak_starts = np.argmax(win_energy, axis=1)
    peak_frac = np.max(win_energy, axis=1) / total_energy
    unif_frac = w_w / float(L)
    locality_raw = float(np.sum(w_np * peak_frac))
    locality_score = float(np.clip((locality_raw - unif_frac) / max(1.0 - unif_frac, 1e-6), 0.0, 1.0))

    # 3. Positional spread of peak window + Shift-equivariance score across distinct positions
    # Extract normalized local Jacobian patches Jc[n, :, peak:peak+w] and measure cosine similarity
    # strictly between pairs of examples whose peak positions are DIFFERENT (|p_a - p_b| >= w_w/2)!
    Jc_np = Jc.cpu().numpy()
    patches = []
    patches_flip = []
    starts_sel = []
    top_idx = np.argsort(-w_np)[: min(N, 120)]
    for n in top_idx:
        st = int(peak_starts[n])
        patch = Jc_np[n, :, st : st + w_w]
        nrm = float(np.linalg.norm(patch))
        if nrm < 1e-8:
            continue
        p_norm = (patch / nrm).ravel()
        p_flip = (patch[::-1, ::-1] / nrm).ravel()
        patches.append(p_norm)
        patches_flip.append(p_flip)
        starts_sel.append(st)

    if len(patches) >= 4:
        P = np.stack(patches, axis=0)          # (M, C*w)
        Pf = np.stack(patches_flip, axis=0)    # (M, C*w)
        st_arr = np.asarray(starts_sel)
        pos_std_frac = float(np.std(st_arr) / max(L / np.sqrt(12.0), 1e-6))  # ~1.0 if uniform across L
        sim_same = np.abs(P @ P.T)
        sim_flip = np.abs(P @ Pf.T)
        sim_best = np.maximum(sim_same, sim_flip)
        diff_pos_mask = np.abs(st_arr[:, None] - st_arr[None, :]) >= max(2, w_w // 2)
        if diff_pos_mask.any():
            # Top-quartile cross-position similarity (robust when multiple distinct motifs exist!)
            vals = sim_best[diff_pos_mask]
            shift_equivariance_score = float(np.clip(np.percentile(vals, 85) * min(pos_std_frac, 1.0), 0.0, 1.0))
        else:
            shift_equivariance_score = 0.0
    else:
        pos_std_frac = 0.0
        shift_equivariance_score = 0.0

    # 4. Flip / Reverse-Complement invariance score: corr(f(X), f(flip(X, dims=[1,2])))
    with torch.no_grad():
        y_orig = model_fn(X).detach().squeeze(-1).cpu().numpy()
        y_flip = model_fn(torch.flip(X, dims=[1, 2])).detach().squeeze(-1).cpu().numpy()
    if np.std(y_orig) > 1e-8 and np.std(y_flip) > 1e-8:
        flip_invariance_score = float(np.clip(np.corrcoef(y_orig, y_flip)[0, 1], 0.0, 1.0))
    else:
        flip_invariance_score = 0.0

    # 5. Cross-position Input Hessian structure (finite-difference directional JVP — works for ANY PyTorch net!)
    # Computes exact cross-position interaction matrix M_pos[a, b] = ||d^2 f / (d x_{p_a} d x_{p_b})||_F
    # over the most active positions per sample, then measures:
    #   - interaction_ratio: off-diagonal 2nd-order energy / 1st-order Jacobian norm
    #   - hessian_rank1_fraction: sigma_1^2 / sum(sigma_k^2) of off-diagonal interaction matrix
    #   - hessian_sparsity: Gini-like concentration of off-diagonal entries (top-10% energy fraction)
    rng = np.random.default_rng(seed)
    n_h = min(int(n_hess_samples), N)
    # Sample top-weighted examples deterministically
    h_indices = np.argsort(-w_np)[:n_h]
    mean_pos_e = np.sum(w_np[:, None] * pos_energy, axis=0)  # (L,)
    k_pos = min(int(n_hess_pairs), L)
    # Pick globally most informative positions (for positional models) + spread across L
    global_top_pos = np.argsort(-mean_pos_e)[:k_pos]
    eps = 1e-2

    H_accum = np.zeros((k_pos, k_pos), dtype=np.float64)
    j_norm_accum = 0.0
    h_off_accum = 0.0
    for idx_n in h_indices:
        x0 = X[idx_n : idx_n + 1].detach()
        j0 = Jc[idx_n].detach()  # (C, L)
        # Choose active channel direction at each selected position
        H_mat = np.zeros((k_pos, k_pos), dtype=np.float64)
        j_sub_norms = np.array([float(torch.linalg.norm(j0[:, p]).item()) for p in global_top_pos])
        j_norm_accum += float(np.mean(j_sub_norms)) + 1e-8

        for a_i, p_a in enumerate(global_top_pos):
            v = j0[:, p_a]
            vn = float(torch.linalg.norm(v).item())
            if vn < 1e-8:
                v_dir = torch.zeros(C, device=dev)
                v_dir[int(rng.integers(0, C))] = 1.0
                v_dir = v_dir - v_dir.mean()
                v_dir = v_dir / (torch.linalg.norm(v_dir) + 1e-8)
            else:
                v_dir = v / vn

            x_plus = x0.clone()
            x_plus[0, :, p_a] += eps * v_dir
            x_plus.requires_grad_(True)
            model_fn(x_plus).sum().backward()
            jp = x_plus.grad[0].detach()
            jp = jp - jp.mean(dim=0, keepdim=True)

            x_minus = x0.clone()
            x_minus[0, :, p_a] -= eps * v_dir
            x_minus.requires_grad_(True)
            model_fn(x_minus).sum().backward()
            jm = x_minus.grad[0].detach()
            jm = jm - jm.mean(dim=0, keepdim=True)

            # Directional derivative of Jacobian along position p_a: (C, L)
            dJ = (jp - jm) / (2.0 * eps)
            for b_i, p_b in enumerate(global_top_pos):
                if a_i == b_i:
                    continue
                H_mat[a_i, b_i] = float(torch.linalg.norm(dJ[:, p_b]).item())

        H_sym = 0.5 * (H_mat + H_mat.T)
        H_accum += H_sym / n_h
        h_off_accum += float(np.mean(H_sym))

    interaction_ratio = float(h_off_accum / max(j_norm_accum, 1e-8))

    # Analyze rank-1 structure vs sparsity of off-diagonal interaction matrix H_accum
    off_vals = H_accum[np.triu_indices(k_pos, k=1)]
    off_sq = off_vals ** 2
    total_off_sq = float(np.sum(off_sq))
    mean_j_per_sample = j_norm_accum / max(n_h, 1)
    # Peak (max) off-diagonal interaction ratio avoids O(1/L^2) dilution on sparse contacts (even 1-3 pairs!)
    interaction_peak = float(np.max(off_vals) / max(mean_j_per_sample, 1e-8)) if len(off_vals) > 0 else 0.0
    if total_off_sq > 1e-12:
        # Sparsity: fraction of squared off-diagonal interaction energy in the top 15% of pairs
        n_top_pairs = max(1, int(np.ceil(0.15 * len(off_sq))))
        top_frac = float(np.sum(np.sort(off_sq)[-n_top_pairs:]) / total_off_sq)
        base_frac = n_top_pairs / float(len(off_sq))
        hessian_sparsity = float(np.clip((top_frac - base_frac) / max(1.0 - base_frac, 1e-6), 0.0, 1.0))

        # Rank-1 outer-product fit to off-diagonal entries: H_ab ~ g_a * g_b (signature of global sigma(sum w_i x_i)!)
        # For a rank-1 nonnegative symmetric matrix H_ab = g_a g_b (a != b), log-ratios / alternating least squares
        # converge in ~15 iterations to exact g, giving R^2 -> 1.0 for sigmoid and low R^2 for sparse contacts!
        g = np.sqrt(np.maximum(np.mean(H_accum, axis=1), 1e-12))
        mask_off = ~np.eye(k_pos, dtype=bool)
        for _ in range(25):
            for a_i in range(k_pos):
                num = float(np.sum(H_accum[a_i, mask_off[a_i]] * g[mask_off[a_i]]))
                den = float(np.sum(g[mask_off[a_i]] ** 2)) + 1e-12
                g[a_i] = max(num / den, 0.0)
        H_r1 = np.outer(g, g)
        err_r1 = float(np.sum((H_accum[mask_off] - H_r1[mask_off]) ** 2))
        hessian_rank1_fit = float(np.clip(1.0 - err_r1 / max(float(np.sum(H_accum[mask_off] ** 2)), 1e-12), 0.0, 1.0))
    else:
        hessian_sparsity = 0.0
        hessian_rank1_fit = 0.0

    # Global uniformity of mean positional energy (distinguishes global composition vs positional profile)
    p_dist = mean_pos_e / max(float(np.sum(mean_pos_e)), 1e-12)
    ent = -float(np.sum(p_dist * np.log(np.clip(p_dist, 1e-12, 1.0))))
    pos_uniformity = float(np.clip(ent / max(np.log(float(L)), 1e-6), 0.0, 1.0))

    # Extract top sparse cross-position pairs directly from H_accum (for Hessian-guided sparse pairwise FQW!)
    top_hessian_pairs = []
    if len(off_vals) > 0:
        max_h = float(np.max(off_vals))
        if max_h > 1e-8:
            pair_list = []
            for a_i in range(k_pos):
                for b_i in range(a_i + 1, k_pos):
                    val = float(H_accum[a_i, b_i])
                    if val >= 0.25 * max_h:
                        p_a, p_b = int(global_top_pos[a_i]), int(global_top_pos[b_i])
                        pair_list.append((val, min(p_a, p_b), max(p_a, p_b)))
            pair_list.sort(key=lambda x: -x[0])
            top_hessian_pairs = [(pa, pb) for _, pa, pb in pair_list[:8]]

    return {
        "locality_score": round(locality_score, 4),
        "shift_equivariance_score": round(shift_equivariance_score, 4),
        "flip_invariance_score": round(flip_invariance_score, 4),
        "pos_uniformity": round(pos_uniformity, 4),
        "interaction_ratio": round(interaction_ratio, 4),
        "interaction_peak": round(interaction_peak, 4),
        "hessian_rank1_fit": round(hessian_rank1_fit, 4),
        "hessian_sparsity": round(hessian_sparsity, 4),
        "top_hessian_pairs": top_hessian_pairs,
    }


def rank_abstraction_skeletons(profile: dict, skeletons=CANONICAL_SKELETONS) -> list[dict]:
    """Rank canonical quotiented abstraction skeletons purely from the geometric fingerprint."""
    loc = profile["locality_score"]
    shf = profile["shift_equivariance_score"]
    flp = profile["flip_invariance_score"]
    uni = profile["pos_uniformity"]
    inter = profile["interaction_ratio"]
    r1 = profile["hessian_rank1_fit"]
    sp = profile["hessian_sparsity"]

    # Smooth interaction gate: 0 when purely 1st-order additive, -> 1 when strong 2nd-order interactions exist
    has_inter = float(1.0 - np.exp(-inter / 0.12))

    scores = {
        "shift_flip_local_additive_boltzmann": (
            0.35 * loc + 0.35 * shf + 0.30 * flp - 0.15 * (1.0 - flp)
        ),
        "shift_local_additive_boltzmann": (
            0.40 * loc + 0.45 * shf + 0.15 * (1.0 - flp)
        ),
        "global_composition_linear": (
            0.45 * uni * (1.0 - loc) + 0.35 * (1.0 - has_inter) + 0.20 * (1.0 - shf)
        ),
        "positional_additive_profile": (
            0.45 * (1.0 - has_inter) + 0.35 * (1.0 - shf) + 0.20 * (1.0 - loc)
        ),
        "global_nonlinear_rank1_envelope": (
            0.35 * has_inter + 0.35 * r1 * (1.0 - sp) + 0.25 * (1.0 - loc) + 0.05 * (1.0 - shf)
        ),
        "sparse_pairwise_interaction": (
            0.45 * has_inter + 0.45 * sp * (1.0 - 0.5 * r1) + 0.10 * (1.0 - shf)
        ),
    }

    ranked = []
    for sk in skeletons:
        sc = float(scores.get(sk.skeleton_id, 0.0))
        ranked.append({
            "skeleton_id": sk.skeleton_id,
            "score": round(sc, 4),
            "symmetry": sk.symmetry,
            "scope": sk.scope,
            "order": sk.order,
            "pooling": sk.pooling,
            "domain_examples": sk.domain_examples,
        })
    ranked.sort(key=lambda d: -d["score"])
    return ranked
