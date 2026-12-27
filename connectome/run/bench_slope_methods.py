"""Comprehensive benchmark comparing graph shoulder detectors across:
  Part A: Asymmetric 4D edge-edit hypercube (13 scenarios, planted rare motifs,
          fuzzy dominant-feature skirts, correlated and overdispersed backgrounds).
  Part B: Symmetric sink universe from multi_pilot.py (9 scenarios, comparing
          against AutoSeed single shoulders and multi_shoulder directional rescue).
  Part C: Real degree-preserving rewired C. elegans connectomes (independent
          global null FWER calibration + real-graph planted rare motif recovery).
  Part D: Candidate-limit (limit=128) rare-feature suppression audit on real
          C. elegans and Drosophila whole connectomes.

Run from connectome/run:
  nohup python3 -u bench_slope_methods.py --reps 100 --draws 199 --output slope_benchmark.json > slope_benchmark.log 2>&1 &
"""
import argparse
import itertools
import json
import math
import time
from pathlib import Path
import numpy as np

import extension_fast as ref
from extension_fast import clique_counts
from graph_autoseed import decode
import local_extension as le
from multi_shoulder import diagnose as dir_diagnose, screen as autoseed_screen
from rare_graph_pilot import components as sym_components
import slope_search as ss
from source import circuit


def _asymmetric_universe(norm4):
    base_x, base_y = 1, 1 | (1 << 4)
    bits = [(0, 1), (0, 6), (1, 1), (1, 7)]
    blocks = []
    seen = set()
    for mask in range(16):
        x, y = base_x, base_y
        for bi, (p, b) in enumerate(bits):
            if (mask >> bi) & 1:
                if p == 0:
                    x ^= 1 << b
                else:
                    y ^= 1 << b
        ck = norm4((x, y))
        assert ck not in seen
        seen.add(ck)
        g = decode(ck)
        a = np.array([[(r >> i) & 1 for i in range(6)] for r in g], bool)
        hist = clique_counts(a, [(0, 1, 2, 3)], 2)
        assert hist[ck] == 1
        blocks.append((mask, ck, hist))
    return blocks


def _stats_from_matrix(H, keys):
    """Exact in-memory equivalent of stream_null_stats for a (draws+1, K) matrix."""
    draws = len(H) - 1
    n_rows = draws + 1
    totals_arr = H.sum(axis=0).astype(np.int64)
    keep = np.flatnonzero(totals_arr > 0)
    ukeys_raw = np.array([ss._pack_key(keys[i]) for i in keep], dtype=np.uint64)
    order = np.argsort(ukeys_raw)
    keep_s = keep[order]
    ukeys = ukeys_raw[order]
    totals = totals_arr[keep_s]
    groups = (
        (totals >= n_rows).astype(np.int8)
        + (totals >= 4 * n_rows).astype(np.int8)
        + (totals >= 16 * n_rows).astype(np.int8)
        + (totals >= 64 * n_rows).astype(np.int8)
    )
    strata = int(len(np.unique(groups))) if len(groups) else 0
    Z = H * n_rows - totals_arr
    maxima = np.zeros((5, n_rows), dtype=np.int64)
    for g in range(5):
        cols = keep_s[groups == g]
        if len(cols):
            maxima[g] = np.maximum(0, Z[:, cols].max(axis=1))
    sigma = np.empty(len(ukeys), dtype=np.float64)
    phi_trim = np.ones(len(ukeys), dtype=np.float64)
    for pos, i in enumerate(keep_s):
        col = H[:, i].astype(np.float64)
        sigma[pos] = math.sqrt(float(np.mean(Z[:, i].astype(np.float64) ** 2)))
        mi = int(np.argmax(col))
        trimmed = np.delete(col, mi)
        mu1 = float(trimmed.mean())
        if mu1 > 0.0 and draws > 1:
            phi_trim[pos] = max(1.0, float(trimmed.var(ddof=1)) / mu1)
    stats = dict(
        ukeys=ukeys, totals=totals, groups=groups, strata=strata,
        maxima=maxima, sigma=sigma, phi_trim=phi_trim,
        sorted_totals_asc=np.sort(totals),
    )
    obs = {k: int(H[0, i]) for i, k in enumerate(keys) if H[0, i] > 0}
    return obs, stats, Z


def _orig_slope_1ebd0da(H, keys, n, norm, sq2_cache, limit=128):
    """Exact replica of original commit 1ebd0da slope_search.slopes()."""
    draws = len(H) - 1
    idx = {k: i for i, k in enumerate(keys)}
    totals = {k: int(H[:, i].sum()) for i, k in enumerate(keys)}
    candidates = sorted(totals, key=lambda k: (-totals[k], k))[:limit]
    Hc = H.astype(np.float64) - H.mean(axis=0)
    maxima = np.zeros(draws + 1)
    best = {}
    for k in candidates:
        for b, c, d in sq2_cache[k]:
            if b == c:
                continue  # 1ebd0da required len(set(q)) == 4
            if b not in idx or c not in idx or d not in idx:
                continue
            a_v, b_v, c_v, d_v = Hc[:, idx[k]], Hc[:, idx[b]], Hc[:, idx[c]], Hc[:, idx[d]]
            t = a_v - b_v - c_v + d_v
            t = np.where((a_v > 0) & ((b_v > a_v) | (c_v > a_v)), t, 0.0)
            np.maximum(maxima, t, out=maxima)
            if t[0] > 0 and (k not in best or t[0] > best[k]):
                best[k] = float(t[0])
    return {k: min(1.0, 2.0 * float(np.mean(maxima >= z))) for k, z in best.items()}


def run_part_a(reps, draws, seed=202601):
    norm4 = le.normalizer(4, tuple(itertools.permutations(range(4))))
    blocks = _asymmetric_universe(norm4)
    masks = [b[0] for b in blocks]
    ckeys = [b[1] for b in blocks]
    keys = sorted(set().union(*(b[2] for b in blocks)))
    mat = np.array([[b[2].get(k, 0) for k in keys] for b in blocks], np.int64)
    nb_c = {k: ss.edge_neighbours(k, 4, norm4) for k in keys}
    sq2_c = {k: ss.squares_for(k, 4, norm4)[0] for k in keys}

    scenarios = [
        'null', 'common_only', 'sharp_1edit_rare', 'two_edge_rivals',
        'fuzzy_01_only', 'fuzzy_05_only', 'fuzzy_aniso_only',
        'fuzzy_01_plus_2edit_rare', 'fuzzy_01_plus_1edit_rare',
        'corr_bg_only', 'corr_bg_plus_rare',
        'overdisp_fuzzy_only', 'overdisp_fuzzy_plus_rare',
    ]
    methods = ['local_max', 'single_sh', 'orig_slope', 'mult_poisson', 'mult_quasipoisson']
    res = {sc: {m: dict(hits=0, fp_screens=0, fp_calls=0) for m in methods} for sc in scenarios}
    rng = np.random.default_rng(seed)

    for _ in range(reps):
        base_noise = rng.poisson(3, size=(draws + 1, 16))
        hub_factor = rng.gamma(shape=2.0, scale=2.0, size=(draws + 1, 1))
        weights = np.array([1.0 + 0.5 * (4 - bin(m).count('1')) for m in masks])
        corr_noise = rng.poisson(hub_factor * weights)
        overdisp_noise = 5 * rng.poisson(1.5, size=(draws + 1, 16))

        for sc in scenarios:
            if sc.startswith('corr_bg'):
                m = corr_noise.copy()
            elif sc.startswith('overdisp'):
                m = overdisp_noise.copy()
            else:
                m = base_noise.copy()

            target, true_2 = None, set()
            if sc == 'common_only':
                m[0, 0] += 300000; true_2 = {ckeys[0]}
            elif sc == 'sharp_1edit_rare':
                m[0, 0] += 300000; m[0, 1] += 30
                target = ckeys[1]; true_2 = {ckeys[0], ckeys[1]}
            elif sc == 'two_edge_rivals':
                m[0, 0] += 300000; m[0, 1] += 90; m[0, 2] += 80; m[0, 3] += 30
                target = ckeys[3]; true_2 = {ckeys[0], ckeys[1], ckeys[2], ckeys[3]}
            elif sc in ('fuzzy_01_only', 'fuzzy_01_plus_2edit_rare', 'fuzzy_01_plus_1edit_rare'):
                for mask in range(16):
                    w = bin(mask).count('1')
                    m[0, mask] += rng.binomial(300000, (0.01 ** w) * (0.99 ** (4 - w)))
                true_2 = {ckeys[0]}
                if sc == 'fuzzy_01_plus_2edit_rare':
                    m[0, 3] += 60; target = ckeys[3]; true_2.add(ckeys[3])
                elif sc == 'fuzzy_01_plus_1edit_rare':
                    m[0, 1] += 1500; target = ckeys[1]; true_2.add(ckeys[1])
            elif sc == 'fuzzy_05_only':
                for mask in range(16):
                    w = bin(mask).count('1')
                    m[0, mask] += rng.binomial(300000, (0.05 ** w) * (0.95 ** (4 - w)))
                true_2 = {ckeys[0]}
            elif sc == 'fuzzy_aniso_only':
                ps = [0.03, 0.005, 0.02, 0.01]
                for mask in range(16):
                    prob = 1.0
                    for bi in range(4):
                        prob *= ps[bi] if ((mask >> bi) & 1) else (1 - ps[bi])
                    m[0, mask] += rng.binomial(300000, prob)
                true_2 = {ckeys[0]}
            elif sc == 'corr_bg_plus_rare':
                m[0, 0] += 500; m[0, 1] += 80; m[0, 2] += 70; m[0, 3] += 40
                target = ckeys[3]; true_2 = {ckeys[0], ckeys[1], ckeys[2], ckeys[3]}
            elif sc in ('overdisp_fuzzy_only', 'overdisp_fuzzy_plus_rare'):
                for mask in range(16):
                    w = bin(mask).count('1')
                    m[0, mask] += 5 * rng.binomial(60000, (0.05 ** w) * (0.95 ** (4 - w)))
                true_2 = {ckeys[0]}
                if sc == 'overdisp_fuzzy_plus_rare':
                    m[0, 3] += 5 * 80; target = ckeys[3]; true_2.add(ckeys[3])

            H = m @ mat
            obs, stats, Z = _stats_from_matrix(H, keys)
            scores0 = {k: int(Z[0, i]) for i, k in enumerate(keys)}
            peaks, _ = ss.fixed_size_peaks(scores0, nb_c)
            strata, maxima = stats['strata'], stats['maxima']

            def p_z(k, val=None):
                v = scores0[k] if val is None else val
                ik = ss._lookup_stats(stats, k)
                if v <= 0 or ik < 0: return 1.0
                return min(1.0, strata * float(np.mean(maxima[int(stats['groups'][ik])] >= v)))

            # Single-blocker fixed-size shoulders
            single_sh = set()
            for k, z in scores0.items():
                if z <= 0 or k in peaks:
                    continue
                rivals = [q for q in nb_c[k] if scores0.get(q, 0) >= z]
                if len(rivals) == 1 and rivals[0] in peaks and scores0[rivals[0]] > z:
                    single_sh.add(k)

            lm_pass = {k for k in peaks if len(k) == 2 and p_z(k) <= 0.05}
            sh_pass = lm_pass | {k for k in single_sh if len(k) == 2 and p_z(k) <= 0.05}

            orig_p = _orig_slope_1ebd0da(H, keys, 4, norm4, sq2_c)
            orig_pass = {k for k in peaks if len(k) == 2 and 2.0 * p_z(k) <= 0.05} | {
                k for k, p in orig_p.items() if len(k) == 2 and p <= 0.05
            }

            stats_p = dict(stats, phi_trim=np.ones_like(stats['phi_trim']))
            _, recs_p = ss.evaluate_slopes(obs, stats_p, 4, norm4, draws, alpha_skirt=0.05)
            _, recs_q = ss.evaluate_slopes(obs, stats, 4, norm4, draws, alpha_skirt=0.05)
            mp_pass = lm_pass | {r['path'] for r in recs_p if len(r['path']) == 2 and r['p'] <= 0.05}
            mq_pass = lm_pass | {r['path'] for r in recs_q if len(r['path']) == 2 and r['p'] <= 0.05}

            for mname, called in (
                ('local_max', lm_pass), ('single_sh', sh_pass), ('orig_slope', orig_pass),
                ('mult_poisson', mp_pass), ('mult_quasipoisson', mq_pass),
            ):
                if target and target in called:
                    res[sc][mname]['hits'] += 1
                fps = called - true_2
                if fps:
                    res[sc][mname]['fp_screens'] += 1
                    res[sc][mname]['fp_calls'] += len(fps)

    return dict(reps=reps, draws=draws, scenarios=res)


def run_part_b(reps, draws, seed=202602):
    norm4 = le.normalizer(4, tuple(itertools.permutations(range(4))))
    blocks = sym_components()
    pairs = [p for p, _ in blocks]
    keys = sorted(set().union(*(h for _, h in blocks)))
    mat = np.array([[h.get(k, 0) for k in keys] for _, h in blocks], np.int64)
    nb_c = {k: ss.edge_neighbours(k, 4, norm4) for k in keys}
    sq2_c = {k: ss.squares_for(k, 4, norm4)[0] for k in keys}
    target = (1, 7)

    modes = ['null', 'common_only', 'same', 'opposite', 'weak', 'spill', 'half_spill', 'matched_spill', 'matched_plus']
    methods = ['autoseed_sh', 'dir_shoulder', 'orig_slope', 'mult_quasipoisson']
    res = {sc: {m: dict(hits=0, fp_screens=0) for m in methods} for sc in modes}
    rng = np.random.default_rng(seed)

    for _ in range(reps):
        noise = rng.poisson(3, size=(draws + 1, len(blocks)))
        spill = rng.binomial(300000, 0.0001, size=draws + 1)
        partial = rng.binomial(spill, 0.5)
        for mode in modes:
            m = noise.copy()
            if mode != 'null':
                m[0, pairs.index((1, 1))] += 300000
                m[0, pairs.index((7, 7) if mode == 'opposite' else (1, 3))] += 90
            if mode in ('same', 'opposite', 'matched_plus', 'weak'):
                m[0, pairs.index(target)] += 10 if mode == 'weak' else 30
            if mode in ('spill', 'half_spill', 'matched_spill', 'matched_plus'):
                m[0, pairs.index((1, 1))] -= spill[0]
                m[0, pairs.index(target)] += spill[0]
                if mode != 'spill':
                    m[1:, pairs.index(target)] += (partial if mode == 'half_spill' else spill)[1:]
            H = m @ mat
            obs, stats, Z = _stats_from_matrix(H, keys)
            mx = np.maximum(0, Z.max(axis=1))
            maxima1 = np.zeros((5, draws + 1), dtype=np.int64)
            maxima1[0] = mx
            stats1 = dict(stats, groups=np.zeros_like(stats['groups']), strata=1, maxima=maxima1)
            s = dict(zip(keys, Z[0].tolist()))
            gate = {p for p in keys if s[p] > 0 and 20 * int((mx >= s[p]).sum()) <= draws + 1}

            pk, sh, _ = autoseed_screen((), s)
            extra = dir_diagnose((), s, gate)
            as_pass = {p for p in gate if len(p) == 2 and (p in pk or p in sh)}
            ds_pass = as_pass | {e['path'] for e in extra}

            orig_p = _orig_slope_1ebd0da(H, keys, 4, norm4, sq2_c)
            fpk, _ = ss.fixed_size_peaks(s, nb_c)
            orig_pass = {p for p in fpk if len(p) == 2 and 40 * int((mx >= s[p]).sum()) <= draws + 1} | {
                k for k, p in orig_p.items() if len(k) == 2 and p <= 0.05
            }

            peaks_m, recs_m = ss.evaluate_slopes(obs, stats1, 4, norm4, draws, alpha_skirt=0.05)
            mq_pass = {p for p in peaks_m if len(p) == 2 and p in gate} | {
                r['path'] for r in recs_m if len(r['path']) == 2 and r['p'] <= 0.05
            }

            true_2 = set()
            if mode != 'null':
                true_2 |= {(1, 1), (7, 7) if mode == 'opposite' else (1, 3)}
            if mode in ('same', 'opposite', 'matched_plus', 'weak'):
                true_2.add(target)

            for mname, called in (
                ('autoseed_sh', as_pass), ('dir_shoulder', ds_pass),
                ('orig_slope', orig_pass), ('mult_quasipoisson', mq_pass),
            ):
                if target in called:
                    res[mode][mname]['hits'] += 1
                if called - true_2:
                    res[mode][mname]['fp_screens'] += 1

    return dict(reps=reps, draws=draws, modes=res)


def run_part_c(trials=30, draws=199, seed=202603):
    """Real C. elegans degree-preserving rewired connectome:
    (C1) Truly independent global null FWER calibration (fresh hub & 1+draws per trial)
    (C2) Real rewired connectome with planted dominant + rare shoulder motifs embedded directly
         into the adjacency matrix and screened through exact C clique_counts + rewiring!
    """
    norm4 = le.normalizer(4, tuple(itertools.permutations(range(4))))
    a = circuit('worm', 'whole')[0] > 0
    cliques = sorted(le.clique_seeds(a))
    mask = np.zeros_like(a)
    for p in cliques:
        mask[np.ix_(p, p)] = True
    steps = 30 * int(a.sum())
    orders = tuple(itertools.permutations(range(4)))
    emb = [q for p in cliques for q in itertools.permutations(p)]
    rng = np.random.default_rng(seed)

    # C1: Independent null trials
    fp_peaks, fp_mult, fp_orig = 0, 0, 0
    for tr in range(trials):
        hub, _ = ref.shuffle(a, mask, rng, steps)
        obs_g, _ = ref.shuffle(hub, mask, rng, steps)
        obs = clique_counts(obs_g, cliques, 2)
        job = (hub, mask, steps, ref.shuffle, emb, 4, norm4, 2, ref.extend, cliques, orders)
        nulls = le.simulate(job, rng, draws, workers=16)
        keys = sorted(set().union(obs, *nulls))
        H = np.zeros((draws + 1, len(keys)), dtype=np.int64)
        kidx = {k: i for i, k in enumerate(keys)}
        for k, v in obs.items():
            H[0, kidx[k]] = v
        for r, h in enumerate(nulls, 1):
            for k, v in h.items():
                H[r, kidx[k]] = v
        obs_d, stats, Z = _stats_from_matrix(H, keys)
        strata, maxima = stats['strata'], stats['maxima']
        peaks, recs = ss.evaluate_slopes(obs_d, stats, 4, norm4, draws, alpha_skirt=0.05)

        def p_z(k):
            ik = ss._lookup_stats(stats, k)
            z = int(Z[0, kidx[k]])
            return min(1.0, strata * float(np.mean(maxima[int(stats['groups'][ik])] >= z))) if z > 0 else 1.0

        pk_hit = any(p_z(k) <= 0.05 for k in peaks)
        sh_hit = any(r['p'] <= 0.05 for r in recs)
        if pk_hit:
            fp_peaks += 1
        if pk_hit or sh_hit:
            fp_mult += 1
        top_idx = np.argsort(-stats['totals'])[:128]
        top128 = [ss._unpack_key(stats['ukeys'][i]) for i in top_idx]
        sq2_top = {k: ss.squares_for(k, 4, norm4)[0] for k in top128}
        orig_p = _orig_slope_1ebd0da(H, keys, 4, norm4, sq2_top, limit=128)
        if any(p <= 0.05 for p in orig_p.values()) or any(2.0 * p_z(k) <= 0.05 for k in peaks):
            fp_orig += 1

    # C2: Planted rare 2-rival saddle inside real rewired Drosophila connectome (2,952 nodes)
    # where plenty of free nodes allow a clean 250 / 35 / 35 / 25 reciprocal-pair saddle
    # with predicted skirt 35*35/250 = 4.9 << 25!
    af = circuit('fly', 'whole')[0] > 0
    fcliques = sorted(le.clique_seeds(af))
    fmask = np.zeros_like(af)
    for p in fcliques:
        fmask[np.ix_(p, p)] = True
    fsteps = 15 * int(af.sum())
    c2_trials = 5
    c2_lm, c2_sh, c2_orig, c2_mult = 0, 0, 0, 0
    fclique_nodes = set().union(*fcliques)
    ffree = [v for v in range(len(af)) if v not in fclique_nodes]
    fc0 = fcliques[0]
    dom_k = norm4((7, 7 | (1 << 4) | (1 << 9)))
    r1_k = norm4((7, 15 | (1 << 4) | (1 << 9)))
    r2_k = norm4((23, 7 | (1 << 4) | (1 << 9)))
    target_k = norm4((23, 15 | (1 << 4) | (1 << 9)))

    def _wire(g, c0, u, v, x_bits, y_bits):
        for w in (u, v):
            for z in fclique_nodes:
                g[z, w] = False; g[w, z] = False
        for b in range(4):
            if (x_bits >> b) & 1: g[c0[b], u] = True
            if (x_bits >> (b + 4)) & 1: g[u, c0[b]] = True
            if (y_bits >> b) & 1: g[c0[b], v] = True
            if (y_bits >> (b + 5)) & 1: g[v, c0[b]] = True
        g[u, v] = bool((y_bits >> 4) & 1)
        g[v, u] = bool((y_bits >> 9) & 1)

    for tr in range(c2_trials):
        g_base, _ = ref.shuffle(af, fmask, rng, fsteps)
        # 200 dom + 35 r1 + 35 r2 + 25 tgt = 295 pairs = 590 free nodes
        chosen = ffree[:590]
        idx_ch = np.array(chosen)
        g_base[np.ix_(idx_ch, idx_ch)] = False
        for i in range(0, 590, 2):
            u, v = chosen[i], chosen[i + 1]
            if i < 400: _wire(g_base, fc0, u, v, 7, 7 | (1 << 4) | (1 << 9))
            elif i < 470: _wire(g_base, fc0, u, v, 7, 15 | (1 << 4) | (1 << 9))
            elif i < 540: _wire(g_base, fc0, u, v, 23, 7 | (1 << 4) | (1 << 9))
            else: _wire(g_base, fc0, u, v, 23, 15 | (1 << 4) | (1 << 9))
        p_cliques = sorted(le.clique_seeds(g_base))
        p_mask = np.zeros_like(g_base)
        for p in p_cliques: p_mask[np.ix_(p, p)] = True
        p_emb = [q for p in p_cliques for q in itertools.permutations(p)]
        p_steps = 15 * int(g_base.sum())
        hub, _ = ref.shuffle(g_base, p_mask, rng, p_steps)
        obs = clique_counts(g_base, p_cliques, 2)
        job = (hub, p_mask, p_steps, ref.shuffle, p_emb, 4, norm4, 2, ref.extend, p_cliques, orders)
        nulls = le.simulate(job, rng, draws, workers=16)
        keys = sorted(set().union(obs, *nulls))
        H = np.zeros((draws + 1, len(keys)), dtype=np.int64)
        kidx = {k: i for i, k in enumerate(keys)}
        for k, v in obs.items(): H[0, kidx[k]] = v
        for r, h in enumerate(nulls, 1):
            for k, v in h.items(): H[r, kidx[k]] = v
        obs_d, stats, Z = _stats_from_matrix(H, keys)
        strata, maxima = stats['strata'], stats['maxima']
        peaks, recs = ss.evaluate_slopes(obs_d, stats, 4, norm4, draws, alpha_skirt=0.05)
        scores0 = {k: int(Z[0, kidx[k]]) for k in keys}
        it = ss._lookup_stats(stats, target_k)
        p_t = min(1.0, strata * float(np.mean(maxima[int(stats['groups'][it])] >= scores0[target_k]))) if it >= 0 else 1.0
        nb_t = ss.edge_neighbours(target_k, 4, norm4)
        rivals = [q for q in nb_t if scores0.get(q, 0) >= scores0.get(target_k, 0)]
        if target_k in peaks and p_t <= 0.05: c2_lm += 1
        if (target_k in peaks and p_t <= 0.05) or (len(rivals) == 1 and rivals[0] in peaks and scores0[rivals[0]] > scores0[target_k] and p_t <= 0.05): c2_sh += 1
        rec_t = next((r for r in recs if r['path'] == target_k), None)
        if (target_k in peaks and p_t <= 0.05) or (rec_t and rec_t['p'] <= 0.05): c2_mult += 1
        top_idx = np.argsort(-stats['totals'])[:128]
        top128 = [ss._unpack_key(stats['ukeys'][i]) for i in top_idx]
        sq2_top = {k: ss.squares_for(k, 4, norm4)[0] for k in top128}
        orig_p = _orig_slope_1ebd0da(H, keys, 4, norm4, sq2_top, limit=128)
        if (target_k in orig_p and orig_p[target_k] <= 0.05) or (target_k in peaks and 2.0 * p_t <= 0.05): c2_orig += 1

    return dict(
        c1_null=dict(trials=trials, draws=draws, fp_peaks=fp_peaks, fp_mult_slope=fp_mult, fp_orig_slope=fp_orig),
        c2_planted_fly=dict(trials=c2_trials, draws=draws, target=list(target_k),
                            local_max=c2_lm, single_sh=c2_sh, orig_slope=c2_orig, mult_quasipoisson=c2_mult),
    )


def run_part_d(draws=499, seed=731):
    """Quantify limit=128 suppression on real worm whole and fly whole 4-clique root screens."""
    norm4 = le.normalizer(4, tuple(itertools.permutations(range(4))))
    orders = tuple(itertools.permutations(range(4)))
    out = {}
    for animal in ('worm', 'fly'):
        a = circuit(animal, 'whole')[0] > 0
        cliques = sorted(le.clique_seeds(a))
        mask = np.zeros_like(a)
        for p in cliques:
            mask[np.ix_(p, p)] = True
        steps = 30 * int(a.sum())
        emb = [q for p in cliques for q in itertools.permutations(p)]
        rng = np.random.default_rng(seed)
        hub, _ = ref.shuffle(a, mask, rng, steps)
        obs = clique_counts(a, cliques, 2)
        job = (hub, mask, steps, ref.shuffle, emb, 4, norm4, 2, ref.extend, cliques, orders)
        nulls = le.simulate(job, rng, draws, workers=16)
        keys = sorted(set().union(obs, *nulls))
        H = np.zeros((draws + 1, len(keys)), dtype=np.int64)
        kidx = {k: i for i, k in enumerate(keys)}
        for k, v in obs.items():
            H[0, kidx[k]] = v
        for r, h in enumerate(nulls, 1):
            for k, v in h.items():
                H[r, kidx[k]] = v
        obs_d, stats, Z = _stats_from_matrix(H, keys)
        strata, maxima = stats['strata'], stats['maxima']
        order_tot = np.argsort(-stats['totals'])
        rank_of = {ss._unpack_key(stats['ukeys'][idx]): r + 1 for r, idx in enumerate(order_tot)}
        top128 = {ss._unpack_key(stats['ukeys'][idx]) for idx in order_tot[:128]}
        peaks, recs = ss.evaluate_slopes(obs_d, stats, 4, norm4, draws, alpha_skirt=0.05)

        def p_z(k):
            ik = ss._lookup_stats(stats, k)
            z = int(Z[0, kidx[k]])
            return min(1.0, strata * float(np.mean(maxima[int(stats['groups'][ik])] >= z))) if z > 0 else 1.0

        pk_pass = [k for k in peaks if p_z(k) <= 0.05]
        sh_pass = [r for r in recs if r['p'] <= 0.05]
        raw_pass = [k for k in obs_d if p_z(k) <= 0.05]
        out[animal] = dict(
            draws=draws,
            total_distinct_keys=len(stats['ukeys']),
            observed_keys=len(obs_d),
            raw_pass_total=len(raw_pass),
            raw_pass_outside_128=sum(k not in top128 for k in raw_pass),
            peaks_pass_total=len(pk_pass),
            peaks_pass_outside_128=sum(k not in top128 for k in pk_pass),
            peaks_ranks=sorted(rank_of[k] for k in pk_pass),
            shoulders_pass_total=len(sh_pass),
            shoulders_pass_outside_128=sum(r['rank_pooled'] > 128 for r in sh_pass),
            shoulders=[dict(path=list(r['path']), observed=r['observed'], expected=round(r['expected'], 2),
                            excess=round(r['excess'], 2), predicted_skirt=round(r['predicted_skirt'], 2),
                            residual=round(r['residual'], 2), phi_trim=round(r['phi_trim'], 2),
                            p=r['p'], rank_pooled=r['rank_pooled'], model_type=r['model_type'])
                       for r in sh_pass],
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=100)
    ap.add_argument('--draws', type=int, default=199)
    ap.add_argument('--null-trials', type=int, default=30)
    ap.add_argument('--limit-draws', type=int, default=499)
    ap.add_argument('--output', type=Path, default=Path('slope_benchmark.json'))
    args = ap.parse_args()

    t0 = time.time()
    print('Running Part A (asymmetric 4D hypercube)...', flush=True)
    part_a = run_part_a(args.reps, args.draws)
    print(f'Part A done in {time.time() - t0:.1f}s', flush=True)
    for sc, md in part_a['scenarios'].items():
        row = ' | '.join(f"{m[:7]}:H{md[m]['hits']:3d}/F{md[m]['fp_screens']:3d}" for m in md)
        print(f"  {sc:25s} | {row}", flush=True)

    t1 = time.time()
    print('\nRunning Part B (multi_pilot symmetric sink universe)...', flush=True)
    part_b = run_part_b(args.reps, args.draws)
    print(f'Part B done in {time.time() - t1:.1f}s', flush=True)
    for sc, md in part_b['modes'].items():
        row = ' | '.join(f"{m[:7]}:H{md[m]['hits']:3d}/F{md[m]['fp_screens']:3d}" for m in md)
        print(f"  {sc:15s} | {row}", flush=True)

    t2 = time.time()
    print('\nRunning Part C (real rewired C. elegans null & planted)...', flush=True)
    part_c = run_part_c(args.null_trials, args.draws)
    print(f'Part C done in {time.time() - t2:.1f}s: {part_c}', flush=True)

    t3 = time.time()
    print('\nRunning Part D (limit=128 suppression on real worm & fly)...', flush=True)
    part_d = run_part_d(args.limit_draws)
    print(f'Part D done in {time.time() - t3:.1f}s', flush=True)
    for animal, info in part_d.items():
        print(f"  {animal}: raw_pass={info['raw_pass_total']} ({info['raw_pass_outside_128']} >128), "
              f"peaks={info['peaks_pass_total']} ({info['peaks_pass_outside_128']} >128), "
              f"shoulders={info['shoulders_pass_total']} ({info['shoulders_pass_outside_128']} >128)", flush=True)

    payload = dict(
        parameters=dict(reps=args.reps, draws=args.draws, null_trials=args.null_trials, limit_draws=args.limit_draws),
        part_a=part_a, part_b=part_b, part_c=part_c, part_d=part_d,
    )
    args.output.write_text(json.dumps(payload, indent=2) + '\n')
    print(f'\nSaved benchmark to {args.output} (total {time.time() - t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
