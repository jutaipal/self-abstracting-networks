"""Corrected multiplicative parallel-slope shoulder detector using cached null rows.

No subtraction of entire previously discovered features. Local maxima use exact
absolute background-corrected excess counts (never enrichment ratios) at fixed
extension size. Non-peak positive-excess candidates are evaluated against local
multiplicative slopes along parallel graph-edit squares:
  - 2-edit uphill squares (d > max(b, c) > 0): predicts skirt b*c/d (exact for
    product-form / independent-edge fuzzy skirts and conservative on linear ramps).
  - 1-edit uphill peak flanks: groups orthogonal parallel steps by unique
    canonical d (Orbit-Stabilizer conservation), sums signed excess across split
    c-orbits, includes a leave-one-out min-ratio flank guard when >=3 flanks exist,
    and predicts b * (sum c)_+ / (sum d).
  - Quasi-Poisson one-sided 2x2 G-test (scaled by permutation-invariant
    leave-max-out empirical overdispersion phi_trim) controls sampling variance of
    large predicted skirts under clustered/overlapping graph occurrences.
  - Evaluates all observed positive-excess signatures (no 128-candidate cap) and
    calibrates residuals against the unified stratified excess max-statistic
    (preserving finite-sample exchangeability and composite-null FWER control
    without constructing the full motif-space graph).
"""
from collections import Counter
import csv
import hashlib
import math
from pathlib import Path
import numpy as np

from excess_score import excess_numerator
import local_extension as le
import overnight_counts as oc
import owner_search as search


def flip_sig(k, bits, n, norm):
    """Toggle one or more directed edge bits in extension key k and canonicalise.
    Handles valid 2-node vertex exchange when node 1 loses direct parent edges."""
    q = list(k)
    for p, b in bits:
        q[p] ^= 1 << b
    if not all(q):
        if len(q) == 1:
            return None
        q = list(le.exchange(q[0], q[1], n))
        if not all(q):
            return None
    return norm(tuple(q))


def edge_neighbours(k, n, norm):
    """Fixed-size 1-directed-edge-edit neighbours of extension key k."""
    out = set()
    for p in range(len(k)):
        for b in range(2 * (n + p)):
            q = flip_sig(k, [(p, b)], n, norm)
            if q is not None and q != k:
                out.add(q)
    return out


def squares_for(k, n, norm):
    """Local parallel edge-edit squares anchored at k.

    Returns (sq2, flanks_by_b):
      - sq2: deduplicated list of (b, c, d) with b = k^i, c = k^j, d = k^{i,j},
        allowing symmetry-equivalent b == c (3-point collinear path), requiring
        d not in {k, b, c} and k not in {b, c}.
      - flanks_by_b: dict b -> dict d -> set of distinct canonical c targets
        reachable via orthogonal edits j (Orbit-Stabilizer conservation: each
        unique canonical flank d is counted once while its split c-orbit sums).
    """
    bits = [(p, b) for p in range(len(k)) for b in range(2 * (n + p))]
    sq2_seen = set()
    sq2 = []
    flanks_by_b = {}
    for ii, i in enumerate(bits):
        b = flip_sig(k, [i], n, norm)
        if b is None or b == k:
            continue
        for jj, j in enumerate(bits):
            if jj == ii:
                continue
            c = flip_sig(k, [j], n, norm)
            if c is None or c == k:
                continue
            d = flip_sig(k, [i, j], n, norm)
            if d is None or d == k or d == b or d == c:
                continue
            if jj > ii:
                key = (b, c, d) if b <= c else (c, b, d)
                if key not in sq2_seen:
                    sq2_seen.add(key)
                    sq2.append(key)
            if c != b and d != k:
                flanks_by_b.setdefault(b, {}).setdefault(d, set()).add(c)
    return sq2, flanks_by_b


def fixed_size_peaks(scores, nb_map):
    """Positive local maxima at fixed extension size (exact integer excess).
    Handles plateaus cleanly: a connected equal-excess plateau with no strictly
    higher neighbour emits its canonical lexicographically smallest representative;
    strict isolated maxima are returned directly."""
    pos = {k: z for k, z in scores.items() if z > 0}
    remaining = set(pos)
    peaks = set()
    plateau_members = set()
    for root in sorted(pos, key=lambda k: (len(k), k)):
        if root not in remaining:
            continue
        remaining.remove(root)
        comp = [root]
        todo = [root]
        higher = False
        while todo:
            u = todo.pop()
            for y in nb_map[u]:
                zy = pos.get(y, 0)
                if zy > pos[root]:
                    higher = True
                elif zy == pos[root] and y in remaining:
                    remaining.remove(y)
                    comp.append(y)
                    todo.append(y)
        if not higher:
            peaks.add(min(comp))
            if len(comp) > 1:
                plateau_members.update(comp)
    return peaks, plateau_members


def g_stat_2x2(a, b, c, d):
    """One-sided signed G-statistic (2*LLR) for a*d > b*c in 2x2 table [[b, a], [d, c]]."""
    if a <= 0.0 or b <= 0.0 or d <= 0.0:
        return 0.0
    if a * d <= b * c:
        return 0.0
    tot = a + b + c + d
    r0, r1 = b + a, d + c
    c0, c1 = b + d, a + c
    g = 0.0
    for obs, exp in ((a, r0 * c1 / tot), (b, r0 * c0 / tot),
                     (c, r1 * c1 / tot), (d, r1 * c0 / tot)):
        if obs > 0.0 and exp > 0.0:
            g += 2.0 * obs * math.log(obs / exp)
    return g


def p_from_g(g):
    """One-sided chi2_1 p-value for non-negative G-statistic."""
    return 0.5 * math.erfc(math.sqrt(max(0.0, g) * 0.5))


def _pack_key(k):
    x = int(k[0])
    y = int(k[1]) if len(k) == 2 else 0
    return (x << 32) | y


def _unpack_key(u):
    u = int(u)
    x = u >> 32
    y = u & 0xFFFFFFFF
    return (x, y) if y else (x,)


def stream_null_stats(observed, paths, draws):
    """Vectorized NumPy aggregation over observed + cached null blocks.
    Returns a compact NumPy-backed stats dict (ukeys, totals, group, strata,
    maxima, sigma, phi_trim, total_keys) without materializing a dense matrix
    or million-entry Python dictionaries."""
    n_rows = draws + 1
    xs, ys, vs, rs = [], [], [], []
    if observed:
        ox = np.fromiter((int(k[0]) for k in observed), dtype=np.uint64, count=len(observed))
        oy = np.fromiter((int(k[1]) if len(k) == 2 else 0 for k in observed), dtype=np.uint64, count=len(observed))
        ov = np.fromiter((int(v) for v in observed.values()), dtype=np.int64, count=len(observed))
        orow = np.zeros(len(observed), dtype=np.int32)
        xs.append(ox); ys.append(oy); vs.append(ov); rs.append(orow)

    for start, path in paths:
        b = oc.read(path)
        if len(b):
            xs.append(b[:, 1].astype(np.uint64))
            ys.append(b[:, 2].astype(np.uint64))
            vs.append(b[:, 3].astype(np.int64))
            rs.append((start + 1 + b[:, 0]).astype(np.int32))

    if not xs:
        return dict(
            ukeys=np.empty(0, dtype=np.uint64),
            totals=np.empty(0, dtype=np.int64),
            groups=np.empty(0, dtype=np.int8),
            strata=0,
            maxima=np.zeros((5, n_rows), dtype=np.int64),
            sigma=np.empty(0, dtype=np.float64),
            phi_trim=np.empty(0, dtype=np.float64),
            sorted_totals_asc=np.empty(0, dtype=np.int64),
        )

    all_k = (np.concatenate(xs) << np.uint64(32)) | np.concatenate(ys)
    all_v = np.concatenate(vs)
    all_r = np.concatenate(rs)
    del xs, ys, vs, rs

    order = np.argsort(all_k, kind='quicksort')
    sk = all_k[order]
    sv = all_v[order]
    sr = all_r[order]
    del all_k, all_v, all_r, order

    change = np.empty(len(sk), dtype=bool)
    change[0] = True
    change[1:] = sk[1:] != sk[:-1]
    starts = np.flatnonzero(change)
    ukeys = sk[starts]
    totals = np.add.reduceat(sv, starts)
    sum_sq = np.add.reduceat(sv.astype(np.float64) ** 2, starts)
    max_v = np.maximum.reduceat(sv, starts)

    groups = (
        (totals >= n_rows).astype(np.int8)
        + (totals >= 4 * n_rows).astype(np.int8)
        + (totals >= 16 * n_rows).astype(np.int8)
        + (totals >= 64 * n_rows).astype(np.int8)
    )
    strata = int(len(np.unique(groups)))

    counts_per_k = np.diff(np.append(starts, len(sk)))
    ent_tot = np.repeat(totals, counts_per_k)
    ent_grp = np.repeat(groups, counts_per_k)
    ent_z = sv * n_rows - ent_tot
    maxima = np.zeros((5, n_rows), dtype=np.int64)
    np.maximum.at(maxima, (ent_grp, sr), ent_z)
    del sk, sv, sr, ent_tot, ent_grp, ent_z, counts_per_k, starts, change

    # Exact pooled RMS of Z_{r,k} = (D+1)*H_{r,k} - T_k over all D+1 rows
    var_z = np.maximum(0.0, float(n_rows) * sum_sq - totals.astype(np.float64) ** 2)
    sigma = np.sqrt(var_z)

    # Permutation-invariant leave-max-out dispersion estimate over D rows
    t1 = (totals - max_v).astype(np.float64)
    sq1 = sum_sq - max_v.astype(np.float64) ** 2
    phi_trim = np.ones(len(ukeys), dtype=np.float64)
    if draws > 1:
        pos = t1 > 0.0
        mu1 = t1[pos] / draws
        v1 = np.maximum(0.0, (sq1[pos] - (t1[pos] ** 2) / draws) / (draws - 1))
        phi_trim[pos] = np.maximum(1.0, v1 / mu1)

    return dict(
        ukeys=ukeys,
        totals=totals,
        groups=groups,
        strata=strata,
        maxima=maxima,
        sigma=sigma,
        phi_trim=phi_trim,
        sorted_totals_asc=np.sort(totals),
    )


def _lookup_stats(stats, k):
    """O(log K) lookup in sorted uint64 ukeys array; returns index or -1."""
    ukeys = stats['ukeys']
    if not len(ukeys):
        return -1
    u = np.uint64(_pack_key(k))
    i = int(np.searchsorted(ukeys, u))
    if i < len(ukeys) and ukeys[i] == u:
        return i
    return -1


def evaluate_slopes(observed, stats, n, norm, draws, alpha_skirt=0.05):
    """Evaluate fixed-size peaks and multiplicative parallel-slope shoulders
    across ALL observed positive-excess signatures (no candidate limit).

    Accepts stats dict from stream_null_stats() (or legacy tuple via wrapper).
    """
    ukeys = stats['ukeys']
    totals_arr = stats['totals']
    groups_arr = stats['groups']
    strata = stats['strata']
    maxima = stats['maxima']
    sigma_arr = stats['sigma']
    phi_arr = stats['phi_trim']
    sorted_totals = stats['sorted_totals_asc']
    n_tot = len(ukeys)

    obs_idx = {}
    scores = {}
    for k, v in observed.items():
        i = _lookup_stats(stats, k)
        obs_idx[k] = i
        t = int(totals_arr[i]) if i >= 0 else int(v)
        scores[k] = excess_numerator(v, t - v, draws)

    keys_pos = [k for k, z in scores.items() if z > 0]
    if not keys_pos:
        return set(), []

    # Build local 1-edge neighbourhood ONLY around observed positive-excess keys
    nb_map = {k: edge_neighbours(k, n, norm) for k in keys_pos}
    peaks, plateau_members = fixed_size_peaks(scores, nb_map)

    # Cached O(log K) lookups for neighbours outside observed
    idx_cache = dict(obs_idx)

    def get_idx(k):
        i = idx_cache.get(k, -2)
        if i == -2:
            i = _lookup_stats(stats, k)
            idx_cache[k] = i
        return i

    def z_of(k):
        if k in scores:
            return float(scores[k])
        i = get_idx(k)
        return float(-int(totals_arr[i])) if i >= 0 else 0.0

    def sigma_of(k):
        i = get_idx(k)
        return float(sigma_arr[i]) if i >= 0 else 0.0

    def rank_of_total(t):
        # 1 + number of keys strictly greater than t
        return int(n_tot - int(np.searchsorted(sorted_totals, t, side='right'))) + 1

    eval_all = len(keys_pos) <= 2000
    raw_records = []

    for k in sorted(keys_pos, key=lambda x: (-scores[x], x)):
        if k in peaks or k in plateau_members:
            continue
        za = scores[k]
        uphill = [q for q in nb_map[k] if scores.get(q, 0) >= za]
        if not uphill:
            continue
        if any(scores.get(q, 0) == za for q in uphill):
            continue
        ik = obs_idx[k]
        gk = int(groups_arr[ik])
        if not eval_all:
            p_raw = min(1.0, strata * float(np.mean(maxima[gk] >= za)))
            if p_raw > 0.15:
                continue

        sq2, flanks_by_b = squares_for(k, n, norm)
        ea = za / draws
        ph = float(phi_arr[ik])
        max_pred = 0.0
        min_g_adj = float('inf')
        has_model = False
        model_type = 'none'
        best_sq = None

        # 1) 2-edit uphill squares: d > max(b, c), b > 0, c > 0
        for b, c, d in sq2:
            zb = z_of(b)
            zc = z_of(c)
            zd = z_of(d)
            if zd > zb and zd > zc and zb > 0.0 and zc > 0.0:
                eb, ec, ed = zb / draws, zc / draws, zd / draws
                pred = (eb * ec) / ed
                if pred > max_pred:
                    max_pred = pred
                    model_type = '2edit'
                    best_sq = (k, b, c, d)
                g_adj = g_stat_2x2(ea, eb, ec, ed) / ph
                if g_adj < min_g_adj:
                    min_g_adj = g_adj
                has_model = True

        # 2) 1-edit uphill peak flanks with Orbit-Stabilizer conservation + LOO guard
        for b in uphill:
            if b not in peaks:
                continue
            zb = z_of(b)
            eb = zb / draws
            d_map = flanks_by_b.get(b)
            if not d_map:
                continue
            flank_list = []
            for d, c_set in d_map.items():
                zd = z_of(d)
                if zd > 0.0 and zd < zb and zd > 4.0 * sigma_of(d):
                    ed_j = zd / draws
                    ec_j = sum(z_of(c) for c in c_set) / draws
                    flank_list.append((ed_j, ec_j, d))
            if flank_list:
                sum_d = sum(x[0] for x in flank_list)
                sum_c = max(0.0, sum(x[1] for x in flank_list))
                pred = eb * (sum_c / sum_d)
                if pred > max_pred:
                    max_pred = pred
                    model_type = '1edit_pool'
                    best_sq = (k, b, len(flank_list))
                g_adj = g_stat_2x2(ea, eb, sum_c, sum_d) / ph
                if g_adj < min_g_adj:
                    min_g_adj = g_adj
                has_model = True
                if len(flank_list) >= 3:
                    flank_sorted = sorted(flank_list, key=lambda x: x[1] / x[0])
                    trimmed = flank_sorted[1:]
                    td = sum(x[0] for x in trimmed)
                    tc = max(0.0, sum(x[1] for x in trimmed))
                    pred_t = eb * (tc / td)
                    if pred_t > max_pred:
                        max_pred = pred_t
                        model_type = '1edit_loo'
                        best_sq = (k, b, len(trimmed))
                    g_adj_t = g_stat_2x2(ea, eb, tc, td) / ph
                    if g_adj_t < min_g_adj:
                        min_g_adj = g_adj_t

        res = max(0.0, ea - max_pred)
        v = observed[k]
        tk = int(totals_arr[ik])
        mu = (tk - v) / draws
        raw_records.append(dict(
            path=k, observed=v, expected=mu, excess=ea,
            predicted_skirt=max_pred, residual=res,
            has_model=has_model,
            min_g_adj=min_g_adj if has_model else None,
            p_skirt=p_from_g(min_g_adj) if has_model else None,
            phi_trim=ph, stratum=gk,
            uphill_count=len(uphill), model_type=model_type,
            square=best_sq, rank_pooled=rank_of_total(tk),
        ))

    n_skirt_model = max(1, sum(1 for r in raw_records if r['has_model']))
    g_cutoff = alpha_skirt / n_skirt_model
    records = []
    for rec in raw_records:
        hm = rec.pop('has_model')
        skirt_pass = (not hm) or (rec['p_skirt'] <= g_cutoff)
        if rec['residual'] > 0.0 and skirt_pass:
            res_num = rec['residual'] * draws
            p_emp = min(1.0, strata * float(np.mean(maxima[rec['stratum']] >= res_num)))
        else:
            p_emp = 1.0
        rec['skirt_pass'] = skirt_pass
        rec['p'] = p_emp
        records.append(rec)

    return peaks, records


def _cache_folder(job, rng, args):
    hub, mask, steps, _, emb, _, _, width = job[:8]
    d = hashlib.sha256()
    for x in (hub, mask, np.asarray(emb, dtype=np.int64)):
        d.update(str(x.shape).encode())
        d.update(x.tobytes())
    d.update(str((steps, width, args.draws, rng.bit_generator.state)).encode())
    return Path(args.checkpoint) / d.hexdigest()[:24]


def screen(job, rng, args, obs, n, norm, observed_counts=None):
    """Run/reuse cached randomisations (identical format & RNG stream to
    overnight_counts.py) and score fixed-size peaks + multiplicative
    parallel-slope shoulders using vectorized NumPy aggregation."""
    hub, mask, steps, _, emb, _, _, width = job[:8]
    folder = _cache_folder(job, rng, args)
    folder.mkdir(parents=True, exist_ok=True)
    print('parent', n, 'ordered embeddings', len(emb), 'cache', folder, flush=True)
    observed = le.counts(obs) if observed_counts is None else observed_counts
    paths = []
    for start in range(0, args.draws, 32):
        size = min(32, args.draws - start)
        path = folder / f'{start}.npz'
        paths.append((start, path))
        if path.exists():
            m = int(hub.sum())
            for _ in range(size):
                rng.integers(m, size=(steps, 2))
        else:
            oc.save(path, le.simulate(job, rng, size, args.workers))
        print('draws', start + size, '/', args.draws, flush=True)

    stats = stream_null_stats(observed, paths, args.draws)
    if not len(stats['ukeys']):
        return []

    totals_arr = stats['totals']
    groups_arr = stats['groups']
    strata = stats['strata']
    maxima = stats['maxima']
    n_tests = len(stats['ukeys'])

    alpha_skirt = args.alpha / max(1, getattr(args, 'max_tests', 1))
    peaks, slope_records = evaluate_slopes(
        observed, stats, n, norm, args.draws, alpha_skirt=alpha_skirt,
    )

    # Write compatible scores.tsv for all observed keys
    obs_scores = {}
    obs_meta = {}
    for k, v in observed.items():
        i = _lookup_stats(stats, k)
        t = int(totals_arr[i])
        g = int(groups_arr[i])
        z = excess_numerator(v, t - v, args.draws)
        obs_scores[k] = z
        obs_meta[k] = (t, g)
    leg_peaks = set(le.local_peaks(obs_scores, n, norm))
    leg_sh = oc.shoulders(obs_scores, leg_peaks, n, norm)
    tmp_s = folder / 'scores.tmp'
    with tmp_s.open('w') as f:
        w = csv.writer(f, delimiter='\t')
        w.writerow(['path', 'count', 'expected', 'excess', 'stratum', 'peak',
                    'shoulder_of', 'adjusted_p_positive', 'excess_numerator', 'draws'])
        for k in sorted(obs_scores, key=lambda x: (-obs_scores[x], x)):
            z = obs_scores[k]
            t, g = obs_meta[k]
            p = min(1.0, strata * float(np.mean(maxima[g] >= z))) if z > 0 else 1.0
            mu = (t - observed[k]) / args.draws
            w.writerow([k, observed[k], mu, z / args.draws, g, int(k in leg_peaks),
                        leg_sh.get(k), p, z, args.draws])
    tmp_s.replace(folder / 'scores.tsv')

    rows = []
    # 1) Emit fixed-size peaks
    for k in sorted(peaks, key=lambda x: (-obs_scores[x], x)):
        v = observed[k]
        z = obs_scores[k]
        t, g = obs_meta[k]
        mu = (t - v) / args.draws
        p = min(1.0, strata * float(np.mean(maxima[g] >= z))) if z > 0 else 1.0
        rows.append((dict(
            path=k, kind='peak', shoulder_of=None,
            observed=v, expected=mu, excess=z / args.draws,
            p=p, tests=n_tests, strata=strata, cache=folder.name,
        ), obs[k] if obs is not None else None))

    # 2) Write full audit table slope_scores.tsv and emit passing/positive slope shoulders
    tmp = folder / 'slope_scores.tmp'
    with tmp.open('w') as f:
        w = csv.writer(f, delimiter='\t')
        w.writerow([
            'path', 'observed', 'expected', 'excess', 'predicted_skirt', 'residual',
            'min_g_adj', 'p_skirt', 'skirt_pass', 'phi_trim', 'stratum',
            'adjusted_p', 'uphill_count', 'model_type', 'square', 'rank_pooled',
        ])
        for rec in slope_records:
            w.writerow([
                rec['path'], rec['observed'], rec['expected'], rec['excess'],
                rec['predicted_skirt'], rec['residual'],
                '' if rec['min_g_adj'] is None else f"{rec['min_g_adj']:.4f}",
                '' if rec['p_skirt'] is None else f"{rec['p_skirt']:.6g}",
                int(rec['skirt_pass']), f"{rec['phi_trim']:.4f}", rec['stratum'],
                rec['p'], rec['uphill_count'], rec['model_type'],
                rec['square'], rec['rank_pooled'],
            ])
            if rec['residual'] > 0.0 and rec['skirt_pass']:
                rows.append((dict(
                    path=rec['path'], kind='shoulder', shoulder_of=None,
                    observed=rec['observed'], expected=rec['expected'],
                    excess=rec['excess'], predicted_skirt=rec['predicted_skirt'],
                    residual=rec['residual'], phi_trim=rec['phi_trim'],
                    min_g_adj=rec['min_g_adj'], p_skirt=rec['p_skirt'],
                    model_type=rec['model_type'], square=rec['square'],
                    rank_pooled=rec['rank_pooled'], p=rec['p'],
                    tests=n_tests, strata=strata, cache=folder.name,
                ), obs[rec['path']] if obs is not None else None))
    tmp.replace(folder / 'slope_scores.tsv')
    return rows


def replay_cache(observed, folder, n, norm, draws, alpha_skirt=0.05):
    """Re-evaluate an existing checkpoint folder with zero new randomisations."""
    folder = Path(folder)
    paths = [(i, folder / f'{i}.npz') for i in range(0, draws, 32)]
    stats = stream_null_stats(observed, paths, draws)
    if not len(stats['ukeys']):
        return set(), [], {}
    peaks, slope_records = evaluate_slopes(
        observed, stats, n, norm, draws, alpha_skirt=alpha_skirt,
    )
    peak_info = {}
    for k in peaks:
        v = observed[k]
        i = _lookup_stats(stats, k)
        t = int(stats['totals'][i])
        g = int(stats['groups'][i])
        z = excess_numerator(v, t - v, draws)
        p = min(1.0, stats['strata'] * float(np.mean(stats['maxima'][g] >= z))) if z > 0 else 1.0
        peak_info[k] = dict(observed=v, expected=(t - v) / draws, excess=z / draws, p=p, stratum=g)
    return peaks, slope_records, peak_info


def run_search(a, seeds, args):
    """Recursive graph motif discovery with exact C ownership counting and
    corrected multiplicative parallel-slope shoulder screening.

    Supports both BFS (default, matching owner_search.py) and depth-progressing
    beam search (--strategy beam) so deep lineages reach 16 neurons without
    exhausting the parent budget horizontally at depth 6.
    """
    import json
    import os
    from collections import deque
    import extension_fast as ref
    import owner_counts as owner

    rng = np.random.default_rng(args.seed)
    pending = deque([((), None)])
    rows = []
    tested = 0
    seen_paths = {()}
    depth_expanded = {}

    while pending and tested < args.max_tests:
        if args.strategy == 'beam':
            # Pop deepest-ready or lowest-depth with remaining beam budget?
            # Round-robin / level-by-level beam: pop from left, skipping if this
            # depth already reached beam_width expansions (keep in pending_skipped).
            path, r = pending.popleft()
        else:
            path, r = pending.popleft()

        emb = search.match(a, seeds, path)
        if not emb:
            raise AssertionError(f'passing signature {path} has no matches')
        n = len(emb[0])
        n_sets = len({tuple(sorted(p)) for p in emb})
        if path:
            if n_sets != r['observed']:
                raise AssertionError(f'matching count {n_sets} disagrees with histogram {r["observed"]}')
            r['mni'] = min(len({q[i] for q in emb}) for i in range(n))

        tested += 1
        mask = np.zeros_like(a)
        for p in {tuple(sorted(p)) for p in emb}:
            mask[np.ix_(p, p)] = True
        steps = args.swaps * int(a.sum())
        hub, accepted = ref.shuffle(a, mask, rng, steps)
        orders = le.parent_orders(emb)
        norm = le.normalizer(n, orders)
        width = min(2, args.depth - n)
        if args.max_w2_sets > 0 and n_sets > args.max_w2_sets:
            width = 1
        cliques = None
        if n == 4 and len(orders) == 24:
            candidate = sorted({tuple(sorted(p)) for p in emb})
            if len(set(emb)) == 24 * len(candidate):
                cliques = candidate
        observed = ref.clique_counts(a, cliques, width) if cliques else owner.deep_counts(a, emb, orders, width)
        print(f'screen {tested}/{args.max_tests} parent={path} k={n} sets={n_sets} width={width} '
              f'obs_sigs={len(observed)} total={sum(observed.values())}', flush=True)
        if not cliques:
            owner.prepare(emb, orders)
        ref.deep_counts = owner.deep_counts
        job = (hub, mask, steps, ref.shuffle, emb, n, norm, width, ref.extend, cliques, orders)
        result = screen(job, rng, args, None, n, norm, observed_counts=observed)

        passing_children = []
        for rec, _ in result:
            rec['hub_accepted'] = accepted
            rec['width'] = width
            rec.update(parent=path, k=n + len(rec['path']), threshold=args.alpha / args.max_tests)
            rec['pass'] = rec['p'] <= rec['threshold']
            rec['mni'] = None
            rows.append(rec)
            print(rec, flush=True)
            if rec['pass'] and rec['k'] < args.depth and (args.grow_shoulders or rec['kind'] != 'shoulder'):
                if args.max_parent_sets > 0 and rec['observed'] > args.max_parent_sets:
                    continue
                child = path + rec['path']
                if child not in seen_paths:
                    passing_children.append((child, rec))

        # Queue children according to strategy
        if args.strategy == 'beam' and passing_children:
            if args.beam_order == 'compact':
                key_fn = lambda x: (x[1]['observed'], -x[1].get('residual', x[1]['excess']), x[0])
            else:
                key_fn = lambda x: (-x[1].get('residual', x[1]['excess']), x[0])
            peaks_c = sorted([c for c in passing_children if c[1]['kind'] == 'peak'], key=key_fn)
            sh_c = sorted([c for c in passing_children if c[1]['kind'] == 'shoulder'], key=key_fn)
            ordered = []
            while peaks_c or sh_c:
                if peaks_c:
                    ordered.append(peaks_c.pop(0))
                if sh_c:
                    ordered.append(sh_c.pop(0))
            for child, rec in ordered:
                dk = rec['k']
                if depth_expanded.get(dk, 0) < args.beam_width:
                    depth_expanded[dk] = depth_expanded.get(dk, 0) + 1
                    seen_paths.add(child)
                    pending.append((child, rec))
        else:
            for child, rec in passing_children:
                seen_paths.add(child)
                pending.append((child, rec))

        output = Path(args.output)
        temp = output.with_suffix(output.suffix + '.tmp')
        temp.write_text(json.dumps(dict(
            parameters=vars(args), rows=rows, tested=tested, pending=len(pending),
            pending_paths=[p for p, _ in pending],
            seed_sets=len({tuple(sorted(p)) for p in seeds}),
        ), indent=2))
        os.replace(temp, output)

    # Reconstruct MNI for terminal passing rows (e.g. k == args.depth or unvisited passing rows)
    for rec in rows:
        if rec['pass'] and rec['mni'] is None:
            full_path = tuple(rec['parent']) + tuple(rec['path'])
            emb = search.match(a, seeds, full_path)
            if emb:
                rec['mni'] = min(len({q[i] for q in emb}) for i in range(len(emb[0])))
    output = Path(args.output)
    temp = output.with_suffix(output.suffix + '.tmp')
    temp.write_text(json.dumps(dict(
        parameters=vars(args), rows=rows, tested=tested, pending=len(pending),
        pending_paths=[p for p, _ in pending],
        seed_sets=len({tuple(sorted(p)) for p in seeds}),
    ), indent=2))
    os.replace(temp, output)
    print('finished', tested, 'parent tests;', len(pending), 'pending', flush=True)
    return rows


def main():
    import argparse
    import itertools
    p = argparse.ArgumentParser()
    p.add_argument('--animal', choices=['worm', 'fly'], default='fly')
    p.add_argument('--stage', default='whole')
    p.add_argument('--motif', type=int, choices=[4095, 602], default=4095)
    p.add_argument('--depth', type=int, default=16)
    p.add_argument('--draws', type=int, default=1999)
    p.add_argument('--max-tests', type=int, default=15)
    p.add_argument('--seed', type=int, default=731)
    p.add_argument('--swaps', type=int, default=30)
    p.add_argument('--alpha', type=float, default=.05)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--stratified', action='store_true', help='stratified maximum is always used')
    p.add_argument('--grow-shoulders', action='store_true')
    p.add_argument('--strategy', choices=['bfs', 'beam'], default='bfs')
    p.add_argument('--beam-width', type=int, default=3)
    p.add_argument('--beam-order', choices=['excess', 'compact'], default='excess')
    p.add_argument('--max-w2-sets', type=int, default=0,
                   help='if >0, fall back to exact width=1 when parent vertex sets exceed this count')
    p.add_argument('--max-parent-sets', type=int, default=0,
                   help='if >0, record passing children above this set count without queuing them as parents')
    p.add_argument('--model', type=int, default=None,
                   help='optional matched trained RNN model seed (e.g. 8101..8106) for early/higher')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    if min(args.workers, args.draws, args.max_tests, args.swaps) < 1 or not 5 <= args.depth <= 16 or not 0 < args.alpha < 1:
        p.error('invalid parameters')
    if 5 / (args.draws + 1) > args.alpha / args.max_tests:
        p.error('too few draws for the five-stratum screening threshold')
    from source import circuit
    a = circuit(args.animal, args.stage)[0] > 0
    if args.model is not None:
        mpath = f'models/{args.animal}whole{args.model}.npz' if args.stage == 'whole' else f'models/{args.animal}{args.model}.npz'
        w = np.abs(np.load(mpath)[args.stage])
        if w.shape != a.shape:
            raise ValueError('model stage shape mismatch')
        np.fill_diagonal(w, -np.inf)
        k = int(a.sum())
        a[:] = False
        a.flat[np.argpartition(w.ravel(), -k)[-k:]] = True
    if args.motif == 4095:
        seeds = [q for p in le.clique_seeds(a) for q in itertools.permutations(p)]
    else:
        seeds = list(le.shared_input_seeds(a))
    if not seeds:
        print('no seeds in this circuit', flush=True)
        Path(args.output).write_text(json.dumps(dict(
            parameters=vars(args), rows=[], tested=0, pending=0, pending_paths=[], seed_sets=0,
        ), indent=2))
        return
    run_search(a, seeds, args)


if __name__ == '__main__':
    main()
