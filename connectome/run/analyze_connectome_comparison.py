"""Biological & ANN comparative analysis, topology/cell-type/hemisphere audit,
and fresh-seed confirmatory validation of exploratory recursive discoveries.

Run from connectome/run after discovery jobs finish:
  python3 analyze_connectome_comparison.py --output connectome_comparison_summary.json
"""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import numpy as np

import extension_fast as ref
from graph_autoseed import decode as decode_4095, key as iso_key
import local_extension as le
import owner_counts as owner
import owner_search as search
from source import circuit


def decode_motif(path, motif=4095):
    """Return adjacency bitmask rows (tuple of ints) for a motif path from 4095 or 602."""
    if motif == 4095:
        return decode_4095(path)
    # 602: (i=0, u=1, j=2, v=3): 0<->2, 1->0, 1->2, 3->0
    g = [1 << 2, (1 << 0) | (1 << 2), 1 << 0, 1 << 0]
    for s in path:
        n = len(g)
        for i in range(n):
            g[i] |= ((s >> i) & 1) << n
        g.append(s >> n)
    return tuple(g)


def topology_metrics(g):
    """Compute structural metrics of a directed motif graph g (tuple of bitmask rows)."""
    n = len(g)
    edges = sum(r.bit_count() for r in g)
    recip = 0
    for i in range(n):
        for j in range(i + 1, n):
            if ((g[i] >> j) & 1) and ((g[j] >> i) & 1):
                recip += 1
    # Check for directed 3-cycles and non-seed recurrent cycles
    # Reachability via Warshall to count strongly connected components
    reach = list(g)
    for k in range(n):
        for i in range(n):
            if (reach[i] >> k) & 1:
                reach[i] |= reach[k]
    scc_sizes = []
    seen = set()
    for i in range(n):
        if i in seen:
            continue
        comp = {i}
        for j in range(n):
            if ((reach[i] >> j) & 1) and ((reach[j] >> i) & 1):
                comp.add(j)
        seen.update(comp)
        scc_sizes.append(len(comp))
    max_scc = max(scc_sizes) if scc_sizes else 0
    return dict(
        k=n,
        edges=edges,
        density=round(edges / (n * (n - 1)), 4) if n > 1 else 0.0,
        reciprocal_pairs=recip,
        max_scc=max_scc,
        nontrivial_sccs=sum(1 for s in scc_sizes if s > 1),
    )


def inspect_embeddings(a, labels, sides, seeds, path, motif=4095):
    emb = search.match(a, seeds, path)
    if not emb:
        return None
    k = len(emb[0])
    sets = {tuple(sorted(p)) for p in emb}
    role_nodes = [sorted({q[i] for q in emb}) for i in range(k)]
    mni = min(len(rn) for rn in role_nodes)
    obligatory = [i for i, rn in enumerate(role_nodes) if len(rn) == 1]
    role_top_types = []
    for rn in role_nodes:
        c = Counter(str(labels[v]) for v in rn)
        role_top_types.append(c.most_common(2))
    # Hemisphere composition across matched vertex sets
    left_only = 0
    right_only = 0
    bilateral = 0
    other = 0
    for s in sets:
        sd = {str(sides[v]) for v in s}
        has_l = ('left_id' in sd) or ('L' in sd)
        has_r = ('right_id' in sd) or ('R' in sd)
        if has_l and not has_r:
            left_only += 1
        elif has_r and not has_l:
            right_only += 1
        elif has_l and has_r:
            bilateral += 1
        else:
            other += 1
    g = decode_motif(path, motif=motif)
    return dict(
        path=list(path),
        k=k,
        unique_sets=len(sets),
        ordered_embeddings=len(emb),
        mni=mni,
        role_distinct_counts=[len(rn) for rn in role_nodes],
        obligatory_roles=obligatory,
        role_top_types=role_top_types,
        hemisphere=dict(left_only=left_only, right_only=right_only, bilateral=bilateral, other=other),
        topology=topology_metrics(g),
    )


def summarize_json(path):
    p = Path(path)
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    rows = d['rows']
    passing = [r for r in rows if r.get('pass')]
    max_k_pass = max((r['k'] for r in passing), default=0)
    peaks = [r for r in passing if r['kind'] == 'peak']
    shoulders = [r for r in passing if r['kind'] == 'shoulder']
    outside_128 = [r for r in shoulders if r.get('rank_pooled', 0) > 128]
    return dict(
        file=p.name,
        parameters=d['parameters'],
        seed_sets=d['seed_sets'],
        tested=d['tested'],
        pending=d['pending'],
        passing_total=len(passing),
        passing_peaks=len(peaks),
        passing_shoulders=len(shoulders),
        passing_shoulders_outside_128=len(outside_128),
        max_k_pass=max_k_pass,
        passing_by_k=dict(sorted(Counter(r['k'] for r in passing).items())),
    )


def confirmatory_validate_fixed_targets(animal, stage, motif, target_specs, draws=499, seed=99991, workers=16):
    """Independent confirmatory validation on pre-specified (parent, step) targets
    using a fresh RNG seed and independent rewiring draws (no adaptive selection).
    Computes exact single-target conditional p-value and Bonferroni-adjusted p over
    the fixed target panel."""
    a, labels, sides = circuit(animal, stage)
    ab = a > 0
    if motif == 4095:
        seeds = [q for p in le.clique_seeds(ab) for q in itertools.permutations(p)]
    else:
        seeds = list(le.shared_input_seeds(ab))
    rng = np.random.default_rng(seed)
    n_targets = len(target_specs)
    out = []
    # Group targets by (parent, width) so each parent's confirmatory draws run once
    by_parent = {}
    for spec in target_specs:
        parent = tuple(spec['parent'])
        step = tuple(spec['step'])
        by_parent.setdefault((parent, len(step)), []).append(spec)

    for (parent, width), specs in by_parent.items():
        emb = search.match(ab, seeds, parent)
        n = len(emb[0])
        mask = np.zeros_like(ab)
        for p in {tuple(sorted(p)) for p in emb}:
            mask[np.ix_(p, p)] = True
        steps = 30 * int(ab.sum())
        hub, accepted = ref.shuffle(ab, mask, rng, steps)
        orders = le.parent_orders(emb)
        norm = le.normalizer(n, orders)
        cliques = None
        if n == 4 and len(orders) == 24:
            cand = sorted({tuple(sorted(p)) for p in emb})
            if len(set(emb)) == 24 * len(cand):
                cliques = cand
        obs = ref.clique_counts(ab, cliques, width) if cliques else owner.deep_counts(ab, emb, orders, width)
        if not cliques:
            owner.prepare(emb, orders)
        ref.deep_counts = owner.deep_counts
        job = (hub, mask, steps, ref.shuffle, emb, n, norm, width, ref.extend, cliques, orders)
        nulls = le.simulate(job, rng, draws, workers=workers)
        for spec in specs:
            step = tuple(spec['step'])
            v_obs = int(obs.get(step, 0))
            null_vals = np.array([int(h.get(step, 0)) for h in nulls], dtype=np.int64)
            mu = float(null_vals.mean())
            sd = float(null_vals.std(ddof=1)) if len(null_vals) > 1 else 0.0
            p_raw = float((1 + int(np.sum(null_vals >= v_obs))) / (draws + 1))
            p_bonf = min(1.0, n_targets * p_raw)
            emb_info = inspect_embeddings(ab, labels, sides, seeds, parent + step, motif=motif)
            out.append(dict(
                label=spec.get('label', str(parent + step)),
                parent=list(parent),
                step=list(step),
                k=n + len(step),
                kind=spec.get('kind', ''),
                observed=v_obs,
                confirm_expected=round(mu, 4),
                confirm_sd=round(sd, 4),
                confirm_max_null=int(null_vals.max()),
                confirm_excess=round(v_obs - mu, 2),
                confirm_p_raw=p_raw,
                confirm_p_bonf=p_bonf,
                draws=draws,
                seed=seed,
                embedding_audit=emb_info,
            ))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, default=Path('connectome_comparison_summary.json'))
    ap.add_argument('--confirm-draws', type=int, default=499)
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()

    # 1. Collect all discovery summaries
    json_files = [
        'fly_slope16.json', 'fly_slope16_compact.json', 'fly_slope16_deep.json', 'fly_slope16_spine.json',
        'fly_early_602.json', 'fly_early_602_deep16.json', 'fly_early_602_beam3.json',
        'worm_slope16.json', 'worm_higher_4095.json', 'worm_higher_602.json', 'worm_whole_602.json',
    ] + [f'worm_higher_602_m{m}.json' for m in range(8101, 8107)] \
      + [f'worm_whole_602_m{m}.json' for m in range(8101, 8107)] \
      + [f'fly_early_602_m{m}.json' for m in range(8101, 8107)]

    summaries = {}
    for fn in json_files:
        s = summarize_json(fn)
        if s is not None:
            summaries[fn] = s

    # 2. Detailed biological embedding audit of key passing Drosophila & Worm lineages
    a_fly, lab_fly, side_fly = circuit('fly', 'whole')
    ab_fly = a_fly > 0
    fly_seeds = [q for p in le.clique_seeds(ab_fly) for q in itertools.permutations(p)]

    fly_passing_paths = {}
    for fn in ('fly_slope16.json', 'fly_slope16_compact.json', 'fly_slope16_deep.json', 'fly_slope16_spine.json'):
        p = Path(fn)
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        for r in d['rows']:
            if r.get('pass'):
                full = tuple(r['parent']) + tuple(r['path'])
                if full not in fly_passing_paths:
                    fly_passing_paths[full] = dict(
                        source=fn, parent=r['parent'], step=r['path'], kind=r['kind'],
                        observed=r['observed'], expected=r['expected'], excess=r['excess'],
                        p=r['p'], rank_pooled=r.get('rank_pooled'),
                        predicted_skirt=r.get('predicted_skirt'), min_g_adj=r.get('min_g_adj'),
                    )

    fly_audit = []
    for full, meta in sorted(fly_passing_paths.items(), key=lambda x: (len(x[0]), -x[1]['observed'])):
        if meta['observed'] > 100000:
            # Record topology without enumerating >100k sets
            g = decode_motif(full, motif=4095)
            info = dict(path=list(full), k=len(g), unique_sets=meta['observed'],
                        mni=None, topology=topology_metrics(g), note='skipped_emb_over_100k')
            info.update(meta)
            fly_audit.append(info)
            continue
        info = inspect_embeddings(ab_fly, lab_fly, side_fly, fly_seeds, full, motif=4095)
        if info:
            info.update(meta)
            fly_audit.append(info)

    # Audit fly early 602 deep lineages (up to k=9, bilateral hemisphere check!)
    a_fe, lab_fe, side_fe = circuit('fly', 'early')
    ab_fe = a_fe > 0
    fe_seeds = list(le.shared_input_seeds(ab_fe))
    fe_passing = {}
    for fn in ('fly_early_602.json', 'fly_early_602_deep16.json', 'fly_early_602_beam3.json'):
        p = Path(fn)
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        for r in d['rows']:
            if r.get('pass'):
                full = tuple(r['parent']) + tuple(r['path'])
                if full not in fe_passing:
                    fe_passing[full] = dict(
                        source=fn, parent=r['parent'], step=r['path'], kind=r['kind'],
                        observed=r['observed'], expected=r['expected'], excess=r['excess'], p=r['p'],
                    )
    fly_early_audit = []
    for full, meta in sorted(fe_passing.items(), key=lambda x: (len(x[0]), -x[1]['observed'])):
        info = inspect_embeddings(ab_fe, lab_fe, side_fe, fe_seeds, full, motif=602)
        if info:
            info.update(meta)
            fly_early_audit.append(info)

    # Audit worm whole 4095 & 602 and worm higher 602
    a_w, lab_w, side_w = circuit('worm', 'whole')
    ab_w = a_w > 0
    w_seeds4095 = [q for p in le.clique_seeds(ab_w) for q in itertools.permutations(p)]
    w_seeds602 = list(le.shared_input_seeds(ab_w))
    worm_audit = [
        inspect_embeddings(ab_w, lab_w, side_w, w_seeds4095, (3, 7), motif=4095),
        inspect_embeddings(ab_w, lab_w, side_w, w_seeds602, (5,), motif=602),
    ]
    a_wh, lab_wh, side_wh = circuit('worm', 'higher')
    wh_seeds602 = list(le.shared_input_seeds(a_wh > 0))
    for path in ((1, 549), (5, 545)):
        worm_audit.append(inspect_embeddings(a_wh > 0, lab_wh, side_wh, wh_seeds602, path, motif=602))

    # 3. Fresh-seed independent confirmatory validation on fixed exploratory discoveries
    confirm_targets = [
        dict(label='fly_k6_peak_(7,15)', parent=[], step=[7, 15], kind='peak'),
        dict(label='fly_k6_shoulder_(112,224)', parent=[], step=[112, 224], kind='shoulder'),
        dict(label='fly_k7_shoulder_(7,15,3648)', parent=[7, 15], step=[3648], kind='shoulder'),
        dict(label='fly_k7_shoulder_(48,224,55)', parent=[48, 224], step=[55], kind='shoulder'),
        dict(label='fly_k8_peak_(7,15,3648,67)', parent=[7, 15, 3648], step=[67], kind='peak'),
        dict(label='fly_k9_peak_(7,15,3648,67,47104)', parent=[7, 15, 3648, 67], step=[47104], kind='peak'),
        dict(label='fly_k10_shoulder_(7,15,3648,67,47104,326)', parent=[7, 15, 3648, 67, 47104], step=[326], kind='shoulder'),
        dict(label='fly_k11_peak_(7,15,3648,67,47104,326,7168)', parent=[7, 15, 3648, 67, 47104, 326], step=[7168], kind='peak'),
    ]
    print(f'Running fresh-seed confirmatory validation on {len(confirm_targets)} fixed fly whole targets...', flush=True)
    confirm_fly = confirmatory_validate_fixed_targets(
        'fly', 'whole', 4095, confirm_targets, draws=args.confirm_draws, seed=99991, workers=args.workers,
    )
    confirm_fe_targets = [
        dict(label='fly_early_k6_shoulder_(65,544)', parent=[65], step=[544], kind='shoulder'),
        dict(label='fly_early_k7_shoulder_(65,544,2688)', parent=[65, 544], step=[2688], kind='shoulder'),
        dict(label='fly_early_k8_peak_(65,544,2688,2688)', parent=[65, 544, 2688], step=[2688], kind='peak'),
        dict(label='fly_early_k9_peak_(65,544,2688,2688,1088)', parent=[65, 544, 2688, 2688], step=[1088], kind='peak'),
    ]
    print(f'Running fresh-seed confirmatory validation on {len(confirm_fe_targets)} fixed fly early targets...', flush=True)
    confirm_fly_early = confirmatory_validate_fixed_targets(
        'fly', 'early', 602, confirm_fe_targets, draws=args.confirm_draws, seed=99992, workers=args.workers,
    )
    confirm_worm_targets = [
        dict(label='worm_whole_k6_peak_(3,7)', parent=[], step=[3, 7], kind='peak'),
    ]
    confirm_worm = confirmatory_validate_fixed_targets(
        'worm', 'whole', 4095, confirm_worm_targets, draws=args.confirm_draws, seed=99993, workers=args.workers,
    )

    payload = dict(
        summaries=summaries,
        fly_passing_audit=fly_audit,
        fly_early_passing_audit=fly_early_audit,
        worm_passing_audit=worm_audit,
        confirmatory_fly_whole=confirm_fly,
        confirmatory_fly_early=confirm_fly_early,
        confirmatory_worm_whole=confirm_worm,
    )
    args.output.write_text(json.dumps(payload, indent=2) + '\n')
    print(f'Wrote {args.output} ({len(fly_audit)} fly_whole, {len(fly_early_audit)} fly_early, {len(confirm_fly)+len(confirm_fly_early)+len(confirm_worm)} confirmed)', flush=True)


if __name__ == '__main__':
    main()
