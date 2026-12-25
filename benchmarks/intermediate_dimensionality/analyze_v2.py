"""Aggregate spectrum_v2 grid: means, paired contrasts (SE, sign counts), nulls, controls."""
import numpy as np, pandas as pd

def _read(f):
    return pd.read_csv(f, keep_default_na=False, na_values=['', 'nan', 'NaN'])

def paired(d, a, b, col, gen='helical', sh=0):
    x = d[(d.gen == gen) & (d.shuffled == sh)].pivot(index='seed', columns='arm', values=col)
    if a not in x or b not in x:
        return None
    diff = (x[a] - x[b]).dropna()
    n = len(diff)
    se = diff.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return dict(contrast=f'{a} - {b}', col=col, gen=gen, mean=diff.mean(), se=se, n=n,
                pos=int((diff > 0).sum()), neg=int((diff < 0).sum()))

def analyze(main_csv, ctrl_csv, pilot_csv=None, extra_csv=None):
    d = pd.concat([_read(main_csv), _read(ctrl_csv)] + ([_read(extra_csv)] if extra_csv else []), ignore_index=True)
    out = {}
    key = ['seed', 'gen', 'arm', 'shuffled']
    num = d.select_dtypes('number').columns.difference(key)
    dup = d[d.duplicated(key, keep=False)]
    out['dup_rows'] = int(len(dup) // 2)
    out['dup_max_abs_diff'] = float(dup.groupby(key)[list(num)].agg(lambda x: x.max() - x.min()).max().max()) if len(dup) else 0.0
    d = d.drop_duplicates(key, keep='first').reset_index(drop=True)
    out['n_fits'] = int(len(d))
    cols = ['excess', 'pair_captured', 'pair_rec', 'rec_supplied', 'rec_withheld', 'rec_rare',
            'leash_share_supplied', 'pair_pred_abs_mean']
    real = d[d.shuffled == 0]
    g = real.groupby(['gen', 'arm'])[cols]
    out['means'] = g.mean().round(3).join(g.size().rename('n'))
    out['sd'] = g.std().round(3)
    rows = []
    helical = [('free_full', 'free_partial'), ('free_full', 'leashed_only'), ('fp0', 'leashed_only'),
               ('fp45', 'leashed_only'), ('fp90', 'leashed_only'), ('fprand', 'leashed_only'),
               ('fp0', 'free_full'), ('fp45', 'free_full'), ('free_fp45', 'fp45'),
               ('free_fp45', 'free_full'), ('fp0', 'fp45'), ('fp45', 'fp90'), ('fp45', 'fprand')]
    for a, b in helical:
        for c in ('excess', 'pair_captured', 'rec_withheld'):
            r = paired(d, a, b, c)
            if r: rows.append(r)
    for gen in ('window', 'null', 'helical_p10.2'):
        for a in ('free_full', 'fp0', 'fp45', 'fprand'):
            for c in ('excess', 'pair_pred_abs_mean', 'pair_captured', 'rec_withheld'):
                r = paired(d, a, 'leashed_only', c, gen=gen)
                if r: rows.append(r)
    out['paired'] = pd.DataFrame(rows).round(3)
    nul = d[d.shuffled == 1].groupby('arm')[['excess', 'rec_supplied', 'rec_withheld', 'pair_captured',
                                             'pair_pred_abs_mean']].mean().round(3)
    out['nulls'] = nul
    if pilot_csv:
        p = _read(pilot_csv)
        m = _read(main_csv).drop_duplicates(['seed', 'gen', 'arm', 'shuffled'])
        m0 = m[(m.seed == 0) & (m.gen == 'helical') & (m.shuffled == 0)].set_index('arm')['excess']
        p0 = p.set_index('arm')['excess']
        out['repro_max_abs_diff'] = float((m0.reindex(p0.index) - p0).abs().max())
    return out
