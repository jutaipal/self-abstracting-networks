"""Sensitivity as a function of training exposure: the endpoint this benchmark can measure.

`rare_strong_sensitivity` is zero for every arm because no rare motif is inserted often
enough to be detectable (see RESULTS.md). The exposure-sensitivity curve is the measure
that does separate signal from null, and an intervention that genuinely helped few-shot
detection would show as the detection threshold moving left.

Needs numpy, pandas and matplotlib only - no motifteach, so it runs on the plugin's
Python rather than the pinned venv:

    python exposure_curve.py RUN_ROOT [OUT_DIR]
    e.g. python exposure_curve.py ~/pwm500-v2-feedback/independent/full .

Writes exposure_curve.svg, exposure_curve.tsv, and a working PNG under .cache/ for
checking. NOT YET RUN: written while the machine holding the data was disconnected.
"""
import os, sys, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:  # Claude Science figure helpers, optional
    exec(open(os.environ['CS_PLUGINS'] + '/claude-science/skills/sci-core-figure-style/kernel.py', 'rb').read())
except (KeyError, OSError):
    print('figure helpers not loaded')
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = panel_crops = lambda *a, **k: {}

ROOT = os.path.expanduser(sys.argv[1])
OUT = os.path.expanduser(sys.argv[2]) if len(sys.argv) > 2 else '.'
BUCKETS = [('0', 0, '0'), ('1', 1, '1-2'), ('3', 2, '3-9'), ('10', 3, '10-49'), ('50', 4, '50+')]
TEAL, OCHRE, SLATE, GREY = '#2A7F7F', '#B07A2B', '#4A6E96', '#9A9A9A'

p = pd.read_csv(os.path.join(ROOT, 'primary.tsv'), sep='\t')

# ---- curve: sensitivity by exposure bucket, genuine and permuted, strong and weak
rows = []
for perm in (0, 1):
    for kind in ('strong', 'weak'):
        for key, _, label in BUCKETS:
            q = p[p.perm == perm]
            col, tot = f'{kind}_{key}_sensitivity', f'{kind}_{key}_total'
            if col not in q.columns:
                continue
            have = q[q[tot] > 0]
            rows.append(dict(perm=perm, kind=kind, bucket=label,
                             motifs=round(q[tot].mean(), 2),
                             sensitivity=float(have[col].mean()) if len(have) else np.nan,
                             n_fits=int(len(have))))
curve = pd.DataFrame(rows)
curve.to_csv(os.path.join(OUT, 'exposure_curve.tsv'), sep='\t', index=False)
print(curve.to_string(index=False))

# ---- where each motif class actually sits, from the per-fit exposure records
counts = {k: [] for k in ('rare_strong', 'common_strong', 'rare_weak', 'common_weak')}
for f in sorted(glob.glob(os.path.join(ROOT, '*_0_baseline', 'exposure.npz'))):
    e = np.load(f)
    for k in counts:
        if k in e.files and e[k].sum():
            counts[k].append(e['counts'][e[k]])
counts = {k: np.concatenate(v) for k, v in counts.items() if v}
for k, v in counts.items():
    print(f'{k:14s} n={v.size:5d} median={np.median(v):8.1f} p90={np.percentile(v, 90):9.1f} '
          f'frac>=50={np.mean(v >= 50):.3f}')

apply_figure_style()
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.9), layout='constrained')

xs = np.arange(len(BUCKETS))
for kind, colour in (('strong', TEAL), ('weak', OCHRE)):
    for perm, style in ((0, '-'), (1, ':')):
        s = curve[(curve.kind == kind) & (curve.perm == perm)].set_index('bucket').sensitivity
        ax.plot(xs, [s.get(l, np.nan) for _, _, l in BUCKETS], style, color=colour,
                marker='o' if perm == 0 else None, ms=3.5, lw=1.4 if perm == 0 else 1.0)
s = curve[(curve.kind == 'strong') & (curve.perm == 0)].set_index('bucket').sensitivity
ax.annotate('strong effects', (xs[-1], s.get('50+', 0)), xytext=(-2, 6),
            textcoords='offset points', color=TEAL, ha='right', fontsize=8)
s = curve[(curve.kind == 'weak') & (curve.perm == 0)].set_index('bucket').sensitivity
ax.annotate('weak effects', (xs[-1], s.get('50+', 0)), xytext=(-2, -12),
            textcoords='offset points', color=OCHRE, ha='right', fontsize=8)
ax.annotate('permuted labels (dotted)', (0.02, 0.9), xycoords='axes fraction',
            color=GREY, fontsize=8)
ax.set_xticks(xs); ax.set_xticklabels([l for _, _, l in BUCKETS])
ax.set_xlabel('Times the motif was inserted during training')
ax.set_ylabel('Sensitivity')
ax.set_title('Detection needs about 50 insertions')
ax.margins(0.06)
panel_letter(ax, 'a')

order = ['rare_strong', 'common_strong', 'rare_weak', 'common_weak']
order = [k for k in order if k in counts]
pos = np.arange(len(order))
for i, k in enumerate(order):
    v = np.clip(counts[k], 0.5, None)
    bx.scatter(np.full(v.size, i) + np.random.default_rng(0).normal(0, 0.06, v.size), v,
               s=3, alpha=0.25, lw=0,
               color=TEAL if 'strong' in k else OCHRE)
    bx.plot([i - 0.22, i + 0.22], [np.median(v)] * 2, color='#222222', lw=1.6, zorder=3)
bx.axhline(50, color=SLATE, lw=1.0, ls='--')
bx.annotate('detection threshold', (len(order) - 0.5, 55), color=SLATE, fontsize=8, ha='right')
bx.set_yscale('log')
bx.set_yticks([1, 10, 100, 1000]); bx.set_yticklabels(['1', '10', '100', '1k'])
bx.set_xticks(pos); bx.set_xticklabels([k.replace('_', '\n') for k in order])
bx.set_ylabel('Insertions during training')
bx.set_title('No rare motif reaches it')
bx.margins(0.06)
panel_letter(bx, 'b')

svg = os.path.join(OUT, 'exposure_curve.svg')
fig.savefig(svg)
os.makedirs('.cache', exist_ok=True)
check_figure(fig, svg, final_width_in=7.2, min_pt=7)
print('wrote', svg)
