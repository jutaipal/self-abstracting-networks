"""Sensitivity as a function of training exposure: the endpoint this benchmark can measure.

`rare_strong_sensitivity` is zero for every arm because no rare motif is inserted often
enough to be detectable (see RESULTS.md). The exposure-sensitivity curve is the measure
that does separate signal from null, and an intervention that genuinely helped few-shot
detection would show as the detection threshold moving left.

Needs numpy, pandas and matplotlib only - no motifteach, so it runs on the plugin's
Python rather than the pinned venv:

    python exposure_curve.py RUN_ROOT [OUT_DIR]
    e.g. python exposure_curve.py ~/pwm500-v2-feedback/independent/full .

Only STRONG effects are plotted. A "hit" requires the recovered signed effect to reach
half the true weight (sequence.py line 146), and median |weight| is 6.80 for strong
motifs against 1.515 for weak, so the bar is 3.40 against 0.76. Weak sensitivity is
therefore measured against a far lower bar and is not a visual peer of strong
sensitivity; both are kept in exposure_curve.tsv but only strong is drawn.

Writes exposure_curve.svg, exposure_curve.tsv, and a working PNG under .cache/.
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
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.9), layout='constrained')

xs = np.arange(len(BUCKETS))
for perm, colour, style, lab in ((0, TEAL, '-', 'genuine labels'), (1, GREY, ':', 'permuted labels')):
    s = curve[(curve.kind == 'strong') & (curve.perm == perm)].set_index('bucket').sensitivity
    ys = [s.get(l, np.nan) for _, _, l in BUCKETS]
    ax.plot(xs, ys, style, color=colour, marker='o' if perm == 0 else None, ms=3.5,
            lw=1.5 if perm == 0 else 1.0)
    if perm == 0:
        ax.annotate(lab, (xs[-1], ys[-1]), xytext=(-4, 6), textcoords='offset points',
                    color=colour, ha='right', fontsize=8)
    else:
        ax.annotate(lab, (xs[2], ys[2]), xytext=(0, 6), textcoords='offset points',
                    color=colour, ha='center', fontsize=8)
ax.set_xticks(xs); ax.set_xticklabels([l for _, _, l in BUCKETS])
ax.set_xlabel('Times the motif was inserted during training')
ax.set_ylabel('Strong-effect sensitivity')
ax.set_title('Recovery needs about 50 insertions')
ax.margins(0.06)
ax.set_ylim(-0.005, 0.105)
panel_letter(ax, 'a')

order = [k for k in ('rare_strong', 'common_strong', 'rare_weak', 'common_weak') if k in counts]
rng = np.random.default_rng(0)
for i, k in enumerate(order):
    v = np.clip(counts[k], 0.5, None)
    bx.scatter(i + rng.normal(0, 0.07, v.size), v, s=3, alpha=0.2, lw=0,
               color=TEAL if 'strong' in k else OCHRE)
    bx.plot([i - 0.24, i + 0.24], [np.median(v)] * 2, color='#222222', lw=1.6, zorder=3)
bx.axhline(50, color=SLATE, lw=1.0, ls='--', zorder=2)
bx.annotate('50 insertions', (-0.42, 72), color=SLATE, fontsize=8, ha='left', va='bottom')
bx.set_yscale('log')
bx.set_yticks([1, 10, 100, 1000]); bx.set_yticklabels(['1', '10', '100', '1k'])
bx.set_xticks(np.arange(len(order)))
bx.set_xticklabels([k.replace('_', '\n') for k in order])
bx.set_ylabel('Insertions during training')
bx.set_title('No rare motif reaches it')
bx.margins(0.08)
panel_letter(bx, 'b')

svg = os.path.join(OUT, 'exposure_curve.svg')
fig.savefig(svg)
os.makedirs('.cache', exist_ok=True)
check_figure(fig, svg, final_width_in=7.2, min_pt=7)
print('wrote', svg)
