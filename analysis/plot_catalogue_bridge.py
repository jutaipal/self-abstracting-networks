"""Figure for experiments/catalogue_bridge.py: when a feature catalogue beats testing every candidate.
Reads results/catalogue_bridge_{summary,coverage}.tsv, writes results/catalogue_bridge.png."""
import os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}

R = Path(__file__).resolve().parents[1] / 'results'
g = pd.read_csv(R / 'catalogue_bridge_summary.tsv', sep='\t')
C = pd.read_csv(R / 'catalogue_bridge_coverage.tsv', sep='\t')
M = 8192
BLUE, ORANGE, GREY = '#1f6fd0', '#d2662a', '#8a8a8a'
pick = lambda df, pre: df[df.strategy.str.startswith(pre)].sort_values('K')
ind, same, lf = pick(g, 'independent'), pick(g, 'same data'), pick(g, 'label-free')
direct = g[g.strategy == 'direct'].iloc[0]

apply_figure_style(sizes=(10, 9, 8))
fig, ax = plt.subplots(1, 3, figsize=(6.6, 3.2), layout='constrained')
a = ax[0]
a.axhspan(direct.validated - direct.se, direct.validated + direct.se, color=GREY, alpha=.25, lw=0)
a.axhline(direct.validated, color='#404040', lw=1.2, ls='-')
a.annotate('test all 8192', (300, direct.validated + 14), fontsize=7.5, color='#404040')
for d, c, lab, mk in ((ind, BLUE, 'catalogue from separate pairs', 'o'),
                      (lf, ORANGE, 'label-free (commonest)', 's'),
                      (same, GREY, 'catalogue from the same data', '^')):
    a.errorbar(d.K, d.validated, yerr=d.se, color=c, marker=mk, ms=4, lw=1.3, capsize=2, label=lab)
a.set_xscale('log'); a.set_xlabel('catalogue size K'); a.set_ylabel('confirmed discoveries')
a.margins(0.08)
a.set_title('Separate pairs win', loc='left')

b = ax[1]
kk = np.logspace(np.log10(200), np.log10(M), 100)
b.plot(kk, np.sqrt(np.log(M) / np.log(kk)), color='#404040', lw=1.2)
b.errorbar(ind.K, ind.vs_direct, yerr=ind.se / direct.validated, color=BLUE, marker='o', ms=4, lw=1.3, capsize=2)
b.annotate('threshold argument', (700, 1.21), fontsize=7, color='#404040')
b.annotate('measured', (2600, 1.02), fontsize=7, color=BLUE)
b.axhline(1, color='#cccccc', lw=.8)
b.set_xscale('log'); b.set_xlabel('catalogue size K'); b.set_ylabel('relative to testing all')
b.margins(0.08)
b.set_title('Gain peaks, then falls', loc='left')

c = ax[2]
for pre, col, mk in (('independent', BLUE, 'o'), ('label-free', ORANGE, 's')):
    d = pick(C, pre); c.plot(d.K, 100 * d.coverage, color=col, marker=mk, ms=4, lw=1.3)
c.set_xscale('log'); c.set_xlabel('catalogue size K'); c.set_ylabel('real features inside (%)')
c.margins(0.08)
c.set_title('Small catalogues miss features', loc='left')
from matplotlib.ticker import FixedLocator, NullFormatter, FuncFormatter
for A in ax:
    A.xaxis.set_major_locator(FixedLocator([256, 1024, 4096]))
    A.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{int(v)}'))
    A.xaxis.set_minor_formatter(NullFormatter())
for A, l in zip(ax, 'abc'): panel_letter(A, l, dx=-0.34, dy=1.04)

# Shows: When a feature catalogue beats testing every candidate, three panels, 10 random splits of 50,787
# Shows: promoter/shuffle pairs. (a) catalogue size across (log), confirmed discoveries up, three catalogue
# Shows: sources against a line at 409 for testing all 8192; only catalogues from separate pairs rise above it,
# Shows: to 445 at K = 2261. (b) same x, discoveries relative to testing all, measured against the threshold
# Shows: argument; measured peaks at 1.09 near K = 2261 and falls to 0.82 by K = 466 while the argument keeps
# Shows: rising. (c) same x, percentage of arbiter-supported 7-mers inside the catalogue; it falls from 87% at
# Shows: K = 4727 to 29% at K = 466, and label-free catalogues hold fewer at the same size.
# Methods: catalogue_bridge.png
# 1. Every canonical 7-mer scored by a paired McNemar z: present in a promoter but not in its own
#    composition-matched shuffle, against the reverse.
# 2. Each split divides the pairs into test (40%), catalogue source (30%) and arbiter (30%); a discovery
#    counts only when the arbiter, untouched by every strategy, agrees at |z| > 2.58 with the same sign.
# 3. Testing all 8192 uses Bonferroni over 8192 on the test pairs; a catalogue of K uses Bonferroni over K.
# 4. Catalogues come from separate pairs (lenient |z| there), from splitting the test pairs themselves, or
#    from no labels at all (the commonest 7-mers).
# 5. Points are means over the 10 splits, bars their standard error.
# 6. The threshold argument in panel b is sqrt(ln M / ln K), the factor by which a catalogue of K lowers
#    the detection threshold, with no allowance for features the catalogue leaves out.
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], color=BLUE, marker='o', ms=4, label='catalogue from separate pairs'),
                    Line2D([], [], color=ORANGE, marker='s', ms=4, label='label-free (commonest 7-mers)'),
                    Line2D([], [], color=GREY, marker='^', ms=4, label='catalogue from the same data')],
           loc='outside lower center', ncols=3, fontsize=7.5)
fig.savefig(R / 'catalogue_bridge.png')
print(check_figure(fig, str(R / 'catalogue_bridge.png'), final_width_in=7.2, min_pt=7))
plt.close(fig)
