"""Figure for experiments/sahu_spacing_grammar.py: is there a spacing grammar between motifs in the Sahu
STARR-seq promoter library? Reads results/sahu_spacing_grammar.npz and writes results/sahu_spacing_grammar.png."""
import os
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:   # Claude Science figure helpers; the figure is drawn without them if they are not there
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}

R = Path(__file__).resolve().parents[1] / 'results'
z = np.load(R / 'sahu_spacing_grammar.npz', allow_pickle=True)
names = list(z['names']); NF = len(names); NT = 2 * NF; W = 9; NP = 72
gaps = z['gaps']; g = np.arange(NP); sens = z['sens']; thr = float(z['thr_spacing']); nbD, nbC = z['nblocks']
c1, c2, cb = z['spacing_mono_conf'], z['spacing_di_conf'], z['spacing_both']
BLUE, GREY, ORANGE = '#1f6fd0', '#8a8a8a', '#d2662a'
kk = 0 * NT + 1                                    # ETS forward, then CREB forward
ind = z['marginal_mono_prof'] - z['spacing_mono_prof']          # independent-positioning expectation
ex = 100 * z['spacing_di_mD'] / np.where(np.abs(ind) > 1e-14, ind, np.nan)
ci = 1.96 * np.abs(ex / np.where(np.abs(z['spacing_di_tD']) > 1e-12, z['spacing_di_tD'], np.nan))
tsep = z['spacing_di_tC'][gaps >= W]

apply_figure_style(sizes=(9, 8, 7))
fig, ax = plt.subplots(2, 2, figsize=(7.1, 5.4), layout='constrained')
a = ax[0, 0]
for m, c, lab, lw in ((c1, GREY, 'vs mononucleotide shuffle', 1.1), (c2, ORANGE, 'vs dinucleotide shuffle', 1.1),
                      (cb, BLUE, 'both controls', 1.7)):
    a.step(g, [(m & (gaps == d)).sum() for d in g], where='mid', color=c, lw=lw, label=lab)
a.axvspan(-0.5, 8.5, color='#ececec', zorder=0)
a.annotate('motif windows overlap', (10.5, 30), fontsize=7, color='#6B6B6B')
a.set_xlabel('separation between motif starts (bp)'); a.set_ylabel('confirmed features')
a.set_ylim(-2, 64); a.margins(x=0.04); a.legend(fontsize=7)
a.set_title('Replication only where windows overlap', loc='left')

b = ax[0, 1]; sel = g >= W
b.plot(g[sel], ex[kk][sel], color=BLUE, lw=1.4)
b.fill_between(g[sel], (ex[kk] - ci[kk])[sel], (ex[kk] + ci[kk])[sel], color=BLUE, alpha=.22, lw=0,
               label='95% interval over blocks')
b.axhline(0, color='#cccccc', lw=.8)
b.set_xlabel('separation between motif starts (bp)')
b.set_ylabel('excess co-occurrence,\npromoter - shuffle (%)')
b.margins(0.05); b.legend(fontsize=7); b.set_title('ETS then CREB: no preferred separation', loc='left')

c = ax[1, 0]
cnt, edg = np.histogram(tsep, bins=np.arange(-9, 9.3, .4)); ctr = (edg[:-1] + edg[1:]) / 2; nz = cnt > 0
c.step(ctr[nz], cnt[nz], where='mid', color=BLUE, lw=1.4, label='observed')
xx = np.linspace(-7.2, 7.2, 500)
c.plot(xx, stats.t.pdf(xx, nbC - 1) * len(tsep) * .4, color='#404040', lw=1.1, label=f'null: Student t({nbC-1})')
for s in (-1, 1): c.axvline(s * stats.t.isf(.05 / 886 / 2, nbC - 1), color=ORANGE, lw=1, ls='--')
c.annotate('Bonferroni\nthreshold', (6.6, 500), fontsize=7, color=ORANGE, ha='center')
c.set_yscale('log'); c.set_ylim(.7, 2.5e4); c.set_xlim(-9.5, 9.5)
c.set_xlabel('confirmation t, separations $\\geq$ 9 bp'); c.set_ylabel('features'); c.legend(fontsize=7, loc='upper left')
c.set_title(f'{int((gaps>=W).sum()):,} separate-site tests: {int((cb&(gaps>=W)).sum())} beat chance', loc='left')

d = ax[1, 1]
d.plot(sens[:, 1], sens[:, 2], 'o-', color=BLUE, lw=1.4, ms=5)
d.axhline(thr, color=ORANGE, ls='--', lw=1)
d.annotate('detection threshold', (0.3, thr + 0.45), fontsize=7, color=ORANGE)
d.set_xlabel('promoters carrying the planted rule (%)'); d.set_ylabel('discovery t for the planted rule')
d.margins(0.07); d.set_title('A planted 20-bp rule is found at 3%', loc='left')
for A, l in zip(ax.ravel(), 'abcd'): panel_letter(A, l)

# Shows: Spacing grammar in STARR-seq promoters: four panels. (a) step plot, motif separation across, number of
# Shows: replicated co-occurrence features up, three null models; all but 2 of 77 lie below 9 bp. (b) line plot with
# Shows: a 95% band, separation across, promoter-minus-shuffle excess co-occurrence up as a percentage of
# Shows: independent positioning, for ETS then CREB; the band covers zero at every separation. (c) log histogram of
# Shows: 20,412 confirmation t values at separations >= 9 bp against their Student t null; maximum |t| 8.0, 2 pass.
# Shows: (d) line plot, planted-rule prevalence across, discovery t up; t rises from -0.2 at 0.2% to 7.8 at 3.0%.
# Methods: sahu_spacing_grammar.png
# 1. 50,787 autoseed STARR-seq promoter 80-bp sequences, each paired with its own composition-matched shuffle;
#    pairs split 40/30/30 into discovery, confirmation and evaluation (seed 20261224).
# 2. Nine motif families from canonical 7-mers that pass a paired McNemar test (Bonferroni) on discovery pairs,
#    replicate on confirmation pairs, and climb to the same local maximum in Huddinge distance; each becomes a
#    9-bp weight matrix.
# 3. Each sequence scored to a soft occupancy track per family and strand, normalised to sum 1, so motif totals
#    and sequence composition cannot drive the result.
# 4. Co-occurrence pooled by separation as position-pair covariance, which holds each motif's own positional
#    distribution fixed; promoter minus control per block of 400 pairs, t-test over blocks, Bonferroni over
#    23,328 features, then replication on confirmation pairs with the same sign.
# 5. Controls: the file's own mononucleotide shuffle and a dinucleotide-preserving Altschul-Erikson shuffle.
# 6. Sensitivity measured by planting ETS and CREB consensus sites at a fixed 20-bp separation in a known
#    fraction of promoters and rerunning the same pipeline.
fig.savefig(R / 'sahu_spacing_grammar.png')
print(check_figure(fig, str(R / 'sahu_spacing_grammar.png'), final_width_in=7.2, min_pt=7))
plt.close(fig)
