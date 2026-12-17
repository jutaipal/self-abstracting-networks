"""Figure for experiments/huddinge_kmer_map.py: k-mer space laid out by Huddinge distance, coloured by enrichment.
Left: all 8192 canonical 7-mers. Right: the 761 7-mers past the discovery threshold (enriched or depleted), laid out
the same way on their own distances; basin seeds labelled with basin size."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import umap
R = Path(__file__).resolve().parents[1] / 'results'; sys.path.insert(0, str(R.parent / 'experiments'))
from huddinge_kmer_map import huddinge
z = np.load(R / 'huddinge_kmer_map.npz', allow_pickle=True); cl = pd.read_csv(R / 'huddinge_kmer_map_clusters.tsv', sep='\t')
Y, d, words, conf, dconf = z['Y'], z['d'], z['words'], z['conf'], z['dconf']
div = LinearSegmentedColormap.from_list('div', ['#f47230', '#efefef', '#257de0'])
fig, ax = plt.subplots(1, 2, figsize=(16, 7.6))
o = np.argsort(np.abs(d)); a = ax[0]
sc_ = a.scatter(*Y[o].T, c=np.clip(d[o], -10, 10), cmap=div, vmin=-10, vmax=10, s=4, lw=0)
idx = {w: i for i, w in enumerate(words)}
for _, r in cl.head(7).iterrows():
    i = idx[r.seed]; a.annotate(f'{r.seed} ({r["size"]})', Y[i], xytext=(6, 6), textcoords='offset points', fontsize=8, color='#191919',
                                bbox=dict(boxstyle='round,pad=.15', fc='white', ec='none', alpha=.8))
a.set_title(f'All 8192 canonical 7-mers, laid out by Huddinge distance\n'
            f'enrichment tracks Huddinge neighbours (r = {float(z["huddinge_r"]):.2f}) but only partly the 2-D layout (r = {float(z["map_r"]):.2f})',
            fontsize=11, color='#191919', loc='left')
sel = np.r_[np.where(np.abs(d) > 4.37)[0]]
A = np.array([['ACGT'.index(ch) for ch in words[i]] for i in sel])
Ys = umap.UMAP(n_neighbors=10, min_dist=.3, metric='precomputed', random_state=0).fit_transform(huddinge(A))
a = ax[1]; oo = np.argsort(np.abs(d[sel]))
a.scatter(*Ys[oo].T, c=np.clip(d[sel][oo], -10, 10), cmap=div, vmin=-10, vmax=10, s=14, lw=0)
cs = set(conf.tolist()) | set(dconf.tolist()); ring = np.array([i in cs for i in sel])
a.scatter(*Ys[ring].T, s=26, facecolors='none', edgecolors='#191919', lw=.4, label='replicated on the confirmation split')
pos = {w: j for j, w in enumerate(words[sel])}
for _, r in cl.iterrows():
    if r.seed in pos: a.annotate(f'{r.seed} ({r["size"]})', Ys[pos[r.seed]], xytext=(6, 6), textcoords='offset points', fontsize=8, color='#191919',
                                 bbox=dict(boxstyle='round,pad=.15', fc='white', ec='none', alpha=.8))
a.legend(frameon=False, fontsize=9, loc='lower left')
a.set_title('7-mers past the discovery threshold (enriched or depleted), same layout rule\nlabels: basin seeds (local maxima) and the number of replicated 7-mers that climb to them',
            fontsize=11, color='#191919', loc='left')
for a in ax:
    a.set_xticks([]); a.set_yticks([])
    for s_ in a.spines.values(): s_.set_visible(False)
cax = fig.add_axes([.93, .25, .009, .5]); cb = fig.colorbar(sc_, cax=cax); cb.set_label('enrichment z, active vs shuffled (discovery split; clipped at ±10)', fontsize=9, color='#191919')
fig.text(.01, .015, 'STARR-seq promoter 80-bp sequences (autoseed example; random library of Sahu et al. 2022) vs shuffled background. Huddinge distance after Nitta et al. 2015; '
         'k-mers merged with their reverse complements.', fontsize=9, color='#666666')
fig.subplots_adjust(left=.02, right=.91, bottom=.07, top=.88, wspace=.06); fig.savefig(R / 'huddinge_kmer_map.png', dpi=130)
