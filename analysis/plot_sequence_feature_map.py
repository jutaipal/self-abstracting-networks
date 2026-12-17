"""Figure for experiments/sequence_feature_map.py: k-mer enrichment that replicates, and two maps of held-out
sequences (5-mer SVD UMAP vs features-first motif map), coloured by the local share of active sequences."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
R = Path(__file__).resolve().parents[1] / 'results'
k = pd.read_csv(R / 'sequence_feature_map_kmers.tsv', sep='\t'); z = np.load(R / 'sequence_feature_map_coords.npz', allow_pickle=True)
maps = pd.read_csv(R / 'sequence_feature_map_maps.tsv', sep='\t').set_index('map')
y, G, seeds = z['y'], z['G'], z['seeds']
div = LinearSegmentedColormap.from_list('div', ['#f47230', '#efefef', '#257de0'])
fig, axs = plt.subplots(2, 2, figsize=(13.5, 11.5)); ax = [axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]]
a = ax[0]
for st, col, lab in (('enriched_unconfirmed', '#c9c9c9', 'not confirmed'), ('depleted_unconfirmed', '#c9c9c9', None),
                     ('enriched_confirmed', '#257de0', 'enriched, confirmed'), ('depleted_confirmed', '#f47230', 'depleted, confirmed')):
    s = k[k.status == st]; a.scatter(s.z_discovery, s.z_confirmation, s=10, c=col, lw=0, label=lab)
top = k[k.status == 'enriched_confirmed'].sort_values('z_discovery', ascending=False).drop_duplicates('group').head(6)
placed = []
for _, r in top.iterrows():
    yy = r.z_confirmation
    while any(abs(yy - q) < 1.1 and abs(r.z_discovery - p_) < 6 for p_, q in placed): yy -= 1.1
    placed.append((r.z_discovery, yy)); a.text(r.z_discovery + .8, yy, r.kmer, fontsize=8, color='#191919', va='center')
dep = k[k.status == 'depleted_confirmed'].sort_values('z_discovery').head(1)
for _, r in dep.iterrows(): a.text(r.z_discovery + .8, r.z_confirmation - .2, r.kmer + ' (C-runs)', fontsize=8, color='#191919', va='center')
a.axhline(0, color='#dddddd', lw=.8); a.axvline(0, color='#dddddd', lw=.8)
a.set_xlabel('enrichment z, discovery split (active vs shuffled)', fontsize=10, color='#191919')
a.set_ylabel('enrichment z, independent confirmation split', fontsize=10, color='#191919')
a.set_title('7-mers past the threshold for all 8192, and whether they replicate', fontsize=11, color='#191919', loc='left')
a.legend(frameon=False, fontsize=9, loc='lower right')
for s_ in ('top', 'right'): a.spines[s_].set_visible(False)
nb = lambda Y: y[NearestNeighbors(n_neighbors=16).fit(Y).kneighbors(Y, return_distance=False)[:, 1:]].mean(1)
for a, key, title, mkey in ((ax[1], 'Y5', 'All 5-mers (SVD 30) + UMAP', 'kmer5_svd_umap'), (ax[2], 'Yk', 'Features first: counts of replicated k-mers + UMAP', 'confirmed_kmer_umap'),
                            (ax[3], 'Yp', 'Features first: best-match scores of all 65 motifs + UMAP', 'motif_pwm_umap')):
    Y = z[key]; f = nb(Y); o = np.argsort(np.abs(f - .5))
    sc_ = a.scatter(*Y[o].T, s=3, c=f[o], cmap=div, vmin=0, vmax=1, lw=0)
    a.set_xticks([]); a.set_yticks([])
    for s_ in a.spines.values(): s_.set_visible(False)
    a.set_title(f'{title}\nactivity readable from position: AUC {maps.loc[mkey, "activity_auc"]:.2f}', fontsize=11, color='#191919', loc='left')
    if key in ('Yk', 'Yp'):
        span = np.ptp(Y, 0); got = []
        for g in [g for g in range(G.shape[1]) if G[:, g].sum() >= 60][:12]:
            pts = Y[G[:, g]]; cen = pts[np.argmin(((pts - np.median(pts, 0)) ** 2).sum(1))]
            if any(np.all(np.abs(cen - q) < .09 * span) for q in got): continue
            got.append(cen); a.text(*cen, seeds[g], fontsize=8, color='#191919', style='italic', ha='center', va='center',
                                    bbox=dict(boxstyle='round,pad=.15', fc='white', ec='none', alpha=.75))
cax = fig.add_axes([.935, .3, .01, .4]); cb = fig.colorbar(sc_, cax=cax); cb.set_label('share of active sequences among 15 nearest neighbours', fontsize=9, color='#191919')
fig.text(.01, .01, 'STARR-seq promoter 80-bp sequences (autoseed example; random library of Sahu et al. 2022) vs shuffled background; 4000 held-out\n'
         'sequences per class. Italic labels: seed 7-mers of the strongest motif groups. AUCs: one split, one layout seed, no uncertainty estimate.', fontsize=9, color='#666666')
fig.subplots_adjust(left=.07, right=.92, bottom=.07, top=.95, wspace=.12, hspace=.3); fig.savefig(R / 'sequence_feature_map.png', dpi=130)
