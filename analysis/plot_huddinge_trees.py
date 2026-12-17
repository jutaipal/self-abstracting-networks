"""Climbing trees in Huddinge space (experiments/huddinge_kmer_map.py). Every 7-mer past the discovery threshold is
joined to the first k-mer past the threshold on its climb (up for enriched, down for depleted) through distance-1
steps; roots are local maxima (motif seeds) or minima. Radial layout per tree: depth = steps from the root, angle
shared by subtree size; trees packed in rows by size. Colour = enrichment z, ring = replicated on the confirmation split."""
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
R = Path(__file__).resolve().parents[1] / 'results'
z = np.load(R / 'huddinge_kmer_map.npz', allow_pickle=True)
d, words, up, down, conf, dconf = z['d'], z['words'], z['up'], z['down'], set(z['conf'].tolist()), set(z['dconf'].tolist())
TH = 4.37; div = LinearSegmentedColormap.from_list('div', ['#f47230', '#efefef', '#257de0'])
def forest(sel, ptr):
    par = {}
    for i in sel:
        j = ptr[i]; steps = 0
        while j not in sel and ptr[j] != j and steps < 64: j = ptr[j]; steps += 1
        par[i] = j if (j in sel and j != i) else None
    roots = [i for i in sel if par[i] is None]; kids = {i: [] for i in sel}
    for i, p_ in par.items():
        if p_ is not None: kids[p_].append(i)
    return roots, kids
def size(i, kids): return 1 + sum(size(c, kids) for c in kids[i])
def place(i, kids, a0, a1, depth, pos):
    ang = (a0 + a1) / 2; pos[i] = (depth * np.cos(ang), depth * np.sin(ang))
    tot = sum(size(c, kids) for c in kids[i]); a = a0
    for c in sorted(kids[i], key=lambda c: -d[c]):
        w = (a1 - a0) * size(c, kids) / max(tot, 1); place(c, kids, a, a + w, depth + 1, pos); a += w
trees = []
for sel, ptr in ((set(np.where(d > TH)[0].tolist()), up), (set(np.where(d < -TH)[0].tolist()), down)):
    roots, kids = forest(sel, ptr)
    for r in roots:
        pos = {}; place(r, kids, 0, 2 * np.pi, 0, pos); trees.append((size(r, kids), r, pos, kids))
trees.sort(key=lambda t: -t[0])
big = [t for t in trees if t[0] >= 3]; small = [t for t in trees if t[0] < 3]
fig, ax = plt.subplots(figsize=(16, 10)); x0, y0, rowh, W = 0., 0., 0., 64.
for n, r, pos, kids in big:
    P = np.array(list(pos.values())); rad = max(np.abs(P).max() + 1.2, 3.4)
    if x0 + 2 * rad > W: x0, y0, rowh = 0., y0 - rowh - 1.5, 0.
    cx, cy = x0 + rad, y0 - rad
    for i, (px, py) in pos.items():
        for c in kids[i]: ax.plot([cx + px, cx + pos[c][0]], [cy + py, cy + pos[c][1]], color='#c9c9c9', lw=.6, zorder=1)
    ids = list(pos); XY = np.array([pos[i] for i in ids])
    ax.scatter(cx + XY[:, 0], cy + XY[:, 1], c=np.clip(d[ids], -15, 15), cmap=div, vmin=-15, vmax=15, s=22, zorder=2, lw=0)
    rep = [k for k, i in enumerate(ids) if i in conf or i in dconf]
    ax.scatter(cx + XY[rep, 0], cy + XY[rep, 1], s=34, facecolors='none', edgecolors='#191919', lw=.4, zorder=3)
    lab = f'{words[r]}  ({n} 7-mers, z = {d[r]:.1f})' if n >= 40 else f'{words[r]} ({n})'
    ax.text(cx, cy + rad - .3, lab, ha='center', va='top', fontsize=8.5, color='#191919')
    x0 += 2 * rad + 1.5; rowh = max(rowh, 2 * rad)
ax.set_aspect('equal'); ax.axis('off')
sm = plt.cm.ScalarMappable(cmap=div, norm=plt.Normalize(-15, 15)); cb = fig.colorbar(sm, ax=ax, fraction=.015, pad=.01)
cb.set_label('enrichment z, active vs shuffled (discovery split; clipped at ±15)', fontsize=9, color='#191919')
ax.set_title('Climbing trees in Huddinge space: each 7-mer joined to the next one up (enriched) or down (depleted) the enrichment landscape\n'
             'centre = local maximum or minimum (motif seed); edges are exact Huddinge-distance-1 steps; ring = replicated on the confirmation split',
             fontsize=11, color='#191919', loc='left')
fig.text(.01, .01, f'STARR-seq promoter 80-bp sequences (autoseed example; random library of Sahu et al. 2022) vs shuffled background. Trees of >= 3 7-mers shown; '
         f'{len(small)} smaller trees omitted.', fontsize=9, color='#666666')
fig.savefig(R / 'huddinge_kmer_trees.png', dpi=130, bbox_inches='tight')
print('trees', len(trees), 'shown', len(big), [(words[r], n) for n, r, _, _ in big[:12]])
