"""Figures for experiments/sequence_read_clusters.py (held-out STARR-seq promoter reads vs shuffled).
1 sequence_read_maps.png      read maps under three representations + family neighbourhood purity
2 sequence_read_grammar.png   activity share of family combinations (a ladder from single motifs to combinations)
                              and positional enrichment of each family along the 80-bp read
3 sequence_read_barcodes.png  motif positions in sampled reads, grouped by cluster"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[1] / 'results'
z = np.load(R / 'sequence_read_clusters.npz', allow_pickle=True); m = pd.read_csv(R / 'sequence_read_clusters.tsv', sep='\t')
P, pos, w, y, names, combo, sub = z['P'], z['pos'], z['w'], z['y'], list(z['names']), z['combo'], z['sub']
F = len(names); freq = P.mean(0); C3 = ['#257de0', '#f47230', '#00b894']; INK, MUTE = '#191919', '#666666'
rare = list(np.argsort(freq)[:3])
def clean(a):
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(False)
# ---------- 1: maps ----------
fig = plt.figure(figsize=(17, 9.5)); gs = fig.add_gridspec(2, 3, height_ratios=[3, 1.35], hspace=.3, wspace=.08)
titles = {'presence': 'Presence of the 9 families', 'weighted': 'Presence x family weight (log2 enrichment)', 'weighted_position': 'Weighted, plus motif position'}
for j, rep in enumerate(['presence', 'weighted', 'weighted_position']):
    a = fig.add_subplot(gs[0, j]); Y = z[f'Y_{rep}']; clean(a)
    a.scatter(*Y.T, s=2, c='#d9d9d9', lw=0)
    for col, f in zip(C3, rare):
        h = P[:, f]; a.scatter(*Y[h].T, s=9, c=col, lw=.3, edgecolors='white', label=f'{names[f]} ({h.sum()} reads, {100 * freq[f]:.1f}%)')
    r_ = m[m.representation == rep].iloc[0]
    a.set_title(f'{titles[rep]}\nmean family purity {r_.mean_family_purity:.2f}; activity AUC {r_.activity_auc:.2f}', fontsize=11, color=INK, loc='left')
    if j == 0: a.legend(frameon=False, fontsize=8.5, loc='lower left', markerscale=1.6, title='three rarest families', title_fontsize=8.5)
a = fig.add_subplot(gs[1, :]); order = np.argsort(-freq); x = np.arange(F); bw = .26
for k, (rep, col) in enumerate(zip(['presence', 'weighted', 'weighted_position'], ['#c9c9c9', '#257de0', '#84b9f3'])):
    v = [m[m.representation == rep].iloc[0][f'purity_{names[f]}'] for f in order]
    a.bar(x + (k - 1) * bw, v, bw - .03, color=col, label=titles[rep])
a.set_xticks(x); a.set_xticklabels([f'{names[f]}\n{100 * freq[f]:.1f}% of reads' for f in order], fontsize=8.5, color=INK)
a.set_ylabel('share of 15 map neighbours\nwith the same family', fontsize=9, color=INK); a.set_ylim(0, 1.05)
for s in ('top', 'right'): a.spines[s].set_visible(False)
a.legend(frameon=False, fontsize=8.5, ncol=3, loc='lower left', bbox_to_anchor=(0, 1.0))
fig.text(.01, .01, 'Held-out reads (4000 active + 4000 shuffled), autoseed STARR-seq promoter example. Families: Huddinge basins of replicated enriched 7-mers, families ordered by frequency.', fontsize=9, color=MUTE)
fig.savefig(R / 'sequence_read_maps.png', dpi=130, bbox_inches='tight'); plt.close(fig)
# ---------- 2: grammar ----------
fig = plt.figure(figsize=(17, 9)); gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=.25)
df = pd.DataFrame(dict(combo=combo, y=y)).groupby('combo').agg(n=('y', 'size'), act=('y', 'mean')).reset_index()
df = df[df.n >= 40]; df['k'] = [0 if c == 'no family' else len(c.split('+')) for c in df.combo]; df = df.sort_values(['k', 'act'], ascending=[True, True]).reset_index(drop=True)
g = gs[0].subgridspec(1, 2, width_ratios=[1, 1.6], wspace=.05); a0 = fig.add_subplot(g[0]); a1 = fig.add_subplot(g[1], sharey=a0)
fo = list(np.argsort(-freq))
for i, c in enumerate(df.combo):
    has = [] if c == 'no family' else [names.index(t) for t in c.split('+')]
    for jj, f in enumerate(fo): a0.scatter(jj, i, s=26, c=INK if f in has else '#e6e6e6', lw=0)
    if len(has) > 1: a0.plot([fo.index(min(has, key=fo.index)), fo.index(max(has, key=fo.index))], [i, i], color=INK, lw=1)
a0.set_xticks(range(F)); a0.set_xticklabels([names[f] for f in fo], rotation=90, fontsize=8, color=INK); a0.set_yticks([])
for s in a0.spines.values(): s.set_visible(False)
se = np.sqrt(df.act * (1 - df.act) / df.n)
a1.barh(range(len(df)), df.act, color=['#c9c9c9' if k == 0 else '#84b9f3' if k == 1 else '#257de0' if k == 2 else '#1757ac' for k in df.k], height=.75)
a1.errorbar(df.act, range(len(df)), xerr=1.96 * se, fmt='none', ecolor=MUTE, lw=.8)
for i, (n, ac) in enumerate(zip(df.n, df.act)): a1.text(ac + 1.96 * se[i] + .01, i, f'{ac:.2f}  (n={n})', va='center', fontsize=7.5, color=MUTE)
a1.axvline(.5, color='#dddddd', lw=.8); a1.set_xlim(0, 1); a1.set_xlabel('share of reads that are active (95% interval)', fontsize=9, color=INK)
a1.tick_params(axis='y', left=False)
for s in ('top', 'right', 'left'): a1.spines[s].set_visible(False)
a0.set_title('Family combinations (dots) and how often reads carrying them are active\nlight: one family, mid: two, dark: three or more; combinations with >= 40 reads', fontsize=11, color=INK, loc='left')
g2 = gs[1].subgridspec(3, 2, hspace=.55, wspace=.25); bins = np.arange(0, 75, 8)
for k, f in enumerate(fo[:6]):
    a = fig.add_subplot(g2[k // 2, k % 2]); h = P[:, f]
    ca, _ = np.histogram(pos[h & (y == 1), f], bins); cb, _ = np.histogram(pos[h & (y == 0), f], bins)
    lr = np.log2((ca + 1) / (cb + 1)); ctr = (bins[:-1] + bins[1:]) / 2
    a.plot(ctr, lr, color='#257de0', lw=2); a.axhline(0, color='#dddddd', lw=.8)
    a.set_title(f'{names[f]}  (overall log2 {w[f]:.2f})', fontsize=9.5, color=INK, loc='left'); a.set_ylim(-1, 2)
    a.tick_params(labelsize=8)
    for s in ('top', 'right'): a.spines[s].set_visible(False)
    if k >= 4: a.set_xlabel('motif start in the 80-bp read', fontsize=8.5, color=INK)
    if k % 2 == 0: a.set_ylabel('log2 active / shuffled', fontsize=8.5, color=INK)
fig.text(.57, .93, 'Where along the read each family is enriched (held-out reads, 8-bp bins)', fontsize=11, color=INK)
fig.text(.01, .01, 'Held-out reads (4000 active + 4000 shuffled). Activity shares are descriptive: shuffled reads keep composition, not motif placement.', fontsize=9, color=MUTE)
fig.savefig(R / 'sequence_read_grammar.png', dpi=130, bbox_inches='tight'); plt.close(fig)
# ---------- 3: barcodes ----------
show = ['ACTTCCG @16', 'ACTTCCG @53', 'TACGTCA @18', 'TACGTCA @53', 'ACTTCCG+TACGTCA @29', 'ACTTCCG+TACGTCA+ACATGCC', 'AAGATGG', 'no family']
cols = {names[fo[0]]: '#257de0', names[fo[1]]: '#f47230', names[fo[2]]: '#00b894', names[fo[3]]: '#f2a600'}
rng = np.random.default_rng(0); fig, a = plt.subplots(figsize=(12, 11)); row = 0; yt = []
for cl_ in show:
    idx = np.where(sub == cl_)[0] if cl_ in set(sub) else np.where(combo == cl_)[0]
    if not len(idx): continue
    pick = rng.choice(idx, min(14, len(idx)), replace=False); pick = pick[np.argsort(-y[pick])]
    for i in pick:
        a.add_patch(plt.Rectangle((0, row), 80, .8, color='#f2f2f2', lw=0))
        for f in range(F):
            if P[i, f]: a.add_patch(plt.Rectangle((pos[i, f], row), 7, .8, color=cols.get(names[f], '#7a7a7a'), lw=0))
        a.add_patch(plt.Rectangle((81.5, row + .1), 2.5, .6, color='#191919' if y[i] else '#c9c9c9', lw=0))
        row += 1
    yt.append((row - len(pick) / 2, f'{cl_}\n{(y[idx] == 1).mean():.2f} active, n={len(idx)}')); row += 1.2
a.set_xlim(-1, 88); a.set_ylim(row, -1); a.set_yticks([t for t, _ in yt]); a.set_yticklabels([l for _, l in yt], fontsize=8, color=INK)
a.set_xlabel('position in the 80-bp read (best occurrence of each family, 7-bp box)', fontsize=9, color=INK)
for s in ('top', 'right', 'left'): a.spines[s].set_visible(False)
hand = [plt.Rectangle((0, 0), 1, 1, color=c) for c in cols.values()] + [plt.Rectangle((0, 0), 1, 1, color='#7a7a7a'), plt.Rectangle((0, 0), 1, 1, color='#191919'), plt.Rectangle((0, 0), 1, 1, color='#c9c9c9')]
a.legend(hand, list(cols) + ['other families', 'read is active', 'read is shuffled'], frameon=False, fontsize=8.5, ncol=4, loc='lower left', bbox_to_anchor=(0, 1.0))
a.set_title('Sampled reads from clusters (family combination @ typical motif start); right marker: active or shuffled', fontsize=11, color=INK, loc='left', pad=36)
fig.savefig(R / 'sequence_read_barcodes.png', dpi=130, bbox_inches='tight'); plt.close(fig)
print('done')
