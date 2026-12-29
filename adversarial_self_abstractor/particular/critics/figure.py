"""Rebuild the optional SVG with Matplotlib. Intervals resample whole seeds."""
import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'text.color':'#222222',
                     'axes.edgecolor':'#222222','xtick.color':'#222222',
                     'ytick.color':'#222222','svg.fonttype':'none','svg.hashsalt':'routes'})
with open('routes.csv') as f:
    rows = list(csv.DictReader(f))
idx = np.random.default_rng(28232).integers(0,32,(10000,32))
fig, axs = plt.subplots(1,3,figsize=(14.8,3.55),facecolor='white')
fig.subplots_adjust(left=.205, right=.99, bottom=.245, top=.78, wspace=.14)
for i, (ax, case, title) in enumerate(zip(axs, ['inside','outside','cross'],
        ['a   Within first half','b   Within second half','c   Across halves'])):
    ax.set_title(title, fontsize=17, fontweight='bold', loc='left', pad=14)
    ax.spines[['top','right']].set_visible(False)
    for j, (method, color) in enumerate([('wide','#465e91'),('restarts','#ad711a'),('halves','#007e78')]):
        data = [r for r in rows if r['case']==case and r['critic']==method]
        assert [int(r['seed']) for r in data] == list(range(28200,28232))
        v = np.array([float(r['test_auc']) for r in data])
        a,b = np.quantile(v[idx].mean(axis=1),[.025,.975])
        ax.plot([a,b],[j,j],color=color,linewidth=2)
        ax.plot(v.mean(),j,'o',color=color,markersize=9)
        ax.text(b+.006,j,f'{v.mean():.3f}',va='center',ha='left')
    ax.set_xlim(.48,.713)
    ax.set_xticks([.50,.59,.68])
    ax.set_ylim(2.6,-.5)
    ax.set_yticks([0,1,2],['One generalist','Two generalists','Two specialists'] if i==0 else ['','',''])
    ax.tick_params(axis='y',length=0,pad=14)
    ax.set_xlabel('Test AUROC',fontsize=14)
fig.savefig('routes.svg',metadata={'Date':None})
fig.savefig('preview.png',dpi=85)
# Matplotlib leaves blank characters at path line breaks.
svg = Path('routes.svg')
svg.write_text(''.join(line.rstrip()+'\n' for line in svg.read_text().splitlines()))
