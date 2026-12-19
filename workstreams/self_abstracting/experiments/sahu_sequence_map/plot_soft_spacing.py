"""Recreate the held-out loss comparison from committed R014/15 tables."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

root = Path(__file__).resolve().parent / 'sahu_r014'
mpl.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'sahu014','font.family':'DejaVu Sans',
                     'text.color':'#17324b','font.size':11})


def rows(name):
    with (root/name).open() as src:
        return {r['model']:r for r in csv.DictReader(src, delimiter='\t')}


prediction = rows('prediction.tsv')
controls = rows('controls.tsv')
fig, ax = plt.subplots(figsize=(10,4.85))
fig.subplots_adjust(left=.335,right=.895,top=.765,bottom=.235)
fig.text(.043,.895,'Motif spacing improves held-out prediction',fontsize=19,weight='bold')
fig.text(.043,.825,'11,455 promoter–shuffle pairs   /   Gain over the same model with unspaced soft pairs',color='#466077')
labels = [('overall','12 shortlisted windows'),('confirmed','5 confirmed windows'),
          ('pooled','2 family averages'),('minus1','5 gaps shortened by 1 bp'),
          ('plus1','5 gaps extended by 1 bp'),('hard','5 binary windows')]
ys = [5.5,4.5,3.5,2,1,0]
ax.axvline(0,color='#718599',lw=1)
ax.axhline(2.75,color='#dde4ea',lw=.9,xmin=0,xmax=1)
for y,(key, label) in zip(ys, labels):
    color = '#00756d' if y>=3 else '#536b83'
    data = prediction.get(key,controls.get(key))
    cols = ('gain','low95','high95') if key in prediction else ('unspaced_gain','unspaced_low','unspaced_high')
    mid, low, high = [float(data[k])*1000 for k in cols]
    if key != 'hard':
        ax.plot([low,high],[y,y],lw=2.2,color=color,solid_capstyle='round')
    ax.scatter(mid,y,s=73,edgecolor='white',linewidth=.9,color=color,zorder=3)
    ax.text(1.02,y,f'{mid:+.2f}',va='center',color=color,transform=ax.get_yaxis_transform(),weight='bold')
ax.set_yticks(ys,[label for _, label in labels])
ax.tick_params(length=0,pad=9,labelcolor='#17324b')
ax.set_xlim(-1.15,4.8)
ax.set_ylim(-.55,6)
ax.set_xticks(range(-1,5))
ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f'{int(x):+d}' if x else '0'))
ax.spines[:].set_visible(False)
ax.set_axisbelow(True)
ax.grid(axis='x',color='#e3e9ee')
ax.set_xlabel('Reduction in mean pair log loss (× 10⁻³)     →  better',labelpad=11)
fig.text(.043,.04,'Lines show paired 95% intervals. Binary windows had at most eight discordant pairs each, so their interval is omitted.',fontsize=9,color='#466077')
fig.savefig(root/'spacing.svg',metadata={'Date':None})
