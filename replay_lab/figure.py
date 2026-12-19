"""A comparison on identical seeds. The two axes have different units."""
import os
os.environ['MPLBACKEND']='Agg'
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
raw = pd.read_csv(root/'gradient.tsv',sep='\t')
raw = raw[raw.accuracy.isna()].groupby(['arm','seed'])[['mse','rare']].mean()
order = ['train','raw1.5_cold','after','g1.5_cold','g0.5_cold','g0_flat','g0_up','g1.5_up']
labels = ['Ordinary training','Strong feedback alone','Projection alone',
          'Projection + strong feedback','Projection + mild feedback',
          'Projection + flat noise','Projection + rising noise','Projection + rising noise + strong feedback']
plt.rcParams.update({'font.size':11,'text.color':'#17334a','axes.labelcolor':'#17334a',
                     'xtick.color':'#46617a','ytick.color':'#16334a'})
fig,(a,b) = plt.subplots(1,2,figsize=(12.1,4.9),sharey=True)
fig.subplots_adjust(left=.315,right=.985,top=.85,bottom=.15,wspace=.12)
for ax,key,title,mx,step in [(a,'mse','All test cases',.77,.2),(b,'rare','Rare subset',2.14,.5)]:
    for i,arm in enumerate(order):
        values = raw.loc[arm,key].to_numpy()
        draw = np.random.default_rng(20261219).choice(values,size=(10000,len(values)))
        lo,hi = np.quantile(draw.mean(1),[.025,.975])
        col = '#19776d' if arm in ('after','g0_flat','g0_up') else (
            '#b45427' if '1.5' in arm else '#53748d')
        mid = values.mean()
        ax.barh(i,mid,color=col,height=.53)
        ax.plot([lo,hi],[i,i],linewidth=1.4,c='#122839',solid_capstyle='round')
        ax.text(hi+mx*.025,i,f'{mid:.3f}',va='center',fontsize=10)
    ax.set_xlim(0,mx)
    ax.set_xticks(np.arange(0,mx-.1,step))
    ax.set_yticks(np.arange(len(order)),labels,fontsize=10)
    ax.set_ylim(len(order)-.45,-.68)
    ax.grid(axis='x',color='#d8e2e4',linewidth=.7)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.set_title(title,fontsize=13,fontweight='bold',loc='left',pad=9)
fig.text(.017,.039,'Test MSE  /  lower is better      •      24 paired seeds, three synthetic tasks      •      Lines show 95% bootstrap intervals for each mean.',fontsize=10,color='#46617a')
fig.savefig(root/'comparison.png',dpi=168,bbox_inches='tight',pad_inches=.15)
