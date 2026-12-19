"""Regenerate the paired descriptive panels from audit.py's confirmation table."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from audit import ROOT

plt.rcParams.update({'font.family':'Liberation Sans','svg.fonttype':'none','svg.hashsalt':'matrix',
                     'font.size':14,'text.color':'#222222','axes.edgecolor':'#222222',
                     'xtick.color':'#222222','ytick.color':'#222222','axes.linewidth':1.1})
a=pd.read_csv(ROOT/'confirm_means.tsv',sep='\t').set_index(['group','arm'])
fig,axs=plt.subplots(1,2,figsize=(13,4.6))
fig.subplots_adjust(left=.175,right=.975,bottom=.19,top=.815,wspace=.82)
names=['plain','agree','label','linear_menu','band_menu','compact']
labels=['Ordinary network','Two-network edit','Label-based edit','No band candidates','Full selection','Compact selection']
colors=['#737D85','#526C91','#526C91','#737D85','#147E78','#147E78']
for ax,(panel,metric,group,title,ticks,xlim) in zip(axs,[
    ('a','mse','core','Mean error across core tasks',[0,.25,.5],.575),
    ('b','rare','interaction_1.0','Rare error on the noisy sign switch',[0,1.5,3],3.7)]):
    for i,(name,label,color) in enumerate(zip(names,labels,colors)):
        v=a.loc[(group,name),metric]
        ax.barh(5-i,v,height=.52,color=color)
        ax.text(-.032,5-i,label,ha='right',va='center',transform=ax.get_yaxis_transform())
        ax.text(v+xlim*.018,5-i,f'{v:.3f}',ha='left',va='center')
    ax.set_yticks([])
    ax.set_xlim(0,xlim)
    ax.set_ylim(-.7,5.65)
    ax.set_xticks(ticks,labels=[str(x) for x in ticks])
    ax.set_xlabel('Mean squared error',fontsize=14)
    ax.spines[['right','top']].set_visible(False)
    ax.text(-.44,1.10,panel,weight='bold',fontsize=18,transform=ax.transAxes)
    ax.text(-.32,1.10,title,weight='bold',fontsize=18,transform=ax.transAxes)
fig.savefig(ROOT/'comparison.svg',metadata={'Date':None})
fig.savefig('/tmp/check.png',dpi=85)
