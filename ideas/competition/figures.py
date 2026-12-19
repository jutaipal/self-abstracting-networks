"""Generate the two figures and the exact worked example in the note."""
import csv
import itertools
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import numpy as np

from algebra import corr
from trial import task,checkpoints,hidden,effects
from summary import load,average
from reverse import paired_readout

HERE = Path(__file__).resolve().parent
INK,GRAY,TEAL,ORANGE = '#132942','#526579','#007A76','#C5592B'
BLUE = '#345A9D'
DIVERGE = colors.LinearSegmentedColormap.from_list('signed',[BLUE,'#f4f6f9','#bc422a'])
plt.rcParams.update({'text.color':INK,'font.family':'DejaVu Sans','font.size':10,
                     'axes.labelcolor':GRAY,'xtick.color':GRAY,'ytick.color':GRAY,
                     'axes.spines.top':False,'axes.spines.right':False})


def save(fig,name):
    fig.savefig(HERE/name,dpi=145,facecolor='white')
    plt.close(fig)


def exact():
    # Enumerate the four informative bits. Particular units copy the initial state.
    bits = np.array(list(itertools.product((-1.,1.),repeat=4)))
    a = effects(bits)+[.25,.0625]
    n = len(a)
    original = np.column_stack((a,a))
    grid = np.concatenate((np.broadcast_to(a,(n,n,2)),
                           np.broadcast_to(a[:,None,:],(n,n,2))),axis=2)
    start = np.array([0.,0.,2.,-3.])
    new,_,matrix = paired_readout(original,grid,start,np.array([0.]),ridge=0.)
    return corr(original),corr(grid.reshape(-1,4)),matrix,new


def example():
    train,cross,transfer,_ = exact()
    fig = plt.figure(figsize=(11.2,4.45))
    fig.text(.04,.89,'When two solutions fire together',size=19,weight='bold')
    fig.text(.04,.816,'A and B implement a rule and its exception.  a and b copy them from the example ID.',color=GRAY,size=11)
    for k,(m,title) in enumerate(zip((train,cross,transfer),
                                  ('Training correlation','After swapping IDs','Transfer to rule weights'))):
        ax = fig.add_axes([.042+.322*k,.188,.288,.50])
        ax.set_title(title,size=12,pad=10,weight='bold')
        ax.imshow(m,vmin=0,vmax=1,cmap=colors.LinearSegmentedColormap.from_list('teal',['#f1f6f7','#98d5d0','#00675e']),aspect='auto')
        ax.set_xticks(range(4),list('ABab'))
        ax.set_yticks(range(4),list('ABab'))
        for i,j in np.ndindex(m.shape):
            val=m[i,j]
            label='0' if abs(val)<1e-6 else ('1' if abs(val-1)<1e-6 else f'{val:.2f}')
            ax.text(j,i,label,ha='center',va='center',color='white' if val>.7 else INK,fontsize=12)
        for pos in [.5,1.5,2.5]:
            ax.axhline(pos,lw=2,color='white')
            ax.axvline(pos,lw=2,color='white')
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0,pad=6)
    fig.text(.04,.037,'The transfer sends the two lookup weights to their rule counterparts. It requires pairs known to share the state.',color=GRAY,size=10.25)
    save(fig,'exact.png')


def measured():
    x,y,p = task(9201,5)
    models = dict(checkpoints(x,y,9201,checks=(0,4,16,256)))
    mats = {step:corr(hidden(x,m)) for step,m in models.items()}
    with (HERE/'matrices.tsv').open('w') as f:
        out = csv.writer(f,delimiter='\t',lineterminator='\n')
        out.writerow(['step','unit',*(f'unit_{i}' for i in range(len(mats[0])))])
        for step,matrix in mats.items():
            for i,row in enumerate(matrix):
                out.writerow([step,i,*(f'{value:.7g}' for value in row)])
    axis = np.linalg.eigh(mats[256])[1][:,-1]
    idx = np.argsort(axis*np.sign(axis[np.argmax(abs(axis))]))
    fig = plt.figure(figsize=(11.6,7.15))
    fig.text(.05,.934,'Co-firing strengthens even as the network learns the lookup',size=17,weight='bold')
    fig.text(.05,.888,'Each square compares the same 64 hidden units, ordered by the final leading correlation mode.',color=GRAY,size=11)
    for j,step in enumerate(mats):
        ax = fig.add_axes([.05+.229*j,.510,.211,.29])
        m = mats[step][np.ix_(idx,idx)].copy()
        np.fill_diagonal(m,np.nan)
        im = ax.imshow(m,vmin=-.5,vmax=.5,cmap=DIVERGE,interpolation='nearest',aspect='equal')
        ax.set_title('Initial weights' if step==0 else f'Step {step}',fontsize=11,weight='bold',pad=6)
        ax.set_axis_off()
    cb = fig.colorbar(im,cax=fig.add_axes([.323,.462,.35,.014]),orientation='horizontal',ticks=[-.5,0,.5])
    cb.outline.set_visible(False)
    cb.ax.set_xticklabels(['−0.5','0','+0.5'])
    cb.ax.tick_params(length=2,labelsize=9)
    fig.text(.5,.395,'Pearson correlation of ReLU outputs on training inputs, clipped at ±0.5',ha='center',size=9.5,color=GRAY)
    rows = [r for r in load('history.tsv') if r['code']=='simplex' and r['scale']==5]
    steps = sorted({r['step'] for r in rows})
    for j,(title,series) in enumerate((
        ('Average absolute correlation',[('relu_abs','ReLU output',BLUE),('gate_abs','On/off gate','#925E9B')]),
        ('Response to independent changes',[('rule_gain','Rule',TEAL),('id_gain','Lookup',ORANGE)]))):
        ax = fig.add_axes([.076+.494*j,.102,.377,.202])
        ax.set_title(title,loc='left',pad=11,fontsize=12,weight='bold')
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dce4eb',lw=.75)
        for key,label,col in series:
            vals = np.array([[r[key] for r in rows if r['step']==s] for s in steps])
            mu = vals.mean(1)
            se = vals.std(1,ddof=1)/np.sqrt(vals.shape[1])
            xx = np.arange(len(steps))
            ax.fill_between(xx,mu-se,mu+se,color=col,alpha=.14,linewidth=0)
            ax.plot(xx,mu,'-o',ms=4,color=col,label=label,lw=2)
        ax.set_xticks(xx, [str(int(t)) for t in steps])
        ax.set_xlim(-.15,9.3)
        ax.set_ylim((.067,.153) if j==0 else (-.08,.83))
        ax.tick_params(labelsize=8.75,length=0,pad=4)
        ax.legend(frameon=False,ncols=2,loc='upper left',borderaxespad=0,fontsize=9.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(.5,.022,'Training steps   •   Lines show 16 runs ± one standard error. Matrices show seed 9201. Identity scale 5.',ha='center',color=GRAY,size=9.75)
    save(fig,'cofiring.png')


if __name__=='__main__':
    example()
    measured()
