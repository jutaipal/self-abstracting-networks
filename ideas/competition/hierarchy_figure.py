"""Show the recovered units and predictions on one held-out split."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import ListedColormap
from compile_rules import example
from recover import fire


def draw():
    circuit,x,eff,raw = example()
    bits = x@circuit.directions > circuit.thresholds
    gates = fire(bits,circuit.clauses)
    assert gates.shape[1]==2 and np.array_equal(gates,eff>0)
    assert np.all(bits==np.tile(bits[:128],(8,1)))
    names = [''.join('*' if j==2 else str(j) for j in rule) for rule in circuit.clauses]
    sort = np.lexsort(np.column_stack((bits[:128],gates[:128,1],gates[:128,0])).T)
    arr = np.column_stack((bits[:128],gates[:128]))[sort]
    navy,blue,teal,red = '#192c44','#6786a4','#00796b','#c94d24'
    plt.rcParams.update({'font.size':11,'text.color':navy,'axes.labelcolor':navy,
                         'xtick.color':navy,'ytick.color':navy})
    fig,(ax,plot) = plt.subplots(2,1,figsize=(11.5,6.3),gridspec_kw={'height_ratios':[1,1.38]})
    fig.subplots_adjust(left=.20,right=.976,top=.80,bottom=.14,hspace=.16)
    fig.text(.036,.931,'Four recovered features expose a nested exception',size=19,weight='bold')
    fig.text(.036,.878,'128 unseen states, each tested with eight familiar IDs. Dark cells indicate active units.',size=12)
    ax.imshow((arr*np.array([1,1,1,1,2,3])).T,aspect='auto',interpolation='nearest',
              cmap=ListedColormap(['#eef3f6',blue,teal,red]),vmin=0,vmax=3,extent=[0,128,6,0])
    ax.set_yticks(np.arange(6)+.5,['Feature '+str(i+1) for i in range(4)]+
                  ['Parent   '+names[0],'Exception   '+names[1]])
    for i in range(1,6):
        ax.axhline(i,color='white',lw=2)
    for i in (4,5):
        ax.get_yticklabels()[i].set_color([teal,red][i-4])
        ax.get_yticklabels()[i].set_fontweight('bold')
    ax.set_xticks([])
    for i,a,b in [('Outside parent',0,96),('Parent only',96,120),('Both',120,128)]:
        ax.text((a+b)/2,-.19,i,ha='center',va='bottom',size=10,weight='bold')
    for a in (ax,plot):
        for edge in a.spines.values():
            edge.set_visible(False)
        a.tick_params(length=0,pad=8)
        for pos in (96,120):
            a.axvline(pos,color=navy,lw=.85,alpha=.6)
        a.set_xlim(0,128)
    states = np.arange(128)+.5
    plot.set_axisbelow(True)
    plot.grid(axis='y',alpha=.25)
    plot.scatter(np.tile(states,8),raw.reshape(8,-1)[:,sort].ravel(),s=7,c=blue,alpha=.4,
                 edgecolor='none',label='Original network')
    plot.stairs((eff[:128]@[2.,-3.])[sort],np.arange(129),baseline=None,lw=2.6,color=navy,
                label='True response')
    plot.plot(states,circuit(x[:128])[sort],color=red,linestyle='none',marker='.',markersize=4,
              label='Two-rule circuit')
    plot.set_ylabel('Prediction')
    plot.set_xticks([0,32,64,96,120,128])
    plot.set_xlabel('Held-out states sorted by rule membership')
    plot.legend(ncol=3,frameon=False,loc='upper left',fontsize=10)
    plot.set_ylim(min(-2.3,raw.min()-.1),max(2.8,raw.max()+.15))
    fig.text(.037,.023,'Dense IDs, scale 5   /   Training noise SD 0.5   /   Seed 10281   /   * means the feature may be either on or off',fontsize=9)
    fig.savefig(Path(__file__).with_name('hierarchy.png'),dpi=155)
    plt.close(fig)


if __name__=='__main__':
    draw()
