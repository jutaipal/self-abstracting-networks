"""Plot all within-layer and between-layer gate correlations for two models."""
import csv
import numpy as np
from figures import plt,INK,DIVERGE,GRAY,save,HERE
from algebra import corr
from deep import start,train,forward,challenge,WIDTH
from summary import load,average


def firing(scale,seed=9501):
    x,y,xx,*_ = challenge(seed,scale)
    _,model = next(train(x,y,start(seed,x.shape[1]),(128,),.004))
    h,out = forward(xx,model)
    h = np.column_stack(h)
    c = corr(h>0)
    scores = corr(np.column_stack((h>0,out)))[:-1,-1]
    order = np.concatenate([np.argsort(s)+j*WIDTH for j,s in enumerate(scores.reshape(4,WIDTH))])
    return c,order


def main():
    fig=plt.figure(figsize=(11.6,6.7))
    fig.text(.055,.925,'Which layers fire together?',size=19,weight='bold')
    fig.text(.055,.875,'Each block compares 32 ReLU gates. The four diagonal blocks are within-layer correlations.',color=GRAY,size=11)
    history = load('depth.tsv')
    for k,scale in enumerate([1,5]):
        c,order = firing(scale)
        with (HERE/f'gates_{scale}.tsv').open('w') as f:
            writer=csv.writer(f,delimiter='\t',lineterminator='\n')
            names = [f'H{i//WIDTH+1}_{i%WIDTH}' for i in order]
            writer.writerow(['unit',*names])
            for name,row in zip(names,c[np.ix_(order,order)]):
                writer.writerow([name,*(f'{x:.6g}' for x in row)])
        m=c[np.ix_(order,order)]
        np.fill_diagonal(m,np.nan)
        ax=fig.add_axes([.055+.477*k,.215,.418,.562])
        im=ax.imshow(m,cmap=DIVERGE,vmin=-.6,vmax=.6,interpolation='nearest')
        for pos in (31.5,63.5,95.5):
            ax.axhline(pos,color=INK,lw=1)
            ax.axvline(pos,color=INK,lw=1)
        loc=np.arange(4)*32+15.5
        labels=['H1','H2','H3','H4']
        ax.set_xticks(loc,labels)
        ax.set_yticks(loc,labels)
        ax.tick_params(length=0,pad=5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f'Identity scale {scale}',pad=12,weight='bold')
        subset=[r for r in history if r['scale']==scale and r['step']==128]
        fig.text(.264+.477*k,.137,f"Four-layer chain coverage   {100*average(subset,'chain4'):.1f}%",ha='center',size=11,weight='bold')
    bar = fig.colorbar(im,cax=fig.add_axes([.475,.36,.011,.27]),orientation='vertical',ticks=[-.6,0,.6])
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=9,length=2)
    fig.text(.5,.066,'Seed 9501, step 128. Units sorted within each layer by correlation with the prediction. Colour limits ±0.6.',ha='center',size=10,color=GRAY)
    fig.text(.5,.029,'Coverage is the mean share of H1 units connected to H4 by three successive correlations above 0.5 across 20 runs.',ha='center',size=9.5,color=GRAY)
    save(fig,'layers.png')


if __name__=='__main__':
    main()
