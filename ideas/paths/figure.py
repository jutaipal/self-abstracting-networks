"""Example chosen for training-side cancellation among final weak-tag winners."""
import study
import deep
import mine
from path_summary import load, ROOT
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def draw():
    units = load('sources')
    winners = units.query("task=='weak' and step==256 and chosen==1")
    row = winners.loc[winners.cancel.idxmax()]
    source,layer,seed = int(row.unit),int(row.layer-1),int(row.seed)
    assert (seed,layer,source)==(19105,2,24)
    x,y,xt,truth,events=study.data(seed,'weak')
    net=next(deep.train(x,y,deep.start(seed,x.shape[1]),(256,),.004))[1]
    training,test=mine.trace(x,net),mine.trace(xt,net)
    _,f = mine.deletion(net,training,layer,[source],True)
    d,parts=mine.deletion(net,test,layer,[source],True)
    h=test[0][layer][:,source]
    children=np.argsort(-mine.energy(f[:,0,:]))[:6]
    colors=['#087c73','#225a98','#b45226']
    ink='#142f45'
    plt.rcParams.update({'font.size':10,'text.color':ink,'ytick.color':ink,'xtick.color':ink,
                         'axes.labelcolor':ink,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#9aafbe','axes.titleweight':'bold'})
    fig,ax = plt.subplots(1,3,figsize=(13.3,4.3),gridspec_kw={'width_ratios':[1.15,1.1,1]})
    fig.subplots_adjust(left=.055,bottom=.23,top=.76,right=.978,wspace=.34)
    fig.text(.02,.928,'From variable branches to a direct connection',fontsize=17,weight='bold')
    fig.text(.02,.855,'Weak distraction   /   Seed 19105   /   Hidden layer 3, unit 24   /   Selected for strong cancellation on training inputs',fontsize=10)
    a,b,c=ax
    v=units.query("task=='weak' and seed==19105 and unit==24 and layer==3").sort_values('step')
    for field,col,label in zip(['cofire','parent','ratio'],colors,['Co-firing','Rule alignment','Error ratio']):
        a.plot(range(5),v[field],color=col,lw=2,marker='o',ms=5,label=label)
    a.axhline(.1,color=colors[2],ls=':',lw=1.)
    a.set_xticks(range(5),v.step)
    a.set_ylim(0,.85)
    a.set_xlabel('Training step')
    a.set_title('A   When the shortcut appears',loc='left',fontsize=11)
    a.legend(ncol=2,loc='lower left',bbox_to_anchor=(-.09,-.43),fontsize=8,frameon=False)
    active=np.flatnonzero(h>0)
    order=active[np.argsort(h[active])]
    m=parts[order,0,:][:,children].T
    lo=np.quantile(abs(m),.985)
    im=b.imshow(m,aspect='auto',interpolation='nearest',cmap='RdBu',vmin=-lo,vmax=lo)
    b.set_yticks(range(6),[f'H4.{j}' for j in children])
    b.set_xticks([0,len(order)-1],['Low','High'])
    b.set_xlabel('Source activity on held-out cases')
    b.set_title('B   Six strongest branches',loc='left',fontsize=11)
    bar=fig.colorbar(im,cax=b.inset_axes([.12,-.295,.76,.045]),orientation='horizontal')
    bar.ax.tick_params(labelsize=8)
    bar.set_label('Signed contribution',fontsize=8,labelpad=1)
    for i,mask in enumerate((~events[:,0], events[:,0]&~events[:,1],events[:,1])):
        c.scatter(h[mask],d[mask,0],s=10,alpha=.56,color=colors[i],
                  label=['Neither','Parent only','Exception'][i],edgecolor='none')
    c.plot([0,h.max()],[0,row.beta*h.max()],color=ink,lw=1.7)
    c.set_xlabel('Source activity')
    c.set_ylabel('Output lost on deletion')
    c.set_title('C   All 32 branches together',loc='left',fontsize=11)
    c.legend(loc='lower left',bbox_to_anchor=(-.17,-.43),ncol=2,frameon=False,fontsize=8)
    fig.savefig(ROOT/'bypass.png',dpi=150,bbox_inches='tight',pad_inches=.18)
    print('Strongest child indices',children,'active test rows',len(order))


if __name__=='__main__':
    draw()
