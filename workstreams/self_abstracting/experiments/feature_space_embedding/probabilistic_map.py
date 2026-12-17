"""R007: probabilistic feature geometry. Labels reserved for evaluation."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
from benchmark import synth,discover,embed,metrics,map_scores
from expand import expand
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
import csv,json,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).parent/'r007'
OUT.mkdir(exist_ok=True)
def mixture(a,x,g):
    # Two independent-Bernoulli classes; higher average rate called active.
    A=a[:,g].astype(float); X=x[:,g].astype(float)
    p=.15; q0=np.clip(A.mean(0)*.7,.01,.98); q1=np.clip(A.mean(0)+.4,.02,.99)
    def prob(B):
        return expit(np.log(p/(1-p))+B@np.log(q1/q0)+(1-B)@np.log((1-q1)/(1-q0)))
    for _ in range(100):
        z=prob(A); p=np.clip(z.mean(),.001,.999)
        q1=np.clip((z@A+.5)/(z.sum()+1),.005,.995)
        q0=np.clip(((1-z)@A+.5)/((1-z).sum()+1),.005,.995)
    if q1.mean()<q0.mean(): p=1-p; q0,q1=q1,q0
    return prob(a[:,g]),prob(X),dict(p=float(p),q0=q0.tolist(),q1=q1.tolist())

def write(name,rows):
    if not rows:return
    with open(OUT/name,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)

def main():
    rows=[];coords=[];cats=[]
    cases=[('synthetic',s) for s in range(6210,6214)]+[('null',6210),('null',6211),('digits',6210)]
    for case,seed in cases:
        if case=='digits':
            X,Y=load_digits(return_X_y=True); ix=np.random.default_rng(seed).permutation(len(X));X=(X>=8).astype(np.uint8)
            a,b,x=X[ix[:700]],X[ix[700:1400]],X[ix[1400:]];y=np.eye(10,dtype=int)[Y[ix[1400:]]];truth=[]
        else:a,b,x,y,truth=synth(seed,case=='null')
        base,edges,_=discover(a,b);core,groups,tests,accepted=expand(a,b)
        cat=dict(case=case,seed=seed,groups=groups,pair_groups=base,cores=core,tests=tests,accepted=accepted,truth=truth)
        cats.append(cat)
        if case=='null' or len(groups)<2:
            (OUT/'catalogues.json').write_text(json.dumps(cats,default=lambda v:v.item(),indent=2));continue
        pa=[];px=[];pars=[]
        for g in groups:
            u,v,p=mixture(a,x,g);pa.append(u);px.append(v);pars.append(p)
        pa=np.array(pa).T;px=np.array(px).T
        # Equalise expected per-feature squared distance, with at most 3x scale.
        scale=np.clip(1/np.maximum(pa.std(0),.05),1,15);scale/=np.min(scale);scale=np.minimum(scale,3)
        cat.update(mixture=pars,scale=scale.tolist())
        (OUT/'catalogues.json').write_text(json.dumps(cats,default=lambda v:v.item(),indent=2))
        sel=sorted(set(sum(groups,[])));f=map_scores(x,groups)
        maps={'raw_full':x,'means_full':f,'posterior_full':px,'balanced_full':px*scale,
              'raw_PCA':embed(x,seed,'pca'),'raw_tSNE':embed(x,seed,'tsne'),
              'selected_tSNE':embed(x[:,sel],seed,'tsne'),
              'pair_tSNE':embed(map_scores(x,base),seed,'tsne') if len(base)>=2 else embed(f,seed,'tsne'),
              'expanded_tSNE':embed(f,seed,'tsne'),'posterior_tSNE':embed(px,seed,'tsne'),
              'balanced_tSNE':embed(px*scale,seed,'tsne'),
              'balanced_PCA':embed(px*scale,seed,'pca')}
        for name,z in maps.items():
            ap,macro,acc=metrics(z,y)
            rows.append(dict(case=case,seed=seed,method=name,groups=len(groups),selected=len(sel),macro_ap=macro,rare_ap=ap[-1] if case=='synthetic' else '',accuracy=acc,per_feature_ap=json.dumps(ap)))
            if z.shape[1]==2:
                for i,(u,v) in enumerate(z):coords.append(dict(case=case,seed=seed,method=name,row=i,x=float(u),y=float(v),labels=''.join(map(str,y[i]))))
        write('metrics.tsv',rows);write('coordinates.tsv',coords)
        if seed==6210:
            names=['raw_PCA','raw_tSNE','pair_tSNE','expanded_tSNE','posterior_tSNE','balanced_tSNE']
            fig,axs=plt.subplots(2,3,figsize=(12,7.4))
            for ax,name in zip(axs.flat,names):
                z=maps[name]
                if case=='digits':ax.scatter(*z.T,s=10,c=y.argmax(1),cmap='tab10',alpha=.8,linewidths=0)
                else:
                    ax.scatter(*z[y[:,-1]==0].T,s=5,c='#aab4bf',alpha=.45,linewidths=0)
                    ax.scatter(*z[y[:,-1]==1].T,s=22,c='#b82b43',alpha=.9,linewidths=0)
                ap,macro,acc=metrics(z,y)
                ax.set_title(name.replace('_',' ')+' | AP '+format(macro,'.3f'));ax.set_xticks([]);ax.set_yticks([])
            fig.suptitle('Feature-first maps | '+case+' | rare 2% mechanism in red' if case!='digits' else 'Feature-first maps | digits (labels only for color/evaluation)')
            fig.tight_layout();fig.savefig(OUT/(case+'.png'),dpi=160);plt.close(fig)
        print(case,seed,'groups',len(groups),[(r['method'],round(r['macro_ap'],3),r['rare_ap']) for r in rows[-len(maps):]],flush=True)
    (OUT/'environment.txt').write_text(sys.version+'\n'+str(np.__version__)+'\n')
if __name__=='__main__':main()
