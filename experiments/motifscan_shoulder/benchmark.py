"""Current motifscan PWM track, with/without independent shoulder proposals."""
import argparse,gzip,json,hashlib,tempfile,time
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score
import tss_motif as tm
from shoulder import canon
PREFIX='TGCATTTTTTTCACATC';SUFFIX='GGTTACGGCTGTT'
SHA='37ab263428486b578682bb693228ff099fc7cbe8a2fe240588b1df571661f641'
def read(path):
    data=Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest()!=SHA:raise ValueError('Unexpected gzip checksum')
    x=[];y=[]
    for line in gzip.decompress(data).decode().splitlines():
        s,v=line.split()
        if s.startswith(PREFIX) and s.endswith(SUFFIX):x.append(s[len(PREFIX):-len(SUFFIX)]);y.append(float(v))
    if len(x)!=9900:raise ValueError('Unexpected record count')
    return x,np.array(y)
def affinity(pwm,seq,groups):
    log=tm.log_odds(pwm);best=log.max(axis=0).sum();W=log.shape[1];rev=log[::-1,::-1];out=np.zeros(len(seq))
    for L,(ix,x) in groups.items():
        if L<W:continue
        pos=np.arange(W);win=np.lib.stride_tricks.sliding_window_view(x,W,axis=1)
        valid=(win<4).all(axis=-1);win=np.minimum(win,3)
        f=log[win,pos].sum(axis=-1);b=rev[win,pos].sum(axis=-1)
        out[ix]=(np.exp2(np.minimum(0,np.maximum(f,b)-best))*valid).sum(axis=1)
    return out
def fit(X,y,a,b,t):
    Z=StandardScaler().fit(X[a]).transform(X);best=(float('inf'),None)
    for alpha in [1,10,100,500,2000]:
        m=Ridge(alpha=alpha).fit(Z[a],y[a]);v=np.mean((m.predict(Z[b])-y[b])**2)
        if v<best[0]:best=(v,alpha)
    ab=np.r_[a,b];m=Ridge(alpha=best[1]).fit(Z[ab],y[ab]);return m.predict(Z[t]),best[1]
def run(path,out,seeds=1,top_n=40):
    seq,y=read(path);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    base=np.array([[len(s),*(s.count(b) for b in 'ACGT')] for s in seq],float)
    group=np.array([canon(s) for s in seq]);reb=np.array(['CGGGTAA' in s or 'TTACCCG' in s for s in seq]);bylen={}
    for L in sorted(set(map(len,seq))):
        ix=np.flatnonzero([len(s)==L for s in seq]);arr=np.array([['ACGT'.find(c) if c in 'ACGT' else 4 for c in seq[i]] for i in ix],dtype=np.int8);bylen[L]=(ix,arr)
    results=[];catalogues=[];evidence=[]
    for seed in range(seeds):
        train,t=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=100+seed).split(seq,y,group))
        aa,bb=next(GroupShuffleSplit(n_splits=1,test_size=.4,random_state=200+seed).split(train,y[train],group[train]));a,b=train[aa],train[bb]
        r=y-Ridge(alpha=1).fit(base[a],y[a]).predict(base)
        with tempfile.TemporaryDirectory() as d:
            def extremes(ix,label):
                q=ix[np.argsort(r[ix],kind='stable')];n=int(.35*len(q));p=[]
                for name,inds in [('high',q[-n:]),('low',q[:n])]:
                    f=Path(d)/(label+'_'+name+'.seq');f.write_text(''.join(seq[i]+'\n' for i in inds));p.append(str(f))
                return p
            da=extremes(a,'discovery');cb=extremes(b,'confirmation')
            for mode in ['localmax','shoulder']:
                variants=[];families={};nshould=0;start=time.monotonic()
                for sign in [1,-1]:
                    p=da if sign==1 else da[::-1];q=cb if sign==1 else cb[::-1]
                    opt=dict(min_k=5,max_k=7,top_n=top_n,max_extension=2,count_threshold=8,length_rule='both',conditional='shard',refine_loop='single',z=3.,motif_z=3.,best_match=False,svg=False,adm=False,threads=2)
                    if mode=='shoulder':opt.update(shoulder_confirmation=tuple(q),shoulder_opts=dict(max_proposals=30))
                    res=tm.autoseed(*p,**opt);ev=res.get('shoulder_evidence',[]);nshould+=len(ev)
                    for e in ev:evidence.append(dict(split=seed,sign=sign,**e))
                    print('discovery',seed,mode,sign,'motifs',len(res['motifs']),'shoulders',len(ev),flush=True)
                    for i,m in enumerate(res['motifs']):
                        pwm=np.asarray(m['counts'],float);h=affinity(pwm,seq,bylen);variants.append(h)
                        fam=(sign,m.get('family',i+1));families.setdefault(fam,[]).append(h)
                        catalogues.append(dict(split=seed,mode=mode,sign=sign,family=str(fam[1]),original_seed=str(m.get('original_seed','')),refined_seed=str(m.get('refined_seed','')),pwm=pwm.tolist()))
                for kind,H in [('variants',variants),('families',[np.maximum.reduce(v) for v in families.values()])]:
                    X=np.column_stack([base]+H);p,alpha=fit(X,y,a,b,t);e=(p-y[t])**2
                    row=dict(split=seed,mode=mode,representation=kind,features=len(H),shoulders=nshould,mse=float(e.mean()),r2=float(r2_score(y[t],p)),reb1_mse=float(e[reb[t]].mean()),reb1_n=int(reb[t].sum()),alpha=alpha,seconds=time.monotonic()-start)
                    results.append(row);print(json.dumps(row),flush=True)
                (out/'results.json').write_text(json.dumps(results,indent=2));(out/'catalogues.json').write_text(json.dumps(catalogues,indent=2));(out/'shoulder_evidence.json').write_text(json.dumps(evidence,indent=2))
    return results
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data');p.add_argument('out');p.add_argument('--seeds',type=int,default=1);p.add_argument('--top-n',type=int,default=40);a=p.parse_args();run(a.data,a.out,a.seeds,a.top_n)
