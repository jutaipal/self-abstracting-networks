"""Current motifscan PWM track, with/without independent shoulder proposals."""
import argparse,gzip,json,hashlib,tempfile,time,itertools,collections
from pathlib import Path
import numpy as np
from scipy import sparse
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
def adm_affinity(adm,seq,groups):
    mono=np.asarray(adm['mono'],float);trans=np.asarray(adm['trans'],float)
    W=mono.shape[1]
    start=np.log2(np.maximum(mono[:,0],.001)/.25)
    tr=np.log2(np.maximum(trans.reshape(4,4,W-1),.001)/.25)
    mx=start.copy()
    for i in range(W-1):mx=np.max(mx[:,None]+tr[:,:,i],axis=0)
    best=mx.max();out=np.zeros(len(seq))
    for L,(ix,x) in groups.items():
        if L<W:continue
        win=np.lib.stride_tricks.sliding_window_view(x,W,axis=1)
        valid=(win<4).all(axis=-1);win=np.minimum(win,3);rev=3-win[...,::-1]
        def score(w):
            s=start[w[...,0]].copy()
            for i in range(W-1):s+=tr[w[...,i],w[...,i+1],i]
            return s
        out[ix]=(np.exp2(np.minimum(0,np.maximum(score(win),score(rev))-best))*valid).sum(axis=1)
    return out
def kmer_bank(seq):
    mats=[]
    for k in range(3,8):
        words=sorted({canon(''.join(w)) for w in itertools.product('ACGT',repeat=k)})
        idx={w:i for i,w in enumerate(words)}
        lut={w:idx[canon(w)] for w in map(''.join,itertools.product('ACGT',repeat=k))}
        rr=[];cc=[];vv=[]
        for i,s in enumerate(seq):
            c=collections.Counter(lut[w] for w in (s[j:j+k] for j in range(len(s)-k+1)) if w in lut)
            rr.extend([i]*len(c));cc.extend(c);vv.extend(c.values())
        m=sparse.csr_matrix((np.asarray(vv,np.float32),(rr,cc)),shape=(len(seq),len(words)))
        mats.append(m*float(2**((k-3)/2)))
    return sparse.hstack(mats,format='csr')
def count_ridge(bank,base,y,a,b,t):
    Z=sparse.hstack([sparse.csr_matrix(StandardScaler().fit(base[a]).transform(base)),bank],format='csr')
    best=(float('inf'),None)
    for alpha in [1,10,100,500,2000,10000]:
        m=Ridge(alpha=alpha,solver='lsqr',tol=1e-3,max_iter=150).fit(Z[a],y[a]);v=np.mean((m.predict(Z[b])-y[b])**2)
        if v<best[0]:best=(v,alpha)
    ab=np.r_[a,b];m=Ridge(alpha=best[1],solver='lsqr',tol=1e-3,max_iter=150).fit(Z[ab],y[ab])
    return m.predict(Z[t]),best[1]
def fit(X,y,a,b,t):
    Z=StandardScaler().fit(X[a]).transform(X);best=(float('inf'),None)
    for alpha in [1,10,100,500,2000]:
        m=Ridge(alpha=alpha).fit(Z[a],y[a]);v=np.mean((m.predict(Z[b])-y[b])**2)
        if v<best[0]:best=(v,alpha)
    ab=np.r_[a,b];m=Ridge(alpha=best[1]).fit(Z[ab],y[ab]);return m.predict(Z[t]),best[1]
def run(path,out,seeds=1,top_n=40,max_k=7,max_extension=2,adm=False,start_seed=0,kmers=False):
    seq,y=read(path);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    base=np.array([[len(s),*(s.count(b) for b in 'ACGT')] for s in seq],float)
    group=np.array([canon(s) for s in seq]);reb=np.array(['CGGGTAA' in s or 'TTACCCG' in s for s in seq]);bylen={}
    for L in sorted(set(map(len,seq))):
        ix=np.flatnonzero([len(s)==L for s in seq]);arr=np.array([['ACGT'.find(c) if c in 'ACGT' else 4 for c in seq[i]] for i in ix],dtype=np.int8);bylen[L]=(ix,arr)
    results=[];catalogues=[];evidence=[];bank=kmer_bank(seq) if kmers else None
    for seed in range(start_seed,start_seed+seeds):
        train,t=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=100+seed).split(seq,y,group))
        aa,bb=next(GroupShuffleSplit(n_splits=1,test_size=.4,random_state=200+seed).split(train,y[train],group[train]));a,b=train[aa],train[bb]
        r=y-Ridge(alpha=1).fit(base[a],y[a]).predict(base)
        if bank is not None:
            p,alpha=count_ridge(bank,base,y,a,b,t);e=(p-y[t])**2
            row=dict(split=seed,mode='kmer',representation='count_ridge',features=bank.shape[1],shoulders=0,mse=float(e.mean()),r2=float(r2_score(y[t],p)),reb1_mse=float(e[reb[t]].mean()),reb1_n=int(reb[t].sum()),alpha=alpha)
            results.append(row);print(json.dumps(row),flush=True)
        with tempfile.TemporaryDirectory() as d:
            def extremes(ix,label):
                q=ix[np.argsort(r[ix],kind='stable')];n=int(.35*len(q));p=[]
                for name,inds in [('high',q[-n:]),('low',q[:n])]:
                    f=Path(d)/(label+'_'+name+'.seq');f.write_text(''.join(seq[i]+'\n' for i in inds));p.append(str(f))
                return p
            da=extremes(a,'discovery');cb=extremes(b,'confirmation')
            for mode in ['localmax','shoulder']:
                variants=[];families={};adms=[];better_adms=[];nshould=0;start=time.monotonic()
                for sign in [1,-1]:
                    p=da if sign==1 else da[::-1];q=cb if sign==1 else cb[::-1]
                    opt=dict(min_k=5,max_k=max_k,top_n=top_n,max_extension=max_extension,count_threshold=8,length_rule='both',conditional='shard',refine_loop='single',z=3.,motif_z=3.,best_match=False,svg=False,adm=adm,threads=2)
                    if mode=='shoulder':opt.update(shoulder_confirmation=tuple(q),shoulder_opts=dict(max_proposals=30,max_parents=top_n))
                    res=tm.autoseed(*p,**opt);ev=res.get('shoulder_evidence',[]);nshould+=len(ev)
                    for e in ev:evidence.append(dict(split=seed,sign=sign,**e))
                    print('discovery',seed,mode,sign,'motifs',len(res['motifs']),'shoulders',len(ev),flush=True)
                    print('catalogue',seed,mode,sign,[(str(m.get('original_seed','')),str(m.get('refined_seed','')),str(m.get('family',''))) for m in res['motifs']],flush=True)
                    for i,m in enumerate(res['motifs']):
                        pwm=np.asarray(m['counts'],float);h=affinity(pwm,seq,bylen);variants.append(h)
                        fam=(sign,m.get('family',i+1));families.setdefault(fam,[]).append(h)
                        catalogues.append(dict(split=seed,mode=mode,sign=sign,family=str(fam[1]),original_seed=str(m.get('original_seed','')),refined_seed=str(m.get('refined_seed','')),pwm=pwm.tolist()))
                    for m in res.get('adm_motifs',[]):
                        h=adm_affinity(m['adm'],seq,bylen);adms.append(h)
                        if m.get('adm_better'):better_adms.append(h)
                        catalogues.append(dict(split=seed,mode=mode,sign=sign,representation='adm',original_seed=str(m.get('original_seed','')),refined_seed=str(m.get('refined_seed','')),adm_better=bool(m.get('adm_better')),mono=np.asarray(m['adm']['mono']).tolist(),trans=np.asarray(m['adm']['trans']).tolist()))
                    if adm:print('ADM catalogue',seed,mode,sign,[(m['refined_seed'],bool(m['adm_better'])) for m in res.get('adm_motifs',[])],flush=True)
                reps=[('variants',variants),('families',[np.maximum.reduce(v) for v in families.values()])]
                if adm:reps.extend([('adm_only',adms),('pwm_plus_better_adm',variants+better_adms)])
                for kind,H in reps:
                    X=np.column_stack([base]+H);p,alpha=fit(X,y,a,b,t);e=(p-y[t])**2
                    row=dict(split=seed,mode=mode,representation=kind,features=len(H),shoulders=nshould,mse=float(e.mean()),r2=float(r2_score(y[t],p)),reb1_mse=float(e[reb[t]].mean()),reb1_n=int(reb[t].sum()),alpha=alpha,seconds=time.monotonic()-start)
                    results.append(row);print(json.dumps(row),flush=True)
                (out/'results.json').write_text(json.dumps(results,indent=2));(out/'catalogues.json').write_text(json.dumps(catalogues,indent=2));(out/'shoulder_evidence.json').write_text(json.dumps(evidence,indent=2))
    return results
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data');p.add_argument('out');p.add_argument('--seeds',type=int,default=1);p.add_argument('--top-n',type=int,default=40);p.add_argument('--max-k',type=int,default=7);p.add_argument('--max-extension',type=int,default=2);p.add_argument('--adm',action='store_true');p.add_argument('--kmers',action='store_true');p.add_argument('--start-seed',type=int,default=0);a=p.parse_args();run(a.data,a.out,a.seeds,a.top_n,a.max_k,a.max_extension,a.adm,a.start_seed,a.kmers)
