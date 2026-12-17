"""R009 motif-first sequence geometry. Input: plain sequence lines or FASTA, optionally gzipped."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ[v]='2'
import argparse,csv,gzip,hashlib,json,pathlib,heapq
import numpy as np
from scipy.stats import binomtest
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import average_precision_score
from sklearn.cluster import HDBSCAN
import tss_motif as tm
import umap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
RC=str.maketrans('ACGT','TGCA')
def rc(s):return s.translate(RC)[::-1]
def canon(s):return min(s,rc(s))
def read(path):
    with (gzip.open if str(path).endswith('.gz') else open)(path,'rt') as f:
        seq=None
        for line in f:
            s=line.strip().upper()
            if s.startswith('>'):
                if seq:yield seq
                seq=''
            elif seq is None:yield s
            else:seq+=s
        if seq:yield seq
def sample(path,n,seed,length):
    h=[];seen=set()
    for s in read(path):
        if len(s)!=length or not set(s)<=set('ACGT'):continue
        c=canon(s);k=int.from_bytes(hashlib.blake2b((str(seed)+c).encode(),digest_size=8).digest(),'big')
        if c in seen:continue
        if len(h)<n:heapq.heappush(h,(-k,c));seen.add(c)
        elif k< -h[0][0]:
            _,old=heapq.heapreplace(h,(-k,c));seen.remove(old);seen.add(c)
    return sorted(seen)
def synth(o,seed):
    r=np.random.default_rng(seed);letters=np.array(list('ACGT'));truth={}
    words=['CCGGAAGT','TGACTCA','CACGTG','GGGCGGG','CAGGTGGC']
    for label,name in [(1,'signal'),(0,'background')]:
        with open(o/(name+'.seq'),'w') as f:
            for i in range(9000):
                s=r.choice(letters,170);hit=r.random(5)<[.40,.22,.12,.07,.035] if label else np.zeros(5,bool)
                for k,v in enumerate(hit):
                    if v:
                        w=words[k] if r.random()<.5 else rc(words[k]);p=5+31*k+int(r.integers(0,12));s[p:p+len(w)]=list(w)
                t=''.join(s);truth[canon(t)]=hit.astype(int);f.write(t+'\n')
    return o/'signal.seq',o/'background.seq',truth
def write(p,rows):
    if rows:
        with open(p,'w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
def encode(ss):
    return np.array([[{'A':0,'C':1,'G':2,'T':3}[c] for c in s] for s in ss],np.int8)
def score(X,mat):
    m=np.maximum(np.asarray(mat,float),0)+.5
    w=np.log2(4*m/m.sum(0));L=w.shape[1];best=np.full(len(X),-np.inf)
    for i in range(X.shape[1]-L+1):
        a=X[:,i:i+L];best=np.maximum(best,np.maximum(w[a,np.arange(L)].sum(1),w[3-a[:,::-1],np.arange(L)].sum(1)))
    return best
def kmers(X):
    q=np.zeros((len(X),1024),np.float32);powers=4**np.arange(4,-1,-1)
    for i in range(X.shape[1]-4):
        a=X[:,i:i+5];q[np.arange(len(X)),np.minimum(a@powers,(3-a[:,::-1])@powers)]+=1
    return q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-8)
def holm(p):
    ok=np.zeros(len(p),bool)
    for i,j in enumerate(np.argsort(p)):
        if p[j]>.05/(len(p)-i):break
        ok[j]=True
    return ok
def ap(z,y):
    idx=NearestNeighbors(n_neighbors=20).fit(z).kneighbors(return_distance=False)
    return float(average_precision_score(y,y[idx].mean(1)))
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--signal');p.add_argument('--background');p.add_argument('--smoke',action='store_true');p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=9100);p.add_argument('--max-per-class',type=int,default=25000);p.add_argument('--length',type=int,default=170);a=p.parse_args()
    o=pathlib.Path(a.out);o.mkdir(parents=True,exist_ok=True)
    if a.smoke or not a.signal or not a.background:raise ValueError('Provide the two exact autoseed files')
    truth={};sf,bf=a.signal,a.background
    raw_s=[v for v in read(sf) if len(v)==a.length and set(v)<=set('ACGT')]
    raw_b=[v for v in read(bf) if len(v)==a.length and set(v)<=set('ACGT')]
    assert len(raw_s)==len(raw_b)
    assert all(sorted(u)==sorted(v) for u,v in zip(raw_s,raw_b)), 'Not paired by nucleotide composition'
    # Deduplicate across both classes and strands; keep pairs intact.
    r=np.random.default_rng(a.seed);seen=set();pairs=[];rejected=0
    for i in r.permutation(len(raw_s)):
        u,v=canon(raw_s[i]),canon(raw_b[i])
        if u==v or u in seen or v in seen:
            rejected+=1;continue
        seen.update((u,v));pairs.append((u,v,int(i)))
    n=min(len(pairs),a.max_per_class);pairs=pairs[:n];s,b,source_rows=map(list,zip(*pairs))
    na=int(.6*n);nb=int(.8*n);part=[(s[:na],b[:na]),(s[na:nb],b[na:nb]),(s[nb:nb+2000],b[nb:nb+2000])]
    write(o/'paired_source_rows.tsv',[dict(source_row=i,split='discover' if k<na else 'confirm' if k<nb else 'evaluate' if k<nb+2000 else 'unused') for k,i in enumerate(source_rows)])
    both=[]
    write(o/'splits.tsv',[dict(split=name,label=y,sequence=t) for name,(u,v) in zip(['discover','confirm','evaluate'],part) for y,ss in [(1,u),(0,v)] for t in ss])
    (o/'input.json').write_text(json.dumps(dict(smoke=a.smoke,signal=str(sf),background=str(bf),signal_sha256=digest(sf),background_sha256=digest(bf),seed=a.seed,unique_per_class=n,raw_valid_pairs=len(raw_s),duplicate_pairs_rejected=rejected,source_commit='dbb14893464d0832880b303a3ed411544980a7d1',length=a.length,split_sizes=[list(map(len,x)) for x in part]),indent=2))
    for k,ss in [('a_signal',part[0][0]),('a_background',part[0][1])]: (o/(k+'.seq')).write_text('\n'.join(ss)+'\n')
    fit=tm.autoseed(str(o/'a_signal.seq'),str(o/'a_background.seq'),min_k=5,max_k=8,top_n=50,max_extension=2,count_threshold='auto',threads=2,svg=False,adm=False,best_match=True,length_rule='both',conditional='shard',z=3,motif_z=3)
    Xa,Xb,Xc=[encode(u+v) for u,v in part];ya,yb,yc=[np.r_[np.ones(len(u),int),np.zeros(len(v),int)] for u,v in part]
    catalog=[];A=[];C=[];pp=[]
    for j,m in enumerate(fit['motifs']):
        counts=np.asarray(m['counts'],float);sa=score(Xa,counts);sb=score(Xb,counts);sc=score(Xc,counts)
        cut=float(np.quantile(sa[ya==0],.99,method='higher'));hb=sb>=cut;k1=int(hb[yb==1].sum());k0=int(hb[yb==0].sum())
        h1=hb[yb==1];h0=hb[yb==0];win=int((h1&~h0).sum());loss=int((h0&~h1).sum());pv=float(binomtest(win,win+loss,.5,alternative='greater').pvalue) if win+loss else 1.
        catalog.append(dict(index=j,seed=str(m.get('refined_seed','')),tf=str(m.get('tf','')),family=str(m.get('family','')),counts=counts.tolist(),threshold=cut,confirm_signal=k1,confirm_background=k0,discordant_signal=win,discordant_background=loss,p=pv))
        bg=np.sort(sa[ya==0]);conv=lambda z:-np.log10((1+len(bg)-np.searchsorted(bg,z,side='left'))/(1+len(bg)))
        A.append(conv(sa));C.append(conv(sc));pp.append(pv)
    ok=holm(pp)
    for m,k in zip(catalog,ok):m['confirmed']=bool(k)
    (o/'motifs.json').write_text(json.dumps(catalog,indent=2));print('motifs proposed',len(catalog),'confirmed',int(ok.sum()),flush=True)
    maps={'GC':((Xc==1).mean(1)+(Xc==2).mean(1))[:,None],'kmer5_SVD30':TruncatedSVD(30,random_state=a.seed).fit(kmers(Xa)).transform(kmers(Xc))}
    if ok.any():
        F=np.array(C).T[:,ok];Fa=np.array(A).T[:,ok];maps['motif_full']=F;scale=1/np.maximum(Fa.std(0),.05);scale/=scale.min();maps['motif_balanced']=F*np.minimum(scale,3)
        np.savez_compressed(o/'feature_scores.npz',sequence=np.array(part[2][0]+part[2][1]),label=yc,unbalanced=F,balanced=maps['motif_balanced'],motif_indices=np.flatnonzero(ok))
    metrics=[];coordinates=[];plotmaps={}
    truthmat=np.array([truth[t] for t in part[2][0]+part[2][1]]) if truth else None
    for name,z in maps.items():
        variants=[(name,z)]
        if z.shape[1]>=2:variants.append((name+'_UMAP',umap.UMAP(n_neighbors=20,min_dist=.25,random_state=a.seed,n_jobs=1).fit_transform(z)))
        for key,z0 in variants:
            row=dict(method=key,dimensions=z0.shape[1],activity_neighbor_AP=ap(z0,yc),planted_macro_AP='',planted_rare_AP='',clusters='',noise_fraction='')
            if truthmat is not None:
                aps=[ap(z0,truthmat[:,i]) for i in range(5)];row.update(planted_macro_AP=float(np.mean(aps)),planted_rare_AP=aps[-1])
            if z0.shape[1]==2:
                cluster=HDBSCAN(min_cluster_size=25,min_samples=10).fit_predict(z0);row.update(clusters=int(len(set(cluster)-{-1})),noise_fraction=float(np.mean(cluster<0)));plotmaps[key]=z0
                coordinates.extend(dict(method=key,row=i,label=int(yc[i]),cluster=int(cluster[i]),x=float(u),y=float(v)) for i,(u,v) in enumerate(z0))
            metrics.append(row)
        write(o/'metrics.tsv',metrics);write(o/'coordinates.tsv',coordinates)
    if 'motif_balanced_UMAP' in plotmaps:
        z=plotmaps['motif_balanced_UMAP'];fig,axs=plt.subplots(2,3,figsize=(12,8));confirmed=np.flatnonzero(ok)
        for ax,key in zip(axs.flat,['kmer5_SVD30_UMAP','motif_balanced_UMAP']):
            ax.scatter(*plotmaps[key].T,c=yc,s=5,cmap='coolwarm',alpha=.6);ax.set_title(key+' (signal/input)')
        for ax,j in zip(axs.flat[2:],np.argsort(F.std(0))[::-1][:4]):
            ax.scatter(*z.T,c=F[:,j],s=5,cmap='viridis');ax.set_title(catalog[confirmed[j]]['seed'])
        for ax in axs.flat:ax.set_xticks([]);ax.set_yticks([])
        fig.suptitle('Sahu GP5d promoter sequences'+' | motif evidence overlays');fig.tight_layout();fig.savefig(o/'comparison.png',dpi=150)
    # Signal-only maps and cluster descriptions. Never select by activity labels.
    if ok.any():
        fig,axs=plt.subplots(2,3,figsize=(12,8));confirmed=np.flatnonzero(ok)
        zbase=umap.UMAP(n_neighbors=20,min_dist=.25,random_state=a.seed,n_jobs=1).fit_transform(maps['kmer5_SVD30'][yc==1])
        zfeat=umap.UMAP(n_neighbors=20,min_dist=.25,random_state=a.seed,n_jobs=1).fit_transform(maps['motif_balanced'][yc==1])
        cc=[]
        for ax,z,name in zip(axs.flat[:2],[zbase,zfeat],['kmer5','motif_balanced']):
            cl=HDBSCAN(min_cluster_size=25,min_samples=10).fit_predict(z)
            ax.scatter(*z.T,c=cl,s=6,cmap='tab20',alpha=.8);ax.set_title(name+' | HDBSCAN')
            write(o/(name+'_signal_coordinates.tsv'),[dict(row=i,cluster=int(k),x=float(u),y=float(v)) for i,(k,(u,v)) in enumerate(zip(cl,z))])
            for k in sorted(set(cl)):
                f=F[yc==1][cl==k]
                for j,midx in enumerate(confirmed):
                    cc.append(dict(method=name,cluster=int(k),size=len(f),seed=catalog[midx]['seed'],mean_evidence=float(f[:,j].mean()),global_mean=float(F[yc==1,j].mean())))
        for ax,j in zip(axs.flat[2:],np.argsort(F[yc==1].std(0))[::-1][:4]):
            ax.scatter(*zfeat.T,c=F[yc==1,j],s=5,cmap='viridis');ax.set_title(catalog[confirmed[j]]['seed'])
        for ax in axs.flat:ax.set_xticks([]);ax.set_yticks([])
        fig.suptitle('Sahu GP5d promoter sequences only | learned motif features');fig.tight_layout();fig.savefig(o/'signal_only.png',dpi=150)
        write(o/'signal_cluster_features.tsv',cc)
    print(json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__':main()
