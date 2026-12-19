"""Reconstruct known DREAM cohorts and build a disjoint 1M nested training
split plus a 50k confirmation set unused by the named prior studies.
All use sampling/canonicalization from archived code; only raw train
labels and the original validation labels will be used for fitting.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from dream_scale_data import sample
T=bytes.maketrans(b'ACGT',b'TGCA')
def key(z):
    b=bytes(z);return min(b,b.translate(T)[::-1])
def h(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def main():
    d=np.load('scaled.npz')
    xt,yt,st=d['xt'],d['yt'],d['seqt'];x,y,s=d['x'],d['y'],d['seq']
    assert (len(x),len(xt))==(340000,71103)
    seen={key(z) for z in np.r_[s,st]}; assert len(seen)==411103
    valx,valy,vals,_=sample(['data/validation-00000-of-00001.parquet'],0,1729)
    v9=np.random.default_rng(9067).permutation(len(vals))
    v8=np.random.default_rng(9068).permutation(len(vals))
    ids=[i for i in v9 if key(vals[i]) not in seen][:150000]
    old50=ids[:50000]
    assay_seen=seen|{key(z) for z in vals[old50]}
    assay=[i for i in v8 if key(vals[i]) not in assay_seen][:50000]
    seen.update(map(key,vals[ids]))
    assert len(seen)==561103
    paths=sorted(Path('data').glob('train-*.parquet'))
    _,_,s2,_=sample(paths,420000,8432)
    sec=[key(z) for z in s2 if key(z) not in seen][:325000]
    assert len(sec)==325000
    seen.update(sec);assert len(seen)==886103
    del s2,sec
    rep=[i for i in v9 if key(vals[i]) not in seen][:250000]
    seen.update(map(key,vals[rep]));assert len(seen)==1136103
    _,_,sr,_=sample(paths,800000,18201)
    rp=[key(z) for z in sr if key(z) not in seen][:600000]
    assert len(rp)==600000
    seen.update(rp);assert len(seen)==1736103
    del rp,sr
    seen.update(map(key,vals[assay]))
    excluded=len(seen)
    elig=[i for i in np.random.default_rng(9069).permutation(len(vals)) if key(vals[i]) not in seen]
    fresh=elig[:50000];assert len(fresh)==50000
    seen.update(map(key,vals[fresh]));assert len(seen)==excluded+50000
    np.save('x_eval.npy',np.vstack([x[300000:],xt,valx[fresh]]))
    np.save('y_validation.npy',y[300000:320000])
    np.save('y_eval.npy',np.r_[y[320000:],yt,valy[fresh]])
    print('fresh',len(fresh),'eligible',len(elig),'previous unique excluded',excluded,flush=True)
    del valx,valy,vals
    xa,ya,sa,_=sample(paths,1200000,17291)
    extra=[i for i,t in enumerate(sa) if key(t) not in seen][:700000]
    assert len(extra)==700000
    assert len({key(t) for t in sa[extra]})==700000
    train=np.vstack([x[:300000],xa[extra]])
    ty=np.r_[y[:300000],ya[extra]]
    np.save('x_train.npy',train);np.save('y_train.npy',ty)
    meta=dict(ntrain=len(train),ntrain_original=300000,ntrain_new=700000,nval=20000,nrandom=20000,ndesigned=len(xt),nfresh=len(fresh),prior_unique_excluded=excluded,fresh_eligible=len(elig),
              train_sha256=h(train),train_y_sha256=h(ty),eval_x_sha256=h(np.load('x_eval.npy')),validation_y_sha256=h(y[300000:320000]),
              original_holdout_seed=9067,assay_holdout_seed=9068,new_holdout_seed=9069,new_train_seed=17291)
    Path('split_manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta,flush=True)
if __name__=='__main__':main()
