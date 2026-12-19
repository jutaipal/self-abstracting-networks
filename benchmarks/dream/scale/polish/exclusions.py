"""Reconstruct exclusions from the spectral, assay, interaction and replication studies."""
from pathlib import Path
import hashlib,json
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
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
    _,_,sa,_=sample(paths,1200000,17291)
    extra=[key(t) for t in sa if key(t) not in seen][:700000]
    assert len(extra)==700000
    seen.update(extra)
    ids=[i for i in np.random.default_rng(9070).permutation(len(vals)) if key(vals[i]) not in seen]
    pick=ids[:75000]
    assert len(pick)==75000 and len({key(z) for z in vals[pick]})==75000
    print('previous unique',len(seen),'eligible',len(ids),'picked',len(pick),'input hash',h(valx[pick]))
    np.savez('confirm.npz',x=valx[pick],y=valy[pick])

if __name__=='__main__':
    main()

