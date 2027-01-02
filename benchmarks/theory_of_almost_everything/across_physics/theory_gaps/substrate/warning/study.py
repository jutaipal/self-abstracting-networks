"""Past-only warnings and optional observations. Integer costs and exact threshold sweeps."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from san.hasa.urhasa.experiment import ExperimentalUrHASA
import wire

HERE=Path(__file__).resolve().parent
PROGRAM=32+8*len((HERE/'wire.py').read_bytes())
TOL=[3,6,12]
SEED=872383
INPUTS=[s.split() for s in (HERE/'inputs.git').read_text().splitlines()]
assert len({r[0] for r in INPUTS})==20
people=lambda group:{f.split('-')[-1] for _,g,f in INPUTS if g==group}
assert people('train').isdisjoint(people('test'))


def data(folder,group):
    names=[]
    stacks=[]
    for sha,g,f in INPUTS:
        if g!=group:
            continue
        path=folder/f
        raw=path.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==sha
        a=np.loadtxt(path,dtype=np.int64)
        assert a.shape[1]==3 and a.min()>=0 and a.max()<64
        names.append(f)
        stacks.append(np.stack([a[k:k+len(a)-4] for k in range(5)],axis=1))
    z=np.concatenate(stacks)
    run=np.repeat(np.arange(len(names)),list(map(len,stacks)))
    return names,run,z[:,2::-1,:].copy(),z[:,3,1],z[:,4,1]


def features(h):
    # First choose a reference, then compose with an axis or maximum reading.
    def ref(j):
        return lambda a:None if a is not None else abs(h[:,0]-(32 if j==0 else h[:,j]))
    def sense(i):
        def grab(a):
            if a is None:
                return None
            z=a.max(axis=1) if i==3 else a[:,i]
            return z,z
        return grab
    p=ExperimentalUrHASA.probes(None,{j:ref(j) for j in range(3)},
                                {i:sense(i) for i in range(4)},depth=1)
    assert [4*t.word[0]+t.sensor for t in p]==list(range(12))
    return np.stack([t.low.astype(int) for t in p])


def counts(x,mask):
    # Every row is an >= threshold sweep for one feature.
    hist=np.array([np.bincount(v[mask],minlength=64) for v in x])
    return hist[:,::-1].cumsum(axis=1)[:,::-1]


def alarm(x,bad):
    n=len(bad)
    pos=int(bad.sum())
    assert 0<pos<n
    calls=counts(x,np.ones(n,bool))
    gain=counts(x,bad)*n-calls*pos
    candidates=np.flatnonzero(gain==gain.max())
    k=int(candidates[np.argmin(calls.ravel()[candidates])])
    return list(divmod(k,64)),float(0.5+gain.max()/(2*pos*(n-pos)))


def message(b,j=None,t=None):
    return bytes([b]) if j is None else bytes([128+b,j,t])


def select(x,now,z,y,e):
    # First minimize misses. Zero is required for a feasible contract.
    n=len(y)
    base=abs(now-y)>e
    misses=int(base.sum())
    calls=counts(x,np.ones(n,bool))
    old=counts(x,base)
    options=[(misses,6*n+8,message(0))]
    known=[]
    for b in range(1,7):
        step=64>>b
        wrong=abs(z//step*step+step//2-y)>e
        options.append((int(wrong.sum()),(6+b)*n+8,message(b)))
        errors=misses-old+counts(x,wrong)
        costs=7*n+24+calls*b
        ids=np.flatnonzero(errors==errors.min())
        k=int(ids[np.argmin(costs.ravel()[ids])])
        options.append((int(errors.min()),int(costs.ravel()[k]),message(b,*divmod(k,64))))
        known.append(dict(bits=b,always=int(wrong.sum()),best_gate=int(errors.min())))
    loss,fee,pick=min(options)
    return dict(miss=loss,strict_min_bits=None if loss else fee+PROGRAM,
                bits=fee+PROGRAM,packet=pick.hex(),sweep=known)


def save(out,name,value):
    (out/name).write_text(json.dumps(value,sort_keys=True,separators=(',',':'))+'\n')


def train(folder,out):
    names,run,h,z,y=data(folder,'train')
    x=features(h)
    now=h[:,0,1]
    plans={}
    for e in TOL:
        bad=abs(now-y)>e
        rule,ba=alarm(x,bad)
        plans[e]=dict(rule=rule,balanced=ba,plan=select(x,now,z,y,e))
    save(out,'frozen.json',dict(files=names,steps=len(y),program_bits=PROGRAM,plans=plans))
    null=[]
    idx=[np.flatnonzero(run==i) for i in range(len(names))]
    for seed in range(SEED,SEED+39):
        rng=np.random.default_rng(seed)
        offsets=[int(rng.integers(20,len(a)-19)) for a in idx]
        shifted=np.concatenate([np.roll(i,k) for i,k in zip(idx,offsets)])
        null.append(dict(seed=seed,offsets=offsets,
                         rules=[alarm(x,(abs(now-y)>e)[shifted])[0] for e in TOL]))
    save(out,'shifts.json',null)


if __name__=='__main__':
    train(Path(sys.argv[1]),Path(sys.argv[2]))
