"""Neural-only calibration, formal benefit synthesis, and matched randomisation."""
from pathlib import Path
import sys, json, hashlib, operator
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import Study
from transfer import writer, Worker, MissionSpec, PillarProposal, SemanticComposer
from models import UrHASA, Language, Op, generators
from san.hasa.gates import Tier0Gatekeeper
from san.eval.metrics import detect_overfitting_and_memorization as inspect_effects

BASIS=Language("operations",tuple(Op(n,2,o) for n,o in
    [('add',operator.add),('sub',operator.sub),('mul',operator.mul)]))
OBJECTIVE=Language("squared errors",(Op("improvement",2,lambda e,c:e*e-(e-c)*(e-c)),))
NAMES=('RNA_to_ATAC','ATAC_to_RNA')
GRID=[0,.00025,.0005,.001,.002,.004,.008,.016,.032]
ALPHA=.05/6
SUP='variant_effect_suppression'
NEG='negative_effect_overoptimism'

def derive():
    w=UrHASA.fit(OBJECTIVE,BASIS,symbols=generators,rounds=0,max_ops=4,budget=30000).forward
    term=w.write(('improvement',0,1))
    trace=dict(formula=term,attempts=w.history[0].attempts,writer_bits=len(w.encode()))
    # Independently check the returned term on integer and floating point arrays.
    u,v=np.mgrid[-12:13,-12:13]
    assert np.array_equal(BASIS.evaluate(term,u,v),u**2-(u-v)**2)
    def gain(r,d):
        a=BASIS.evaluate(term,r,d)
        np.testing.assert_allclose(a,r**2-(r-d)**2,atol=1e-11,rtol=1e-9)
        return float(a.mean())
    return gain,trace

def pairs(depth,base):
    # Use the strongest baseline loading to read the rank-one coordinate.
    b=base[:,np.argmax(base.var(0))]
    q=np.array([np.searchsorted(np.quantile(x,[.2,.4,.6,.8]),x) for x in depth.T])
    group=5*q[0]+q[1]
    blocks=[np.flatnonzero(group==k) for k in range(25)]
    blocks=[x[np.argsort(b[x],kind='stable')] for x in blocks if len(x)>1]
    ab=np.vstack([x[:len(x)//2*2].reshape(-1,2) for x in blocks])
    assert len(np.unique(ab))==ab.size and np.all(group[ab[:,0]]==group[ab[:,1]])
    return ab

def matched(base,d,y,depth,n,seed,gain):
    # Swapping whole residual rows preserves their feature covariance. The norm
    # of the correction cancels. Sum signed exchange contrasts in batches.
    residual=y-base
    ab=pairs(depth,base)
    i,j=ab.T
    delta=-2*np.sum((residual[i]-residual[j])*(d[i]-d[j]),axis=1)/residual.size
    g=gain(residual,d)
    rng=np.random.default_rng(seed)
    draws=rng.integers(0,2,size=(n,len(i)),dtype=np.int8)
    gains=g+draws@delta
    for z in [0,n-1]:
        perm=np.arange(len(y))
        touched=ab[draws[z].astype(bool)]
        perm[touched]=touched[:,::-1]
        np.testing.assert_allclose(gains[z],gain(residual[perm],d),atol=1e-12,rtol=1e-10)
    return g,gains,draws,ab

def correction(worker,b,f):
    z=np.column_stack((b.ravel(),f.ravel()))
    out=np.concatenate([worker.apply(v) for v in np.array_split(z,1+len(z)//65536)])
    return out.reshape(b.shape)-b

def fingerprint(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def train(root,dest):
    # This function never opens EB data.
    s=Study(root,'NE',0)
    gain,trace=derive()
    op,translate=writer()
    bags=[[],[]]; rows=[]; draws={}
    for k,t in enumerate(s.times):
        tr,te=s.split(k)
        assert te.tolist()==[k]
        X,_=s.panels(str(t),tr)
        R=s.centred(tr,X)
        ii=np.random.default_rng(541+k).choice(len(R[k][0]),256,replace=False)
        for m in (0,1):
            B,F=s.maps(tr,R,m)
            x,y=R[k][m],R[k][1-m]
            b,f=x@B,x@F
            # Only a noise-scale estimate uses the complete neural validation library.
            actual,dist,_,_=matched(b,f-b,y,s.depth[k],1999,6123+2*k+m,gain)
            mse=np.mean((y-b)**2)
            draws[f'n{k}_{m}']=dist/mse
            rows.append(dict(day=float(t),direction=NAMES[m],gain=actual/mse,
                           null995=float(np.quantile(dist/mse,.995))))
            bags[m].append((b[ii],f[ii],y[ii]))
    bound=max(r['null995'] for r in rows)
    floor=next((v for v in GRID if v>=bound),None)
    workers=[];sc=[]
    for m in (0,1):
        b,f,y=[np.stack(z).ravel() for z in zip(*bags[m])]
        g=np.repeat(np.arange(8),256*128)
        w=Worker(g,op)
        w.sc=SemanticComposer().compose_numeric((f-b)[:,None],y,base_pred=b,groups=g,
                       feature_names=['higher_rank_correction'],seed=4819)
        workers.append(w)
        report=w.sc.report_
        sc.append(dict(direction=NAMES[m],accepted=bool(w.sc.base_injection_accepted_),
               base_audit=report.audit_mse_base,augmented_audit=report.audit_mse_injected,
               age_groups=len(np.unique(g)),outputs_sha256=fingerprint(correction(w,b,f))))
    frozen=dict(gain=trace,translator=translate,grid=GRID,calibration=rows,max_null995=bound,
                floor=floor,alpha=ALPHA,sc=sc)
    dest.mkdir(exist_ok=True,parents=True)
    (dest/'rule.json').write_text(json.dumps(frozen,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(dest/'neural_null.npz',**draws)
    print(trace,bound,floor,sc,flush=True)
    return workers,gain,floor

if __name__=='__main__':
    train(*map(Path,sys.argv[1:3]))
