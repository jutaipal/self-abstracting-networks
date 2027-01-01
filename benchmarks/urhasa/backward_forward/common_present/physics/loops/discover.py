"""Select a coordinate on one graph. Forecast every missing edge on another."""
from collections import defaultdict
import csv
from fractions import Fraction as Q
import json
from pathlib import Path
import sys
import numpy as np
from san.hasa.urhasa import Language, Op, Writer, learn
from san.visionary import SemanticComposer,StructuralConcept
from prepare import add,path,split


POWERS=(1.,.5,2.,0.,-.5,-1.,-2.)


def index(v):
    t=(1e3/v)**2
    return 1.+8.06051e-5+2.480990e-2/(132.274-t)+1.74557e-4/(39.32957-t)


def vac(air):
    v=air
    for _ in range(6):
        v=air*index(v)
    return v


def library():
    # Formal elements represent the exponent of one independent positive port.
    # The search sees no meter readings. The same executable grammar represents
    # each allowed power and inverse. Log/exp form a separate supplied pair.
    source=Language('coordinates',tuple(Op('p'+str(q),1,lambda x,q=q:x*Q(q))
                                       for q in POWERS if q))
    target=Language('products',(Op('one',0,lambda:Q(0)),Op('mul',2,lambda a,b:a+b),
                  Op('div',2,lambda a,b:a-b),Op('sqrt',1,lambda a:a/2)))
    w=learn(source,target,symbols=lambda n:(Q(1),),max_ops=5,budget=5000,rounds=2)
    assert not w.missing
    replay=Writer.decode(w.encode(),source,target,symbols=lambda n:(Q(1),))
    terms={q:replay.write(('p'+str(q),0)) for q in POWERS if q}
    def ev(term,x):
        if term==0:
            return x
        k,*children=term
        ops={'one':lambda:1.,'mul':np.multiply,'div':np.divide,'sqrt':np.sqrt}
        return ops[k](*(ev(t,x) for t in children))
    return lambda q,x:ev(terms[q],x),dict(terms=terms,packet=w.encode(),
                    attempts=w.history[-1].attempts,stages=len(w.history))


def signs():
    # SC supplies roles. The meanings +1 and -1 are external conventions.
    def role(name):
        return StructuralConcept(name,'science','discrete_atomic','fast_micro',
                                 'branched_tree',.5,.5,.5)
    sc=SemanticComposer()
    modes=('nested_inject','contrast_peel')
    plans=[sc.compose(base=role('path'),inject=[role('step')],mode=m,target_medium='science')
           for m in modes]
    weights={'nested_inject':1,'contrast_peel':-1}
    return tuple(weights[plan.mode] for plan in plans)


def routes(forest,questions,weights=(1,-1)):
    g=defaultdict(list)
    for k,(a,b,*_) in enumerate(forest,1):
        assert path(g,a,b) is None
        add(g,a,b,k)
    walks=[path(g,a,b) for a,b,*_ in questions]
    assert all(walks)
    w=np.zeros((len(questions),len(forest)))
    for i,walk in enumerate(walks):
        for j in walk:
            w[i,abs(j)-1]=weights[int(j<0)]
    return w,walks


def direct(forest,questions):
    # Solve for arbitrary node potentials by least squares. The differences
    # within connected components are unique even though their origins are not.
    ids={s:i for i,s in enumerate(sorted({s for a,b,*_ in forest for s in (a,b)}))}
    def incidence(rows):
        ret=np.zeros((len(rows),len(ids)))
        for i,(a,b,*_) in enumerate(rows):
            ret[i,ids[b]]=1
            ret[i,ids[a]]=-1
        return ret
    f=incidence(forest)
    h=incidence(questions)
    weights=h@np.linalg.pinv(f)
    assert np.max(abs(weights@f-h))<1e-10
    return weights


def apply(w,values,q,power=np.power):
    # values has row dimension (datasets, forest edges). The matrix maps
    # the forest to missing edges, preserving signed orientations.
    x=vac(np.asarray(values,dtype=float))/500.
    coord=np.log(x) if q==0 else power(x,q)
    y=coord@w.T
    if q==0:
        v=np.exp(y)*500.
    else:
        ok=y>0
        v=power(np.where(ok,y,1.),1./q)*500.
        v=np.where(ok,v,np.nan)
    # Refuse extrapolation beyond the air correction's domain.
    v=np.where((v>185)&(v<1700),v,np.nan)
    return v/index(v)


def all_forms(w,values,power=None):
    fn=(lambda x,q:power(q,x)) if power else np.power
    return np.stack([apply(w,values,q,fn) for q in POWERS],axis=-2)


def errors(pred,true):
    # Each failure to predict pays the entire 300 nm catalogue width.
    return np.where(np.isfinite(pred),abs(pred-true),300.).mean(axis=-1)


def values(rows):
    return np.array([r[2] for r in rows],dtype=float)


def train(table,weights,fn):
    keep,hide=split(table)
    w,walks=routes(keep,hide,weights)
    pred=all_forms(w,values(keep),fn)
    independent=all_forms(direct(keep,hide),values(keep))
    np.testing.assert_allclose(pred,independent,atol=1e-8,rtol=0,equal_nan=True)
    loss=errors(pred,values(hide))
    winner=POWERS[np.argmin(loss)]
    return winner,dict(training_mae=loss.tolist(),powers=POWERS,chosen=winner,paths=walks)


def run(blind,out):
    def read(name):
        with (blind/(name+'.csv')).open() as fp:
            return list(csv.reader(fp))
    fn,trace=library()
    weights=signs()
    assert weights==(1,-1)
    q,meta=train(read('learn'),weights,fn)
    # The transformation is now frozen, before the second ion is accessed.
    known=read('measured')
    queries=read('missing')
    assert all(len(row)==2 for row in queries)
    w,walks=routes(known,queries,weights)
    ordinary=direct(known,queries)
    np.testing.assert_allclose(ordinary,w,atol=1e-10,rtol=0)
    pred=all_forms(w,values(known),fn)
    linear=all_forms(ordinary,values(known))
    np.testing.assert_allclose(pred,linear,atol=1e-8,rtol=0,equal_nan=True)
    ours=pred[POWERS.index(q)]
    assert np.isfinite(ours).all()
    refs={'selected':ours,'direct':linear[POWERS.index(q)],'wavelength':pred[0],
          'known_reciprocal':linear[POWERS.index(-1.)],
          'median':np.full(len(queries),np.median(values(known)))}
    def safe(v):
        return [x if np.isfinite(x) else None for x in v]
    meta.update(trace=trace,walks=walks,queries=queries,forecasts={k:safe(v) for k,v in refs.items()})
    out.mkdir(parents=True,exist_ok=True)
    (out/'forecasts.json').write_text(json.dumps(meta,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(q,meta['training_mae'],len(queries))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
