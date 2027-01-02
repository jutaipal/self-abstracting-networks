"""Compare complete transcripts. Learn a small composition program independently."""
from collections import Counter
from itertools import product
from pathlib import Path
import json
import numpy as np
from fit import save
from san.hasa.urhasa import Language,Op,learn,Writer
from exceptions.design import read as earlier
from intervene.discover import commands,read as prior,reader

OUT=Path(__file__).parent/'results'
PREV=OUT.parents[1]/'intervene'/'results'


def read(k):
    return json.loads((OUT/(k+'.json')).read_text())


def origins(codes,y):
    return [y]+[x for x in codes if (x^y).bit_count()==2]


def old_certificate():
    codes=earlier('model')['tables']
    search=prior('search')['devices']
    programs=prior('programs')
    records={}
    with np.load(PREV/'effects.npz') as observed:
        for seed,panel in prior('interfaces').items():
            compiled=commands(panel)
            assert compiled==programs[seed]
            # Closure. The empty program reaches home. Each display token
            # is realized and each button stays inside the reachable set.
            states=set()
            for w in compiled['words']:
                s=panel['home']
                for j in w:
                    s=panel['transitions'][j][s]
                states.add(s)
            assert all(set(t)<=states for t in panel['transitions'])
            records[seed]={}
            for y in codes:
                xs=origins(codes,y)
                fold=int(y in search[seed+'_0_0']['roots'])
                keys=sorted(k for k in observed if k.startswith(seed+'_') and k.endswith('_'+str(fold)))
                assert all(not set(xs)&set(search[k]['roots']) for k in keys)
                q=np.arange(20)
                index=2*(np.array(xs)[:,None]>>q&1)+(y>>q&1)
                # Predict every answer using calibration inputs alone.
                cube=np.stack([observed[k][:,q,index].transpose(1,0,2) for k in keys])
                signatures=cube.reshape(len(keys),len(xs),-1)
                clean=signatures[:,0]
                assert (clean==clean[0]).all()
                differences=signatures!=clean[0]
                witnesses=[]
                for a in differences:
                    witnesses.append([None if not v.any() else int(v.argmax()) for v in a[1:]])
                equivalent=[[i,x] for i,a in enumerate(witnesses)
                            for x,w in zip(xs[1:],a) if w is None]
                records[seed][y]=dict(origins=xs,witnesses=witnesses,equivalent=equivalent,
                                      clean_certified=not bool(equivalent),inputs=int(len(states)*len(q)))
    truth=records[min(records)]
    print('no clean certificate',sum(not v['clean_certified'] for v in truth.values()),
          'unresolved alternatives',sum(len(v['equivalent']) for v in truth.values()))
    save(OUT/'insufficiency.json',records)


def boolean_program(values):
    bits=(0,1)
    source=Language.finite('observed effects',bits,[
           Op('joint',2,lambda a,b:values[2*a+b])])
    target=Language.finite('Boolean gates',bits,[Op('and',2,lambda a,b:a&b),
           Op('or',2,lambda a,b:a|b),Op('not',1,lambda a:1-a)])
    fit=learn(source,target,max_ops=8,budget=10000,rounds=0)
    assert not fit.missing
    loaded=Writer.decode(fit.encode(),source,target)
    term=loaded.write(('joint',0,1))
    return dict(code=fit.encode(),term=term,attempts=fit.history[-1].attempts),(
        lambda a,b:target.evaluate(term,int(a),int(b)))


def infer():
    observe=reader(read('fits')['88101']['fit'])
    counts=Counter()
    for i,*row in read('ordinary'):
        b,u,v,j=[observe(5*i,z) for z in row]
        counts[int(u!=b),int(v!=b),int(j!=b)]+=1
    empirical={k[:2]:k[2] for k in counts}
    assert len(counts)==len(empirical)==4
    values=[empirical[a,b] for a,b in product(range(2),repeat=2)]
    result,op=boolean_program(values)
    assert all(op(a,0)==a and op(a,b)==op(b,a) and op(op(a,b),c)==op(a,op(b,c))
               for a,b,c in product(range(2),repeat=3))
    result.update(values=values,counts=[[*k,n] for k,n in sorted(counts.items())])
    print(result)
    save(OUT/'composition.json',result)


def pulse_space(codes):
    result,op=boolean_program(read('composition')['values'])
    assert result['code']==read('composition')['code']
    def response(x,m,i):
        b=x>>(5*i)&1
        e=0
        for j in range(4):
            if m>>j&1:
                e=op(e,(x>>(5*i+1+j)&1)!=b)
        return int(e!=b)
    return np.array([[[response(x,m,i) for i in range(4)] for m in range(16)] for x in codes])


if __name__=='__main__':
    old_certificate()
    infer()
