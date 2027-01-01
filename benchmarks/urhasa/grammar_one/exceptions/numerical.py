"""Post-freeze numerical validation. Full ledgers are for evaluation only."""
from itertools import combinations
import numpy as np
from fit import save
from evaluate import tup
from sharing.check_blind import hidden
from sharing.simulator import scalar
from sharing.learn import response_table,decode
from .design import OUT,read


def constant(abc,term,point):
    # Independent Python integer arithmetic. No vectorized simulator shortcuts.
    if type(term) is int:
        return int(point[term])
    op,left,right=term
    a,b,c=map(int,abc[int(op[1:])])
    u=constant(abc,left,point)
    v=constant(abc,right,point)
    return a*u+b*v+c*u*v


def numerical(abc,record,seed):
    tests=[record['tests']['u'+str(i)] for i in range(4)]
    rng=np.random.default_rng([seed,441])
    gate=response_table()
    # Each cell has a deterministic fallback under the blocked condition.
    # Baselines and interventions are distinct cells including self controls.
    response=np.zeros((20,2),np.int64)
    decoded=np.zeros((20,2),np.int8)
    fallback=rng.integers(3,size=20)
    for j,test in enumerate(tests):
        term=tup(test['term'])
        for k in range(5):
            a=5*j+k
            f=int(fallback[a])
            response[a,0]=constant(abc,term[f],test['input']) if f else 0
            response[a,1]=constant(abc,term,test['input'])
            for bit,y in enumerate(response[a]):
                decoded[a,bit]=decode(test,int(y),gate)
    assert (decoded==np.array([0,1])).all()
    # Observations from ordinary physical controls, independently of the planner.
    obs=[]
    for group,state in hidden(4):
        row=[scalar(abc,tests[j],group,state,control,int(fallback[j*5+ix]))
             for j in range(4) for ix,control in enumerate([None,0,1,2,3])]
        bits=np.array([decode(tests[j//5],v,gate) for j,v in enumerate(row)])
        assert np.array_equal(response[np.arange(20),bits],row)
        obs.append((int(bits@(1<<np.arange(20))),row))
    codes,raw=zip(*sorted(obs))
    return np.array(codes),np.array(raw),response,decoded,fallback


def tree_from_paths(paths,codes,positive):
    def build(ids,d):
        endings={len(paths[i])==d for i in ids}
        assert len(endings)==1
        if True in endings:
            labels={i in positive for i in ids}
            assert len(labels)==1
            return labels.pop()
        actions={paths[i][d] for i in ids}
        assert len(actions)==1
        a=actions.pop()
        return [a,*[build([i for i in ids if (codes[i]>>a)&1==v],d+1) for v in (0,1)]]
    return build(list(range(len(codes))),0)


def execute(tree,integer,values,decoded):
    # Restrict each path to the requested scalar at each decision.
    result=np.zeros(len(integer),bool)
    n=np.zeros(len(integer),np.int8)
    def visit(node,ids):
        if not len(ids):
            return
        if type(node) is bool:
            result[ids]=node
            return
        q,left,right=node
        y=integer[ids,q]
        assert (values[q,0]!=values[q,1]) and np.isin(y,values[q]).all()
        bit=decoded[q,(y==values[q,1]).astype(int)]
        n[ids]+=1
        visit(left,ids[bit==0])
        visit(right,ids[bit==1])
    visit(tree,np.arange(len(integer)))
    return result,n


def run():
    frozen=read('frozen')
    codes=np.array(read('model')['tables'])
    deletions=read('deletions')['cases']
    orders=read('orders')
    ledger={}
    checks={}
    for s,r in frozen.items():
        c,y,vals,dec,fallback=numerical(np.array(r['coefficients']),r['fit'],int(s))
        assert np.array_equal(c,codes)
        ledger[s+'_raw']=y
        ledger[s+'_response']=vals
        ledger[s+'_decoded']=dec
        ledger[s+'_fallback']=fallback
        counts=checks[s]={}
        for mode in ['off','on']:
            good=0
            for task in deletions:
                target=np.isin(np.arange(len(codes)),task['indices'])
                paths=task[mode]['paths']
                model=tree_from_paths(paths,codes,set(task['indices']))
                found,n=execute(model,y,vals,dec)
                assert np.array_equal(n,list(map(len,paths)))
                assert np.array_equal(found,target)
                good+=len(found)
            counts[mode]=dict(deletions=good)
            with np.load(OUT/'certificates.npz') as raw:
                for name in ('ordinary','1','2'):
                    test=raw[name+'_codes']
                    # The deviation toggles the indicated permissions only
                    # while all four operations are present. The reader sees integers.
                    table=(test[:,None]>>np.arange(20))&1
                    integer=vals[np.arange(20),table]
                    if name=='ordinary':
                        assert np.array_equal(integer,y)
                    accepted,depth=execute(orders[mode],integer,vals,dec)
                    assert np.array_equal(depth,raw[name+'_'+mode])
                    assert np.array_equal(accepted,np.isin(test,codes))
                    counts[mode][name]=dict(total=len(accepted),accepted=int(accepted.sum()))
        print(s,counts['off'],flush=True)
    save(OUT/'numerical.json',checks)
    np.savez_compressed(OUT/'numerical.npz',**ledger)


if __name__=='__main__':
    run()
