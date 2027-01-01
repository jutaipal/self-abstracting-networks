"""Run each policy on fresh scalar computations for a quartet and its four triples."""
from collections import Counter
import numpy as np
from sharing.check_blind import hidden
from sharing.learn import response_table,decode
from sharing.simulator import scalar
from exceptions.numerical import numerical,constant
from evaluate import tup
from fit import save
from .design import OUT,read,signature


def scope(q):
    receiver,j=divmod(q,5)
    switch=j-1
    omit=min(set(range(4))-{receiver,switch})
    sites=[i for i in range(4) if i!=omit]
    return omit,sites.index(receiver),0 if switch<0 else sites.index(switch)+1


def execute(tree,ask):
    steps=[]
    while type(tree) is list:
        q=tree[0]
        b=ask(q)
        steps.append(q)
        tree=tree[1+b]
    return tree,steps


def ledgers(seed,record):
    abc=np.array(record['abc'])
    gate=response_table()
    codes,full,values,decoded,fallback=numerical(abc,record['full'],seed)
    raw=np.empty((len(codes),4,3,4),np.int64)
    answers=np.empty_like(raw,dtype=np.int8)
    seen=set()
    rng=np.random.default_rng([seed,86791])
    blocked=rng.integers(3,size=(4,3,4))
    for group,state in hidden(4):
        key=sum((state[group[i]]^int(j>=0 and group[i]==group[j]))<<(5*i+j+1)
                for i in range(4) for j in range(-1,4))
        idx=int(np.searchsorted(codes,key))
        assert key==codes[idx] and key not in seen
        seen.add(key)
        for h,local in enumerate(record['local']):
            sites=[i for i in range(4) if i!=h]
            g=tuple(group[i] for i in sites)
            a=abc[sites]
            for i in range(3):
                test=local['tests'][f'u{i}']
                term=tup(test['term'])
                for j,ctrl in enumerate((None,0,1,2)):
                    f=int(blocked[h,i,j])
                    z=scalar(a,test,g,state,ctrl,f)
                    b=decode(test,z,gate)
                    expect=(key>>(5*sites[i]+(0 if not j else sites[j-1]+1)))&1
                    val=constant(a,term,test['input']) if expect else (
                        constant(a,term[f],test['input']) if f else 0)
                    assert z==val and b==expect
                    raw[idx,h,i,j]=z
                    answers[idx,h,i,j]=b
    assert len(seen)==len(codes)
    return dict(codes=codes,quartet=full,triple=raw,bits=answers,fallback=blocked,
                quartet_fallback=fallback,scalar=values)


def summarize(rows):
    ans={}
    for label in ('all','changed','clean'):
        subset=[r for r in rows if label=='all' or (r['origin']!=r['observed'])==(label=='changed')]
        ans[label]=dict(n=len(subset),**{k:float(np.mean([r[k] for r in subset]))
                          for k in ('off','on','random','stable_flag','persistent_flag')})
    return ans


def run():
    banks=read('fits')
    plans={k:read(k) for k in ('stable','reset')}
    arrays={}
    stats={}
    for s,rec in banks.items():
        a=ledgers(int(s),rec)
        arrays.update({s+'_'+k:v for k,v in a.items()})
        lookup={int(c):i for i,c in enumerate(a['codes'])}
        gate=response_table()
        for name,records in plans.items():
            rows=[]
            for matched,plan in zip(plans['stable'],records,strict=True):
                y=plan['y']
                assert y==matched['y']
                def channel(code):
                    def ask(q):
                        h,i,j=scope(q)
                        test=rec['local'][h]['tests'][f'u{i}']
                        return decode(test,int(a['triple'][lookup[code],h,i,j]),gate)
                    return ask
                for k,(origin,t) in enumerate(plan['worlds']):
                    r=dict(observed=y,origin=origin,post=t,random=plan['random'][k])
                    for arm in ('off','on'):
                        flag,trace=execute(plan[arm]['tree'],channel(t))
                        assert flag==(origin!=y) and len(trace)==plan[arm]['depth'][k]
                        r[arm]=len(trace)
                    # Controls. Treat a reset as if permissions had not changed,
                    # or let the replacement grouping persist at every size.
                    r['stable_flag']=execute(matched['off']['tree'],channel(t))[0]
                    r['persistent_flag']=execute(plan['off']['tree'],channel(y))[0]
                    rows.append(r)
            if name not in stats:
                stats[name]=dict(rows=rows,summary=summarize(rows))
            else:
                assert stats[name]['rows']==rows
        print(s,'checked both protocols',len(a['codes']),flush=True)
    for name,r in stats.items():
        print(name,r['summary'])
    save(OUT/'check.json',stats)
    np.savez_compressed(OUT/'integers.npz',**arrays)


if __name__=='__main__':
    run()
