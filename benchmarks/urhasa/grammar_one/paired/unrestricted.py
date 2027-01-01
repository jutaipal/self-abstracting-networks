"""Can an unknown number of changes be distinguished without naming suspect sites?"""
from collections import Counter
import numpy as np
import sys
from fit import save
from exceptions.design import actions,verify,compress,read as earlier
from exceptions.numerical import tree_from_paths,execute
from .check import scope
from .design import signature,read,OUT


def learn(binary):
    codes=earlier('model')['tables']
    mass=np.array(earlier('deletions')['weights'])
    tables=(np.array(codes)[:,None]>>np.arange(20))&1
    cols=compress(tables)
    out={}
    for key,label in [('stable',int),('reset',signature)]:
        policies=[]
        for group in dict.fromkeys(map(label,codes)):
            changed=np.array([label(z)!=group for z in codes])
            worlds=[dict(row=r.tolist(),label=int(v)) for r,v in zip(tables[:,cols],changed,strict=True)]
            proof=verify(binary,cols,worlds)
            depth=proof[0][0]
            result=actions(tables,mass,cols,changed,depth)
            ix=np.flatnonzero(~changed).tolist()
            item=dict(observed=ix,worst=depth,fixed=proof[1][0],proof=proof)
            for arm in ('off','on'):
                paths=result[arm]['paths']
                tree=tree_from_paths(paths,codes,set(np.flatnonzero(changed)))
                item[arm]=dict(tree=tree,depth=list(map(len,paths)))
            policies.append(item)
        out[key]=policies
        print(key,Counter((p['worst'],p['fixed']) for p in policies),flush=True)
    save(OUT/'unrestricted.json',out)


def assess():
    cases=read('unrestricted')
    bank=read('fits')
    result={}
    with np.load(OUT/'integers.npz') as raw:
        for key,plans in cases.items():
            for s in bank:
                integers=np.column_stack([raw[s+'_triple'][(slice(None),*scope(j))] for j in range(20)])
                bits=raw[s+'_bits']
                values=np.stack([np.unique(col) for col in integers.T])
                mapping=np.array([[bits[(np.flatnonzero(col==y)[0],*scope(q))] for y in values[q]]
                                  for q,col in enumerate(integers.T)])
                for plan in plans:
                    actual=~np.isin(np.arange(len(bits)),plan['observed'])
                    for arm in ('off','on'):
                        detected,cost=execute(plan[arm]['tree'],integers,values,mapping)
                        np.testing.assert_array_equal(detected,actual)
                        np.testing.assert_array_equal(cost,plan[arm]['depth'])
            out=result[key]={}
            out['same_group_different_state']=sum(len(q['observed'])*(len(q['observed'])-1) for q in plans)
            out['depths']=[sum(len(p['observed']) for p in plans if p['worst']==i) for i in range(21)]
            for arm in ('off','on'):
                depths=np.array([q[arm]['depth'] for q in plans for _ in q['observed']])
                out[arm]=dict(mean=float(depths.mean()),worst=int(depths.max()))
            print(key,out)
    save(OUT/'general_check.json',result)


if __name__=='__main__':
    if sys.argv[1]=='check':
        assess()
    else:
        learn(sys.argv[1])
