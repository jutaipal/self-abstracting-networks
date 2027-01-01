"""Read exactly the requested cells. No access to the hidden matrix or target labels."""
import json,hashlib
import numpy as np
from .space import requirements
from .plan import OUT


def language(arr,k):
    mask=np.unpackbits(arr['sets'][k])[:len(arr['keys'])]
    _,inv=requirements()
    idx=np.flatnonzero(np.isin(inv.reshape(-1),arr['keys'][mask>0]))
    return ((idx[:,None]>>np.arange(20))&1).reshape(-1,4,5).astype(np.int8)


def digest(panels):
    return hashlib.sha256(np.ascontiguousarray(panels,dtype=np.int8).tobytes()).hexdigest()


def acquire(plan,arr,measure,mode):
    if plan['status']!='ready':
        return {},None
    policy=arr['paths']
    live=np.arange(len(arr['labels']))
    state=len(policy)-1
    steps=[]
    while True:
        outcomes=arr['labels'][live]
        if outcomes.min()==outcomes.max():
            if mode!='greedy':
                assert policy[state,0]==0
            selected=int(outcomes[0])
            return dict(steps=steps,count=len(steps),selected=selected,remaining=len(live)),selected
        if mode=='greedy':
            # Maximise information about the language under a flat prior.
            def ambiguity(j):
                a=(live>>j)&1
                joint=np.bincount(2*outcomes.astype(int)+a,minlength=2*plan['classes']).reshape(-1,2)
                prob=joint/np.maximum(joint.sum(0),1)
                return -float((joint*np.log2(np.maximum(prob,1.e-30))).sum())
            useful=[j for j in range(plan['fixed']) if len(np.unique((live>>j)&1))>1]
            j=min(useful,key=ambiguity)
        else:
            j=int(policy[state,1 if mode=='off' else 2])
            assert policy[state,0]>0 and j>=0
        row,cell=plan['questions'][plan['essential'][j]]
        y=int(measure(row,cell))
        assert y in (0,1)
        steps.append(dict(panel=row,site=cell//4,control=cell%4-1,bit=y,j=j))
        live=live[((live>>j)&1)==y]
        state-=(2-y)*3**j


def arrays(z,name):
    return {k:z[name+'_'+k] for k in ('mass','labels','keys','sets','paths')}


def recover(name='severe_0',mode='off'):
    """Return the complete transferred language using only the supplied acquisition channel."""
    from .prepare import Replay
    prefix=name.split('_')[0]
    plan=json.loads((OUT/f'{prefix}_plans.json').read_text())[name]
    with np.load(OUT/f'{prefix}_plans.npz') as z:
        arr=arrays(z,name)
    sensor=Replay()
    result,c=acquire(plan,arr,sensor.read,mode)
    return language(arr,c),result
