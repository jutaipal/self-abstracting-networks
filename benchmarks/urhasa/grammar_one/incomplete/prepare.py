"""Create numerical masks. Keep the hidden replay service separate from planning."""
from pathlib import Path
import json
import numpy as np
from fit import save
from sharing.learn import OUT as HISTORY,decode,response_table

OUT=Path(__file__).parent/'results'


class Replay:
    def __init__(self):
        ref=json.loads((HISTORY/'blind.json').read_text())
        self.raw=np.asarray(ref['observations'])
        self.tests=ref['fit']['tests']
        self.reader=response_table()
        self.logs=[]

    def read(self,row,cell):
        value=int(self.raw[row,cell//4,cell%4])
        bit=decode(self.tests['u'+str(cell//4)],value,self.reader)
        self.logs.append((int(row),int(cell),value,bit))
        return bit


def visible(sensor,mask):
    x=np.full_like(mask,-1,dtype=np.int8)
    for i,j in zip(*np.nonzero(mask)):
        x[i,j]=sensor.read(i,j)
    return x


def scarce(sensor,root,seed=None):
    peers=[i for i in range(3) if i!=root]
    mask=np.zeros((22,12),bool)
    mask[:,[0,4,8]+[4*root+j+1 for j in peers]]=True
    x=visible(sensor,mask)
    candidates={}
    for i,row in enumerate(x):
        for j in peers:
            key=(row[4*root],row[4*j],row[4*root+1+j])
            candidates.setdefault(key,[]).append((i,j))
    selected=[v[0] for v in candidates.values()]
    if seed is not None:
        # Sample other complete pairs using exactly three new cells each.
        order=np.random.default_rng(seed).permutation(len(x))[:len(selected)]
        selected=[(i,peers[k%2]) for k,i in enumerate(order)]
    # Different pair signatures may share a self measurement. Keep the
    # first occurrence on a distinct row whenever one is available.
    if seed is None:
        selected=[]
        seen=set()
        for opts in candidates.values():
            i,j=next(((i,j) for i,j in opts if i not in seen),opts[0])
            selected.append((i,j))
            seen.add(i)
    for i,j in selected:
        for h in (root*4+1+root,4*j+1+j,4*j+1+root):
            if x[i,h]<0:
                x[i,h]=sensor.read(i,h)
    return x


def prepare():
    records={}
    def put(key,sensor,x,pair):
        assert len(sensor.logs)==(x>=0).sum()
        records[key]=dict(visible=x.tolist(),pair=pair,log=sensor.logs)
    for i in range(22):
        sensor=Replay()
        mask=np.ones((22,12),bool)
        mask[i]=False
        put('schedule_%02d'%i,sensor,visible(sensor,mask),False)
    for seed in range(85901,85917):
        sensor=Replay()
        mask=np.ones(264,bool)
        mask[np.random.default_rng(seed).choice(264,12,replace=False)]=False
        put('scattered_%s'%seed,sensor,visible(sensor,mask.reshape(22,12)),False)
    for root in range(3):
        sensor=Replay()
        put('severe_%s'%root,sensor,scarce(sensor,root),True)
        for seed in range(86001,86017):
            sensor=Replay()
            put('control_%s_%s'%(root,seed),sensor,scarce(sensor,root,seed),True)
    return records


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    d=prepare()
    for name in ('scattered','schedule','severe','control'):
        print(name,sorted({len(v['log']) for k,v in d.items() if k.startswith(name)}))
    for part in ('schedule','scattered','severe','control'):
        save(OUT/(part+'_input.json'),{k:v for k,v in d.items() if k.startswith(part)})
