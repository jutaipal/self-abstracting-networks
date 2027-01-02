"""Cross-check actual record costs and compare complete nested policies by enumeration."""
import itertools
from pathlib import Path
import sys
import numpy as np
from evaluate import load
import experiment as ex
import language as L
from train import save


def search(errors):
    # Every possible chain over one 13-bit coordinate, including equal levels.
    candidates=[]
    for coarse,mid,fine in itertools.combinations_with_replacement(range(14),3):
        b=(fine,mid,coarse)
        if all(errors[i]<=t for i,t in zip(b,L.TOL)):
            candidates.append((sum(b),b))
    return min(candidates)[1] if candidates else None


def verify_range(r):
    # Exhaust every input centre and both ends of its output interval.
    q=np.arange(8192)
    bounds=[]
    for b in range(14):
        step=2**(13-b)
        centers=(q>>(13-b))*step+step//2
        worst=np.maximum(abs(centers-q+r),abs(centers-q-r)).max()
        assert worst==r+step//2
        bounds.append(int(worst))
    return bounds


def run(folder,out):
    models=load(out,'models.json')
    controls=load(out,'controls.json')
    packet=load(out,'locked.json')
    policies=packet['plans']
    x,y=ex.read(folder,ex.TRAIN,20)
    assert len(models)==66 and sorted(m['op'] for m in models)==list(range(66))
    header=(ex.HERE/'language.py').read_bytes()
    overhead=(len(header)+4)*8
    assert overhead==packet['program'][0]
    free=search(verify_range(0))
    frontier={'robust':[],'empirical':[]}
    for m in models:
        op=m['op']
        # Independent reproduction of integer predictions without a test decoder.
        coeff={i:v for i,v in enumerate(m['w']) if v!=0}
        q=np.array([L.predict(op,coeff,h) for h in x.reshape(-1,6).tolist()]).reshape(y.shape)
        assert int(abs(q-y).max())==m['fit_max']
        assert m['r']==max([m['fit_max']]+m['fold_max'])
        for j,(u,v) in enumerate([(q,y),(x[:,:,0],x[:,:,0])]):
            curve=[]
            for i in range(14):
                step=2**(13-i)
                code=((u+4096)>>(13-i))
                z=step*code+step//2-4096
                curve.append(int(abs(z-v).max()))
            assert curve==m['observed'][j]
        cost=48+(0 if op<=2 else 16*(op-2).bit_count())
        for k,(a,b) in [('empirical',tuple(map(search,m['observed']))),
                        ('robust',(search(verify_range(m['r'])),free))]:
            if a is None or b is None:
                continue
            rates=[i+j for i,j in zip(a,b)]
            frontier[k].append((cost,sum(rates),op,rates))
    for k,items in frontier.items():
        for uses in [1,4,16,94,940]:
            p=policies[k+'_'+str(uses)]
            cost=min(a+uses*b for a,b,_,_ in items)
            assert cost+overhead==p['bits']
            assert len(bytes.fromhex(p['packet']))*8==p['model_bits']
            assert (p['model_bits'],sum(p['rates']),p['op'],p['rates']) in items
            assert p['model_bits']+uses*sum(p['rates'])==cost
    # All packets are self-delimiting given the opcode and agree on all prefixes.
    for p in policies.values():
        raw=bytes.fromhex(p['packet'])
        op,r,widths,weights=L.unpack(raw)
        assert len(raw)*8==p['model_bits'] and p['rates']==[sum(z) for z in widths]
        q=np.arange(8192)
        for i in range(2):
            for v,w in zip(widths[i],widths[i+1]):
                assert np.array_equal((q>>(13-v))>>(v-w),q>>(13-w))
    null=[v['best']['r'] for v in controls]
    report=dict(contracts=len(models),chains_per_coordinate=560,
                feasible={k:len(v) for k,v in frontier.items()},
                observed_min_radius=min(m['r'] for m in models),
                shifted_min=min(null),shifted_max=max(null),
                shifted_feasible=sum(v['plan'] is not None for v in controls),
                seeds=[controls[0]['seed'],controls[-1]['seed']])
    save(out,'audit.json',report)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
