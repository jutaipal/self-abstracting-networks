"""Run the ownership counter with lazy occurrence reconstruction.
The statistical screen and checkpoint format are shared with local_extension.
"""
import argparse
from collections import deque
import itertools
import json
import os
from pathlib import Path

import numpy as np
import extension_fast as ref
import local_extension as le
import owner_counts as owner
from overnight_counts import screen

def match(a,emb,path):
    """Reconstruct only the requested ordered signature, preserving old order."""
    a=ref.graph(a)
    for sig in path:
        if not len(emb):return []
        p=np.ascontiguousarray(emb,dtype=np.int64)
        block=max(1,1048576//len(a))
        out=[]
        for i in range(0,len(p),block):
            q=p[i:i+block]
            s=np.empty((len(q),len(a)),np.uint64)
            ref.dll.signatures(a.ctypes.data,len(a),q.ctypes.data,len(q),p.shape[1],s.ctypes.data)
            rr,vv=np.nonzero(s==sig)
            out.extend(emb[i+r]+(v,) for r,v in zip(rr.tolist(),vv.tolist()))
        emb=out
    return emb

def test(a,emb,rng,args):
    n=len(emb[0])
    mask=np.zeros_like(a)
    for p in {tuple(sorted(p)) for p in emb}:mask[np.ix_(p,p)]=True
    steps=args.swaps*int(a.sum())
    hub,accepted=ref.shuffle(a,mask,rng,steps)
    orders=le.parent_orders(emb)
    norm=le.normalizer(n,orders)
    width=min(2,args.depth-n)
    cliques=None
    if n==4 and len(orders)==24:
        candidate=sorted({tuple(sorted(p)) for p in emb})
        if len(set(emb))==24*len(candidate):cliques=candidate
    observed=ref.clique_counts(a,cliques,width) if cliques else owner.deep_counts(a,emb,orders,width)
    print('observed signatures',len(observed),'total',sum(observed.values()),flush=True)
    # Compile and prepare in the parent, then fork; the source reference
    # imports deep_counts inside each worker. Preserve proposal RNG exactly.
    if not cliques:owner.prepare(emb,orders)
    ref.deep_counts=owner.deep_counts
    job=(hub,mask,steps,ref.shuffle,emb,n,norm,width,ref.extend,cliques,orders)
    result=screen(job,rng,args,None,n,norm,observed_counts=observed)
    return [dict(r,hub_accepted=accepted) for r,_ in result]

def run(a,seeds,args):
    rng=np.random.default_rng(args.seed)
    pending=deque([((),None)])
    rows=[]
    tested=0
    while pending and tested<args.max_tests:
        path,r=pending.popleft()
        emb=match(a,seeds,path)
        if not emb:raise AssertionError('passing signature has no matches')
        if path:
            actual=len({tuple(sorted(p)) for p in emb})
            if actual!=r['observed']:raise AssertionError('matching count disagrees with histogram')
            r['mni']=min(len({q[i] for q in emb}) for i in range(len(emb[0])))
        tested+=1
        for r in test(a,emb,rng,args):
            r.update(parent=path,k=len(emb[0])+len(r['path']),threshold=args.alpha/args.max_tests)
            r['pass']=r['p']<=r['threshold']
            r['mni']=None # assigned when a passing pattern is reconstructed
            rows.append(r)
            print(r,flush=True)
            if r['pass'] and r['k']<args.depth and (args.grow_shoulders or r['kind']!='shoulder'):
                child=path+r['path']
                pending.append((child,r))
        output=Path(args.output)
        temp=output.with_suffix(output.suffix+'.tmp')
        temp.write_text(json.dumps(dict(parameters=vars(args),rows=rows,tested=tested,pending=len(pending),
                pending_paths=[path for path,_ in pending],seed_sets=len({tuple(sorted(p)) for p in seeds})),indent=2))
        os.replace(temp,output)
    print('finished',tested,'parent tests;',len(pending),'pending',flush=True)
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--animal',choices=['worm','fly'],default='fly')
    p.add_argument('--stage',default='whole')
    p.add_argument('--motif',type=int,choices=[4095,602],default=4095)
    p.add_argument('--depth',type=int,default=8)
    p.add_argument('--draws',type=int,default=1999)
    p.add_argument('--max-tests',type=int,default=10)
    p.add_argument('--seed',type=int,default=731)
    p.add_argument('--swaps',type=int,default=30)
    p.add_argument('--alpha',type=float,default=.05)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--stratified',action='store_true',help='stratified maximum is always used')
    p.add_argument('--grow-shoulders',action='store_true')
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    if min(args.workers,args.draws,args.max_tests,args.swaps)<1 or not 5<=args.depth<=16 or not 0<args.alpha<1:
        p.error('invalid parameters')
    if 5/(args.draws+1)>args.alpha/args.max_tests:
        p.error('too few draws for the five-stratum screening threshold')
    from source import circuit
    a=circuit(args.animal,args.stage)[0]>0
    if args.motif==4095:
        seeds=[q for p in le.clique_seeds(a) for q in itertools.permutations(p)]
    else:seeds=list(le.shared_input_seeds(a))
    if not seeds:raise ValueError('no seeds in this circuit')
    run(a,seeds,args)

if __name__=='__main__':main()
