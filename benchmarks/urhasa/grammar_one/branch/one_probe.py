"""Design a request from arrays, then accept one integer. No simulator access."""
import argparse
from pathlib import Path
import json
import numpy as np
from induce import source,parse
from replicate import revise
from search import Catalogue
from .design import hypotheses,design,identify
from .stress import necessary


def ask(examples,seed,x,y,pool):
    """examples contains one (two-column inputs, outputs) dataset per operator."""
    bank = source(examples,seed)
    cat = Catalogue(bank,x.shape[1])
    expr,trace = parse(bank,x,y)
    if not all(t is not None for t in expr):
        return dict(status='unparsed history')
    grammar,aliases = revise(cat,expr)
    a,b,old = hypotheses(cat,grammar,aliases['final'])
    keep,details = necessary(cat,old,grammar,a)
    plan = design(cat,a*keep,b*keep,old,pool)
    if plan['status']=='ask':
        disputed = np.flatnonzero(keep&(a>0)&(b==0))
        plan.update(other_parents=sorted({cat.trees[j][0] for j in disputed}-{plan['term'][0]}),
                    context=grammar['order'],ambiguous_histories=details['ambiguous'])
    return plan


def observe(request,answer):
    if request['status']!='ask':
        return dict(global_model='unresolved',parent_model='unresolved')
    result = identify(request['free'],False,request['blocked'],answer)
    other = request['other_parents']
    if result=='joint':
        local='dependent'
    elif result=='free' and not other:
        local='free at tested parent'
    else:
        local='unresolved'
    return dict(global_model=result,parent_model=local,untested=other)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('seed',type=int)
    p.add_argument('world',type=int,choices=(0,1))
    p.add_argument('--answer',type=int)
    args = p.parse_args()
    # Replay the saved request using only recorded terms, with no access to replies.
    root=Path(__file__).parent/'results'
    from evaluate import tup
    for prefix in ('primary','replica','stress'):
        plans = json.loads((root/f'{prefix}_plans.json').read_text())
        sid = f'{args.seed}_{args.world}'
        row = plans.get(sid if prefix=='stress' else str(args.seed))
        if row is None:
            continue
        cat = Catalogue(row['source'],3)
        rec = row['fit'] if prefix=='stress' else row['worlds'][args.world]
        a,b,old=hypotheses(cat,rec['grammar'],list(map(tup,rec['aliases']['final'])))
        keep,_ = necessary(cat,old,rec['grammar'],a)
        with np.load(root/f'{prefix}_history.npz') as z:
            pool = z[sid+'_pool'] if prefix=='stress' else z[sid+'_pools'][0]
        q = design(cat,a*keep,b*keep,old,pool)
        if q['status']=='ask':
            disputed=np.flatnonzero(keep&(a>0)&(b==0))
            q['other_parents']=sorted({cat.trees[j][0] for j in disputed}-{q['term'][0]})
        print(json.dumps(q if args.answer is None else observe(q,args.answer)))
        break
    else:
        p.error('Select a seed from the recorded cohorts')
