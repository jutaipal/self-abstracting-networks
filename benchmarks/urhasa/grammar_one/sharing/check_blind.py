"""Test a frozen learned panel family on disjoint numerical systems."""
import json,sys
from itertools import product
import numpy as np
import data
from fit import save
from .learn import OUT,fit,response_table
from .simulator import banks,history,scalar,rules
from .assess import execute
from evaluate import tup


def hidden(n):
    for group in product(range(n),repeat=n):
        if any(c>1+max(group[:i],default=-1) for i,c in enumerate(group)):
            continue
        for bits in product((0,1),repeat=max(group)+1):
            yield group,bits


def run(path):
    model=json.loads((OUT/f'{path}.json').read_text())['learned']
    frozen=json.loads((OUT/'frozen.json').read_text())['fits']
    source=list(banks())
    if path=='archive':
        source=source[1:]
    abc=np.array([[20,-3,1],[7,21,1],[-2,22,-1],[-23,8,1]])
    demo,x,y,pools=history(85804,abc)
    fresh=fit(demo,x,y,pools[0],85804)
    frozen['85804']=fresh
    source.append((85804,abc))
    table=response_table()
    output=[]
    for s,a in source:
        record=frozen[str(s)]
        assert all(tup(q['term']) in data.legal(rules(s),3) for q in record['tests'].values())
        cases=[]
        for g,b in hidden(len(a)):
            def ask(test,i):
                return scalar(a,test,g,b,i,1)
            inferred,options,trace=execute(model,record,table,'label',ask)
            group,certainty,joint=execute(model,record,table,'id',ask)
            ok=inferred==g and group==g and certainty==(tuple(b[i] for i in g),)
            cases.append(dict(correct=ok,group=inferred,path=trace,joint=joint))
        output.append([s,cases])
    summary=dict(correct=sum(z['correct'] for s,rows in output for z in rows),
                 trials=sum(len(rows) for s,rows in output),
                 worst=max(len(z['path']) for s,rows in output for z in rows),
                 mean=float(np.mean([len(z['path']) for s,rows in output for z in rows])))
    print(summary,flush=True)
    save(OUT/f'{path}_check.json',dict(summary=summary,fresh=fresh,tests=output))


if __name__=='__main__':
    run(sys.argv[1])
