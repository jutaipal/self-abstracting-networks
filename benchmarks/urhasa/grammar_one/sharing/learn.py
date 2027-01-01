"""Construct operational experiments from training arrays only."""
from pathlib import Path
import numpy as np
from induce import source,parse
from replicate import revise
from search import Catalogue
from branch.design import hypotheses,design,identify
from branch.stress import necessary
from branch.transfer import gate
from evaluate import tup

OUT=Path(__file__).parent/'results'


def infer(cat,record):
    ts=list(map(tup,record['aliases']['final']))
    a,b,old=hypotheses(cat,record['grammar'],ts)
    keep,info=necessary(cat,old,record['grammar'],a)
    return a*keep,b*keep,old,info


def fit(samples,x,y,points,seed):
    bank=source(samples,seed)
    cat=Catalogue(bank,3)
    expr,trace=parse(bank,x,y)
    assert None not in expr
    grammar,aliases=revise(cat,expr)
    rec=dict(bank=bank,grammar=grammar,aliases=aliases,trace=trace)
    a,b,old,info=infer(cat,rec)
    tests={}
    # Disagreements are learned from local substitution vs observed joint
    # arities. No list of candidate parents, fork predicate or group labels.
    novel=np.flatnonzero((a>0)&(b==0))
    for parent in sorted({cat.trees[j][0] for j in novel}):
        mask=b>0
        mask[[j for j in novel if cat.trees[j][0]==parent]]=True
        tests[parent]=design(cat,a*mask,b,old,points)
    rec.update(support=info,tests=tests)
    return rec


def response_table():
    # urH-ASA selects the previously unobserved entry and translates its
    # two possible completions into total functions over old/new arrangements.
    model=gate(['accept'])
    probe=model.plan(1).experiment
    assert probe.args==(1,) and probe.name=='accept'
    answers={}
    for bit in (0,1):
        language=model.observe(probe,bit)
        target=language.translate(('accept',0),arity=1).target
        def run(t,arg):
            if type(t) is int:
                return arg
            return 1 if t[0]=='all' else 1-run(t[1],arg)
        assert run(target,0)==1 and run(target,1)==bit
        answers[bit]=dict(term=target,novel=run(target,1))
    return answers


def decode(test,z,table):
    decision=identify(test['free'],False,test['blocked'],z)
    if decision not in ('free','joint'):
        raise ValueError('ambiguous or incompatible sensor response')
    return table[int(decision=='free')]['novel']
