"""Repeat from the zip on the main deployment seed. Check controls with paired rows."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import sys
import numpy as np
from load_test import table
from load_blocks import jobs
from load_forms import Layer1,replay,WORK
from load_route import route
from load_panel import trained

def rerun(path,out):
    rules=trained(out)
    lookup={(r['job'],r['method']):r for r in table(out/'evaluation.tsv')
              if r['B']=='128' and r['level']=='abs'}
    n=p=0
    for job in jobs(path,False,[]):
        if job.seed!=13007 or job.shift:continue
        pick=route(job.early(),128,'abs','joint',rules[job.gas+'_128_abs'])
        row=lookup[job.tag(),'joint']
        assert all(str(v)==row[k] for k,v in pick.row().items())
        n+=1
        if pick.quote is not None:
            bank=Layer1(job.x.copy(),job.part==0)
            v=replay(bank,pick.quote)
            assert sha256(v[job.part==3].astype('<f8').tobytes()).hexdigest()==row['digest']
            p+=1
    print('Independent reload, same seed, path matches',n,'predictions',p)
    for gas in ('PM','O3'):
        for method in ('joint','exact','raw','portfolio','ridge'):
            g=[r for r in lookup.values() if r['seed']=='13007' and r['gas']==gas and
                r['shift']=='0' and r['method']==method]
            print(gas,method,'screen',sum(int(r['feasible']) for r in g),'confirmed',
                sum(int(r['accepted']) for r in g),'passed',sum(int(r['success']) for r in g),
                'test only within 30',sum(bool(r['test']) and float(r['test'])<=30 for r in g))
    for method in ('joint','exact','raw','portfolio','ridge'):
        main=[r for r in lookup.values() if r['seed']=='13007' and
              r['shift']=='0' and r['method']==method and int(r['feasible'])]
        paired=[(float(r['test']),float(lookup[r['job'],'raw']['test'])) for r in main
                if int(lookup[r['job'],'raw']['feasible'])]
        print(method,'vs raw preconfirmation W/T/L on common screens',
              sum(x<y for x,y in paired),sum(x==y for x,y in paired),sum(x>y for x,y in paired))
    print('Distinct station days used in each transfer split, counts per endpoint')
    for gas in ('PM','O3'):
        print(gas,[sum(int(r['n']) for r in table(out/'transfer.tsv') if
                  r['gas']==gas and r['split']==str(k)) for k in range(4)])
if __name__=='__main__':rerun(*map(Path,sys.argv[1:]))
