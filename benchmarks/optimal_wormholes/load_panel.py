"""Frozen transfer decisions, followed by offline comparators and audit."""
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
from time import process_time as cpu
import sys
import csv
import numpy as np
from check_entry import save
from load_blocks import jobs
from load_forms import WORK,Layer1,discover
from load_route import route,choose
from load_train import SETTINGS,offer_line,grid,brute

def trained(out):
    rules={}
    for line in (out/'brute.txt').read_text().splitlines():
        tag,a,m,g,risk=line.split()
        rules[tag]=(int(a),int(m),int(g))
    return rules

def static(out):
    panels=defaultdict(lambda:defaultdict(list))
    with (out/'train.tsv').open() as f:
        for r in csv.DictReader(f,delimiter='\t'):
            panels[r['job']][int(r['source'])].append(SimpleNamespace(
                 **{a:int(r[a]) for a in ('bits','sse','run')}))
    with (out/'development.tsv').open() as f:
        n={(r['site'],r['gas']):int(r['n']) for r in csv.DictReader(f,delimiter='\t') if r['split']=='1'}
    grids=defaultdict(list)
    for job,pool in panels.items():
        station,gas,_,_=job.split('_')
        for b,k in SETTINGS:
            e=n[station,gas]*30000**2 if k=='abs' else pool[0][0].sse*int(k)**2//10000
            grids[f'{gas}_{b}_{k}'].append(grid(pool,b,e))
    fixed={}
    for tag,items in grids.items():
        deck=np.sum(items,axis=0)
        a,c=np.unravel_index(deck.argmin(),deck.shape)
        fixed[tag]=(int(a),int(c),int(c))
    return fixed

def freeze(data,out):
    rules=trained(out)
    fixed=static(out)
    manifest,records,clocks,inputs=[],[],[],[]
    for job in jobs(data,False,manifest):
        j=job.early()
        for b,k in SETTINGS:
            tag=f'{j.gas}_{b}_{k}'
            for method in ('joint','raw','portfolio','withdraw','random','fixed'):
                rule=rules[tag] if method=='joint' else fixed[tag] if method=='fixed' else None
                t=cpu()
                pick=route(j,b,k,method,rule)
                elapsed=cpu()-t
                meta=dict(job=j.tag(),B=b,level=k,method=method)
                records.append(dict(**meta,**pick.row()))
                clocks.append(dict(**meta,cpu=elapsed))
                if method=='joint':
                    eq=choose(pick.opened,b,pick.e,True)
                    records.append(dict(**{**meta,'method':'exact'},**eq.row()))
                    inputs.append(f"{j.tag()}_{b}_{k}|"+','.join(map(str,rule))+'|'+
                                  offer_line(pick.opened,b,pick.e))
        print('locked',j.tag(),len(records),flush=True)
    save(out/'locked.tsv',records)
    save(out/'live_cpu.tsv',clocks)
    save(out/'transfer.tsv',manifest)
    save(out/'fixed.tsv',[dict(tag=k,first=a,second=b) for k,(a,b,_) in fixed.items()])
    (out/'live.txt').write_text('\n'.join(inputs)+'\n')

if __name__=='__main__':freeze(*map(Path,sys.argv[1:]))
