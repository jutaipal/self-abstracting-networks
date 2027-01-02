"""Replay the contingent split from raw candidate records, without the grid scorer."""
from collections import defaultdict
from pathlib import Path
import sys
from load_test import table
from load_forms import WORK

def verify(out):
    tasks=defaultdict(lambda:defaultdict(list))
    for r in table(out/'train.tsv'):
        tasks[r['job']][int(r['source'])].append((int(r['sse']),int(r['run']),int(r['bits'])))
    counts={(r['site'],r['gas']):int(r['n']) for r in table(out/'development.tsv') if r['split']=='1'}
    results=[]
    for target in ['PM','O3']:
        for cap in [48,128]:
            for mode in ['abs','105','95']:
                panels=[]
                for name,mask_groups in tasks.items():
                    site,gas,*_=name.split('_')
                    if gas!=target:continue
                    bound=counts[site,gas]*30000**2 if mode=='abs' else mask_groups[0][0][0]*int(mode)**2//10000
                    panels.append([[ (run,4096*bits+run) for e,run,bits in mask_groups[m] if e<=bound]
                                   for m in range(64)])
                assert len(panels)==6
                def run(pool,path):
                    spent=sum(WORK[m] for m in path)
                    assert spent<=cap
                    best=2**40
                    for m in path:
                        for work,score in pool[m]:
                            if work+spent<=cap and score<best:best=score
                    return spent+best
                def solve(a):
                    parts=[[],[]]
                    for p in panels:
                        path=[0]
                        if a and WORK[0]+WORK[a]<=cap:path.append(a)
                        flag=run(p,path)<run(p,[0])
                        parts[flag].append((p,path))
                    def choose(side):
                        def risk(b):
                            loss=0
                            for p,path in side:
                                buy=len(path)==2 and b not in path and WORK[0]+WORK[a]+WORK[b]<=cap
                                loss+=run(p,path+[b] if buy else path)
                            return loss
                        return min((risk(b),b) for b in range(64))
                    u,left=choose(parts[0])
                    v,right=choose(parts[1])
                    return u+v,a,left,right
                val,a,b,c=min(solve(i) for i in range(64))
                results.append(f'{target}_{cap}_{mode} {a} {b} {c} {val}')
    assert results==(out/'brute.txt').read_text().splitlines()
    print('12/12 contingent policies and aggregate bills match the exhaustive grid.')
    print('Including 12 x 64^3 ordered rules =',len(results)*64**3)
if __name__=='__main__':verify(Path(sys.argv[1]))
