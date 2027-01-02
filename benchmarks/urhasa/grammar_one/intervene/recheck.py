"""Score the second experiment. Routes are decided from requested integers only."""
from collections import Counter
import numpy as np
from fit import save
from .discover import read,reader,OUT
from .evaluate import ledgers


def walk(plan,arm,ask):
    node=plan[arm]
    path=[]
    while isinstance(node,list):
        j=node[0]
        q=plan['indices'][j]
        path.append(q)
        node=node[1+(ask(q)^plan['flips'][j])]
    return node,path


def replay(seed,bank,record,program,home,targets,sensor):
    rec=record['devices']
    points=targets['points']
    ref=record['ref']
    length=len(program)
    reference=dict(ledgers(seed,program,np.array([ref])))
    values=targets[bank+'_sensor']
    real=[np.unpackbits(targets[bank+'_'+seed+'_'+str(i)],axis=-1,count=20)
          for i in range(3)]
    valid=set(points[:,0].tolist())
    matches=[x for x in valid if (x^ref[1]).bit_count()<=2]
    assert matches==[ref[0]] and ref[1] not in valid
    alias=Counter(points[:,1].tolist())
    def tally(key,arm,cases):
        logs=[]
        for t,r in cases:
            for i,(x,y) in enumerate(points):
                def sense(u):
                    a,q=divmod(u,20)
                    v=real[t][i,a,q] if a<length else reference[r][0,a-length,q]
                    return sensor(q,values[q,v])
                initial=sum(sense(home*20+q)<<q for q in range(20))
                assert initial==y
                plan=rec[str(initial)][key]
                label,path=walk(plan,arm,sense)
                assert len(path)<=plan['adaptive']
                if key[1]=='0':
                    assert all(u<length*20 for u in path)
                truth=2 if t==2 and alias[y]>1 else int(x!=y)
                logs.append([t,r,i,truth,label,path])
        predictions=np.array([row[4] for row in logs])
        changed=np.tile(points[:,0]!=points[:,1],len(cases))
        costs=[len(row[-1]) for row in logs]
        return dict(n=len(logs),wrong=sum(row[3]!=row[4] for row in logs),
                    detections=int((predictions[changed]==1).sum()),
                    false_alarms=int((predictions[~changed]==1).sum()),
                    misses=int((predictions[changed]==0).sum()),
                    abstain=int((predictions==2).sum()),worst=max(costs),
                    mean=float(np.mean(costs)),traces=logs)
    result={}
    for name,key,cases in [('both','20',[(0,0),(1,1)]),('both_ref','21',[(0,0),(1,1)]),
                           ('three_ref','31',[(0,0),(1,1),(2,2)]),
                           ('shift','31',[(2,2)]),('selective','31',[(2,0)])]:
        result[name]={a:tally(key,a,cases) for a in ('off','on')}
    return result,reference


def run():
    result={}
    ref={}
    programs=read('programs')
    interfaces=read('interfaces')
    frozen=read('transfer')
    with np.load(OUT/'targets.npz') as t:
        for bank,r in sorted(read('fits').items()):
            if bank=='87101':
                continue
            sensor=reader(r['fit'])
            for seed,record in frozen.items():
                rr,refstates=replay(seed,bank,record,programs[seed]['words'],
                                    interfaces[seed]['home'],t,sensor)
                if seed in result:
                    assert result[seed]==rr
                else:
                    result[seed]=rr
                    for i,v in refstates.items():
                        ref[seed+'_'+str(i)]=v
    save(OUT/'recheck.json',result)
    np.savez_compressed(OUT/'reference.npz',**ref)
    for k,row in result[min(result)].items():
        print(k,{a:{j:z for j,z in d.items() if j!='traces'} for a,d in row.items()},flush=True)


if __name__=='__main__':
    run()
