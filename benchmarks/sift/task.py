"""Single bounded training job. Receives a development series and explicit hints only."""
import os
import resource
import sys
import time
from pathlib import Path
from inputs import dump, load, save, sha


def run(cache,root,arm,key):
    resource.setrlimit(resource.RLIMIT_AS,(1536*1024**2,1536*1024**2))
    resource.setrlimit(resource.RLIMIT_CPU,(90,95))
    resource.setrlimit(resource.RLIMIT_FSIZE,(8*1024**2,8*1024**2))
    from learn import fit
    plan=load(root/arm/(key+'.plan'))
    if arm=='off' and plan['hints']:
        raise ValueError('unexpected EKI in blind task')
    row=load(cache/(plan['id']+'.train'))
    if sha(dump(row))!=plan['development']:
        raise ValueError('development snapshot changed')
    args=(row,plan['h'],plan['seed'],plan['local'],plan['memory'],plan['hints'])
    m=fit(*args)
    null=fit(*args,rotate=True)
    record=dict(fit=m,rotated=null,plan_hash=sha(dump(plan)))
    timing={}
    if plan.get('three_way'):
        from field import fit_graphs
        record['field']=fit_graphs(row,plan)
        timing=record['field'].pop('cost')
    save(root/arm/(key+'.json'),record)
    save(root/arm/(key+'.cost'),dict(cpu_seconds=time.process_time(),field_cpu=timing,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4])
