import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import json, platform, time
import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits
rng=np.random.default_rng(27117)
rows=[]
with threadpool_limits(limits=1):
    for d,r,j in [(32,4,48),(256,8,64),(1024,16,128)]:
        u=np.ascontiguousarray(rng.normal(size=(d,r)))
        a=np.ascontiguousarray(rng.normal(size=(r,j)))
        b=np.ascontiguousarray(u@a)
        for batch in [1,64,1024]:
            x=np.ascontiguousarray(rng.normal(size=(batch,d)))
            dense=lambda:x@b
            shared=lambda:(x@u)@a
            yd,yf=dense(),shared()
            for _ in range(30): dense(); shared()
            reps= max(20,min(2000, int(2e7/(batch*d*j))))
            td=[];tf=[]
            for block in range(9):
                for fn,vals in ([(dense,td),(shared,tf)] if block%2==0 else [(shared,tf),(dense,td)]):
                    t=time.perf_counter_ns()
                    for _ in range(reps):fn()
                    vals.append((time.perf_counter_ns()-t)/reps)
            rows.append(dict(d=d,r=r,j=j,batch=batch,reps=reps,dense_us=float(np.median(td)/1e3),shared_us=float(np.median(tf)/1e3),latency_ratio=float(np.median(td)/np.median(tf)),dense_weight_bytes=b.nbytes,shared_weight_bytes=u.nbytes+a.nbytes,shared_intermediate_bytes=batch*r*8,max_abs_diff=float(np.max(np.abs(yd-yf))),dense_mac=batch*d*j,shared_mac=batch*r*(d+j),dense_trials_ns=td,shared_trials_ns=tf))
    result=dict(cpu=platform.processor(),machine=platform.machine(),numpy=np.__version__,threadpools=threadpool_info(),rows=rows)
with open('timing.json','w') as f:json.dump(result,f,indent=2)
print(json.dumps(result,indent=2))
