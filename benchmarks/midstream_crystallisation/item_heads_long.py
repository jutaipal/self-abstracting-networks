"""Fresh follow-up on sparse coverage. Fixed reads, no test-based stopping."""
import csv
import runpy
import time
import numpy as np
import hierarchy as h
import item_ladder as ladder

extend = runpy.run_path('item_heads.py')['extend']
steps = (1778,3162,5623)
start = time.process_time()
with (ladder.OUT/'heads_long.tsv').open('w') as f:
    out = csv.writer(f,delimiter='\t',lineterminator='\n')
    out.writerow('seed items degree step arm known_mse new_mse familiar new'.split())
    for seed in range(91601,91609):
        data,(x,v,mask,oy,vy),(old,m,truth,fresh,z) = extend(seed,False)
        for b,d in ((32,4),(32,8),(16,12)):
            fits = ladder.fit(*data[b,d],steps=steps)
            scores = {t:[np.mean((ladder.predict(xx,p)[:,mask]-yy)**2,axis=1)
                         for xx,yy in ((x,oy),(v,vy))] for t,p in fits.items()}
            for t,p in fits.items():
                tests = [np.sqrt(np.mean((ladder.predict(xx,p)[:,mm]-yy[mm])**2,axis=1))
                         for xx,mm,yy in ((old,m,truth),(fresh,~h.LOCAL,z))]
                for arm,vals in zip(ladder.ARMS,np.array(scores[t]+tests).T):
                    out.writerow([seed,b,d,t,arm,*vals])
        f.flush()
print('CPU seconds',time.process_time()-start)
r = np.genfromtxt(ladder.OUT/'heads_long.tsv',names=True,dtype=None,encoding='utf8')
for b,d in ((32,4),(32,8),(16,12)):
    for t in steps:
        a = r[(r['items']==b)&(r['degree']==d)&(r['step']==t)]
        assert np.array_equal(a['seed'],np.repeat(np.arange(91601,91609),2))
        assert np.array_equal(a['arm'],np.tile(ladder.ARMS,8))
        val = a['new_mse'].reshape(-1,2)
        test = a['new'].reshape(-1,2)
        print(b,d,t,'new val picks H',sum(val[:,1]<val[:,0]),'test RMSE L H',test.mean(0),
              'H wins',sum(test[:,1]<test[:,0]))
