"""Independent map, SC, screen, confirmation and test visits in the neural series."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from transfer import compose,writer
from core import Study
from score import perf

def run(path,save):
    save.mkdir(parents=True,exist_ok=True)
    study=Study(path,'NE',0)
    op,graph=writer()
    rows=[];trace=[]
    for k,day in enumerate(study.times):
        other,te=study.split(k)
        tr=other[::2]
        rest=other[1::2]
        assert np.array_equal(np.sort(np.r_[tr,rest,te]),np.arange(8))
        X,ids=study.panels('train'+str(k),tr)
        R=study.centred(tr,X)
        for m,name in enumerate(['R_to_A','A_to_R']):
            B,C=study.maps(tr,R,m)
            def pack(i):
                return R[i][m]@B,R[i][m]@C,R[i][1-m]
            worker,info=compose([[pack(i)] for i in rest],op)
            trace.append(dict(day=day,direction=name,train=tr.tolist(),sc_screen_confirm=rest.tolist(),
                              test=te.tolist(),ids=ids.tolist(),**info))
            one,full,y=pack(k)
            preds=dict(one=one,full=full,**worker.out(one,full))
            for model,p in preds.items():
                rows.append(dict(day=day,direction=name,model=model,**perf(y,p)))
        print(day,flush=True)
    a=pd.DataFrame(rows)
    a.to_csv(save/'nested.tsv',index=False,sep='\t',float_format='%.10g',na_rep='NA')
    print(a.groupby(['direction','model']).r2.mean())
    (save/'nested.json').write_text(json.dumps(dict(graph=graph,trace=trace),separators=(',',':'))+'\n')

if __name__=='__main__':
    run(*map(Path,sys.argv[1:3]))
