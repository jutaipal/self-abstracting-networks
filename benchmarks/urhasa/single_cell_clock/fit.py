"""Freeze all outer predictions without ever handing a predictor the outer test outcomes."""
import sys,json
from pathlib import Path
from models import DOSE,TIME,COLUMNS,predict,nested,languages
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
M=pd.read_csv(HERE/'data/blocks.tsv',sep='\t')
Z=np.load(HERE/'data/panel.npz',allow_pickle=False)
D=[10,100,1000,10000]

def compounds(n):
    smallest=M[M.dose>0].groupby('treatment').n.min()
    return sorted(smallest[smallest>=n].index)

def read(ids,r,visit,which,idx):
    # Access the panel chosen by this fold only. Never screen on its union.
    panel=Z[f'p{r}_{visit}']
    assert len(set(panel))==256
    a=M[M.replicate.eq('rep'+str(r))].reset_index().set_index(['treatment','time_point','dose'])['index']
    i=np.array([[a[t,TIME[j],D[DOSE[j]]] for j in idx] for t in ids])
    veh=np.array([a['S0000',TIME[j],0] for j in idx])
    def values(rows):
        entry=Z['umi' if which=='log' else 'detect'][rows[...,None],panel]
        if which=='log':
            return np.log2(1+10000.*entry/M.human_umi.to_numpy()[rows,None])
        return entry/M.n.to_numpy()[rows,None]
    return values(i)-values(veh)[None,:,:]

def plans():
    for hold in [24,72]:
        yield 'time',hold,-1,np.flatnonzero(TIME!=hold),np.flatnonzero(TIME==hold)
        for k in range(4):
            yield 'joint',hold,k,np.flatnonzero((TIME!=hold)&(DOSE!=k)),np.flatnonzero((TIME==hold)&(DOSE==k))
    for k in range(4):
        yield 'dose',0,k,np.flatnonzero(DOSE!=k),np.flatnonzero(DOSE==k)

def main(out):
    coords,writer=languages()
    out.mkdir(parents=True,exist_ok=True)
    (out/'writer.json').write_text(json.dumps(writer,indent=2)+'\n')
    for n,which in [(20,'log'),(5,'log'),(20,'detection')]:
        ids=compounds(n)
        rows=[];preds={};tr=[]
        for r in [1,2]:
            for kind,hold,k,train,test in plans():
                visit=(96-hold) if hold else 0
                if hold: assert hold not in TIME[train] and np.all(TIME[test]==hold)
                if k>=0: assert k not in DOSE[train] and np.all(DOSE[test]==k)
                A=read(ids,r,visit,which,train)
                if kind=='dose':
                    P,trace=nested(A,train,test,coords,10000+10*k+100*r)
                    tr.extend([dict(rep=r,dose=D[k],**row) for row in trace])
                else:
                    P=predict(A,train,test,coords)
                    if kind=='time':
                        assert np.array_equal(DOSE[train],DOSE[test])
                        P["copy"]=A
                key=f'f{len(rows)}'
                for name,B in P.items():
                    assert B.shape==(len(ids),len(test),256) and np.isfinite(B).all()
                    preds[key+'_'+name]=B
                rows.append(dict(key=key,kind=kind,hold=hold,k=k,rep=r,visit=visit,
                         train=train.tolist(),test=test.tolist(),models=list(P)))
        stem=out/f'{which}{n}'
        stem.with_suffix('.json').write_text(json.dumps(dict(compounds=ids,folds=rows,trace=tr),separators=(',',':'))+'\n')
        np.savez_compressed(stem.with_suffix('.npz'),**preds)
        print(which,n,len(ids),len(rows),len(tr),'done',flush=True)

if __name__=="__main__":
    main(Path(sys.argv[1]))
