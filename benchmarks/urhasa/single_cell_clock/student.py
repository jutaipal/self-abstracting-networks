"""Inspect a single blinded dose prediction after replay. No training or retuning."""
from pathlib import Path
import argparse,json
from fit import D,HERE,M,Z,TIME,read
from score import observed
import pandas as pd
import numpy as np

def inspect(folder,compound,gene,dose,rep):
    f=folder/'freeze'
    bundle=json.loads((f/'log20.json').read_text())
    names=bundle['compounds']
    i=names.index(compound)
    fold,=[u for u in bundle['folds'] if u['kind']=='dose' and u['rep']==rep and D[u['k']]==dose]
    row,=[t for t in bundle['trace'] if t['rep']==rep and t['dose']==dose and i in t['target_indices']]
    genes=pd.read_csv(HERE/'data/genes.tsv',sep='\t').iloc[Z[f'p{rep}_0']].reset_index(drop=True)
    matches=genes.index[(genes.id==gene)|(genes.gene_short_name==gene)]
    if len(matches)!=1:
        raise SystemExit("Choose a unique Ensembl ID in this training panel. Matches: "+str(genes.loc[matches]))
    j=matches.item()
    print(compound,M[M.treatment==compound].product_name.iloc[0],gene,genes.id[j])
    print("Hidden dose",dose,"nM, source replicate",rep,"target",3-rep,"fold",row['fold'])
    print("Chosen b",row['selected'],"SC passed screen",row['use'],"gate",row['reasons'] or 'accepted')
    a,t=fold['train'],fold['test']
    X=read([compound],rep,0,'log',a)[0,:,j].reshape(2,3)
    print("Observed training values")
    print(pd.DataFrame(X,index=[24,72],columns=[d for d in D if d!=dose]).round(5))
    with np.load(f/'log20.npz') as pred:
        rows={m:pred[fold['key']+'_'+m][i,:,j] for m in ['dose','unit','two','chosen','sc','gated']}
    rows['observed']=observed([compound],rep,0,'log',t)[0,:,j]
    print("Predictions and held-out target by hour")
    print(pd.DataFrame(rows,index=TIME[t]).round(5))
    a=pd.read_csv(folder/'results/log20_raw.tsv.gz',sep='\t')
    for kind in ['dose','time','joint']:
        z=a[a.kind==kind].groupby(['drug','model']).mse.mean().unstack()
        print(kind,'wins',int((z.unit<z.dose).sum()),'of',len(z),'RMSE difference',
              round(np.sqrt(z.unit.mean())-np.sqrt(z.dose.mean()),6))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--compound',default='S1085')
    p.add_argument('--gene',default='GAPDH')
    p.add_argument('--dose',choices=D,type=int,default=100)
    p.add_argument('--rep',choices=[1,2],type=int,default=1)
    inspect(**vars(p.parse_args()))
