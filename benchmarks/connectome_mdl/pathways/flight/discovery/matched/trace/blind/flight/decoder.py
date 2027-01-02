"""Does the response reveal which terminal was inhibited? Exact blocked label enumeration."""
from pathlib import Path
import numpy as np,pandas as pd,h5py,itertools,sys
from synth import NUM,evaluate,compile_program
from model import trees
from inputs import save

def data(root,out):
    a=pd.read_csv(out/'angles.csv.gz')
    a=a[a.arm.isin(['b3','i2'])&a.action.eq('GtACR1')].reset_index(drop=True)
    rec=[]
    for name in a.id:
        with h5py.File(root/'nwb'/(name+'.nwb')) as h:
            from data import COLUMNS
            v=np.stack([h['acquisition/'+c+'/data'][()] for c in COLUMNS],axis=1)
            def window(start,end):
                s=80+8*start;e=80+8*end
                amps=np.ptp(v[s:e+1,[3,6]],axis=0)
                return np.r_[(v[e,:3]-v[s,:3]+180)%360-180,amps,amps[0]-amps[1]]
            rec.append(np.r_[window(-10,0),window(20,30)])
    frame=pd.DataFrame(np.stack(rec));frame['day']=a.session;frame['group']=a.arm
    daily=frame.groupby(['day','group']).median().reset_index()
    assert daily.day.is_unique and len(daily)==13
    daily.to_csv(out/'decoder_features.csv',index=False)
    return daily

def test(table,out):
    days=table.day.values; y=table.group.eq('i2').to_numpy()
    pairs=np.array(list(itertools.combinations(range(len(days)),2)))
    labels=np.zeros((1287,len(days)),bool)
    configs=np.array(list(itertools.combinations(range(len(days)),int(y.sum()))))
    assert len(configs)==len(labels)
    labels[np.arange(len(labels))[:,None],configs]=True
    true=np.flatnonzero((labels==y).all(1)).item()
    # Binary contrasts for every single-operator urH-ASA term versus all six raw channels.
    from engine import ops
    bank=list(range(6))+[t for t in trees(6,False) if len(ops(t))==1]
    rows=[];summary={};rules={}
    for tag,cols in [('pre',range(6)),('post',range(6,12))]:
        raw=table[list(cols)].values
        scores=np.zeros((len(labels),2))
        for l,r in pairs:
            train=np.ones(len(days),bool);train[[l,r]]=False
            x=(raw-raw[train].mean(0))/np.maximum(raw[train].std(0),1e-9)
            X=np.stack([evaluate(t,tuple(x.T),NUM) for t in bank],axis=1)
            X=(X-X[train].mean(0))/np.maximum(X[train].std(0),1e-8)
            idx=np.flatnonzero(labels[:,l]!=labels[:,r])
            mask=labels[idx][:,train].astype(float)
            contrast=(mask/4-(1-mask)/7)@X[train]
            for j,limit in enumerate([6,len(bank)]):
                pick=np.argmax(abs(contrast[:,:limit]),axis=1)
                order=np.sign(contrast[np.arange(len(idx)),pick]*(X[l,pick]-X[r,pick]))
                result=.5+.5*order*np.where(labels[idx,l],1,-1)
                scores[idx,j]+=result
                if y[l]!=y[r]:
                    a=np.flatnonzero(idx==true).item()
                    t=bank[pick[a]]
                    rows.append([tag,j,days[l],days[r],str(t),result[a]])
                    if isinstance(t,tuple) and str(t) not in rules:rules[str(t)]=compile_program([t],x[:,None,:])
        scores/=40
        summary[tag]=dict(raw=float(scores[true,0]),search=float(scores[true,1]),
             raw_tail=float(np.mean(scores[:,0]>=scores[true,0])),search_tail=float(np.mean(scores[:,1]>=scores[true,1])),
             null=scores.mean(0),maps=len(scores),terms=len(bank))
        np.savetxt(out/('null_'+tag+'.csv'),scores,delimiter=',',fmt='%.6g',header='raw,search',comments='')
    print(summary)
    pd.DataFrame(rows,columns=['period','search','left','right','rule','correct']).to_csv(out/'decode.csv',index=False)
    save(out/'decoder.json',dict(summary=summary,writer=rules))
if __name__=='__main__':
    root,out=map(Path,sys.argv[1:]);test(data(root,out),out)
