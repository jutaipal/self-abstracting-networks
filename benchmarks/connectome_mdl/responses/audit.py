"""Independent checks and exploratory diagnostics. No candidate selection here."""
import hashlib,json,re,sys
from pathlib import Path
import pandas as pd
import numpy as np
from fly_data import load_fly
from atlas import load_atlas
from maps import get
from hierarchy import read,execute,expand
from engine import Bank,fit,metrics,predict
from scipy.signal import lfilter

def run(raw,dest):
    report={}
    a,stim=load_fly(raw)
    dt=.03203
    grid=.16+np.arange(6700)*dt
    u,v=(np.interp(grid,*stim[k]) for k in ('mseq_exp','inverse_mseq_exp'))
    fly=json.loads((dest/'fly.json').read_text())
    np.testing.assert_allclose(np.corrcoef(u[300:6500],v[300:6500])[0,1],fly['stimulus_r'],atol=1e-12)
    d=pd.read_csv(dest/'fly_trials.csv')
    curves=pd.read_csv(dest/'fly_curves.csv.gz')
    report['stim_check']=fly['stimulus_r']
    assert set(d.exp_id)==set(a.exp_id[a.stim=='inverse_mseq_exp'])
    # Independent held-out rescore and simple forced contemporaneous control.
    records=a.set_index('exp_id').loc[d.exp_id]
    trial=np.stack([np.interp(grid,t,s) for t,s in zip(records.t,records.s)])
    test=trial[:,4800:6500]
    assert len(test)==93 and d.animal_id.nunique()==65
    rr=[];folds=[]
    for i,row in d.iterrows():
        part=curves[curves.fold==row.fold]
        z=part.full.to_numpy()
        assert abs(np.corrcoef(test[i],z)[0,1]-row.full_r)<1e-7
        assert abs(np.mean((test[i]-z)**2)-row.full_mse)<1e-7
        rr.append(float(np.corrcoef(test[i],v[4800:6500])[0,1]))
        folds.append(row.fold)
    d['unaltered_stimulus_r']=rr
    report['instant_input_r']=float(d.groupby('animal_id').unaltered_stimulus_r.mean().mean())
    report['by_receptor']=d.groupby(['ORN','animal_id'])[['full_r','linear_r','FIR_r','one_op_r']].mean().groupby('ORN').mean().T.to_dict()
    # Population averages used only for display. Weight each animal equally.
    response=[]
    for k in range(3):
        y=test[d.fold==k]
        obs=pd.DataFrame(y).groupby(d.animal_id[d.fold==k].values).mean().mean(0).to_numpy()
        row=curves[curves.fold==k].copy()
        row['animal_mean']=obs
        response.append(row[['fold','time','stimulus','animal_mean','full','FIR']])
    pd.concat(response).to_csv(dest/'display.csv.gz',index=False,float_format='%.10g',compression={'method':'gzip','mtime':0})
    # Check trial medians and repeatability. No imputation or functional threshold.
    labels,m,arr,_=load_atlas(raw/'funatlas.h5')
    keys={re.sub(r'(?<![0-9])([1-9])$',r'0\1',name.decode()):j for j,name in enumerate(labels)}
    df=pd.read_csv(dest/'worm.csv.gz')
    arrays=[arr[keys[r.recorded],keys[r.stimulated]] for r in df.itertuples()]
    np.testing.assert_allclose([np.median(z) for z in arrays],df['median'],atol=1e-9)
    pairs=[z for z in arrays if len(z)>=6]
    rng=np.random.default_rng(270203)
    vals=[]
    for j in range(30):
        # Shuffle only within pair. Trials have no animal IDs in this file.
        parts=[rng.permutation(z) for z in pairs]
        med=np.array([[np.median(z[::2]),np.median(z[1::2])] for z in parts])
        vals.append(float(np.corrcoef(med.T)[0,1]))
    report['repeatability']=dict(n=len(pairs),correlations=vals,median=float(np.median(vals)))
    # Prove agreement for the complete worm operator at every recorded input.
    matrix=[]
    for tag in ['worm','gap']:
        obj=read(Path('../tour/stats')/(tag+'_selected.hier.json.gz'))
        w=expand(obj)
        sources=np.unique(df.source)
        np.testing.assert_array_equal(execute(obj,np.eye(len(w))[sources]),w[sources])
        x=w[df.source,df.target]
        matrix.append(w)
        report[tag+'_raw_r']=float(np.corrcoef(x,df['median'])[0,1])
    # Synthetic positive on real geometry and sampling mask. No reference to
    # recorded response values in this control. Detect a composition or abstain.
    c,g=map(lambda z:z.astype(float),matrix)
    di=np.maximum((c+g).sum(0),1);do=np.maximum((c+g).sum(1),1)
    bank=Bank({'C':(1,lambda z:z@c),'G':(1,lambda z:z@g),'I':(1,lambda z:z/di),
               'O':(1,lambda z:z/do),'root':(1,np.sqrt),'log':(1,np.log1p),'product':(2,np.multiply)})
    tab=json.loads((dest/'worm.json').read_text())
    a1=df.source.to_numpy();a2=df.target.to_numpy()
    X=bank.features(np.eye(len(c)),lambda v:v[a1,a2])
    known=np.sqrt((c@g)[a1,a2])
    sf=df.fold.to_numpy();tf=df.recorded_group.map(tab['class_fold']).to_numpy()
    tr=(sf>1)&(tf>1);va=(sf==1)&(tf!=0);te=sf==0
    assert np.isfinite(tf).all()
    results=[]
    for seed in range(5):
        noise=np.random.default_rng([270204,seed]).standard_normal(len(df))
        for kind,y in [('planted',known+.1*known[tr].std()*noise),('noise',noise)]:
            models=fit(X[tr],y[tr],X[va],y[va],bank,{'full':lambda t:True,'direct':lambda t:t.count('C')+t.count('G')<=1})
            results.append(dict(seed=seed,kind=kind,terms=models['full']['terms'],
                                **{k:metrics(y[te],predict(X[te],m)) for k,m in models.items()}))
    report['positive_control']=results
    # Anatomical bridge. Mapping is conditional on the strongest same-side input,
    # not on record-to-skeleton identity. No downstream functional targets.
    ids,w,anno,models=get(raw.parent/'inputs','fly')
    olf=np.where([u[0]=='sensory' and u[2]=='olfactory' for u in anno])[0]
    pn=[i for i,b in enumerate(anno) if b[0]=='PN' and '; uPN;' in b[2] and 'olfactory' in b[2]]
    inp=olf[w[olf[:,None],pn].argmax(0)]
    assert len(pn)==len(set(inp))==len(olf)==42 and w[:,olf].sum()==0
    obj=read(Path('../tour/stats/fly_selected.hier.json.gz'))
    assert obj['ids']==list(ids)
    np.testing.assert_array_equal(execute(obj,np.eye(len(ids))[olf]),w[olf])
    mapping=[]
    for i,j in zip(inp,pn,strict=True):
        glom=anno[j][2].split(' PN')[0]
        labels=glom.split('&')
        observed=sorted(set(d.ORN)&set(labels))
        assert anno[i][1]==anno[j][1]
        mapping.append(dict(annotation=glom,conditional_match='+'.join(observed),side=anno[i][1],
          sensory=ids[i],projection=ids[j],count=int(w[i,j]),runner_up=int(np.sort(w[olf,j])[-2])))
    pd.DataFrame(mapping).to_csv(dest/'fly_ports.csv',index=False)
    assert sum(bool(x['conditional_match']) for x in mapping)==18
    report['mapped_sensory']=len(mapping)
    report['fly_olfactory_incoming']=int(w[:,olf].sum())
    print('worm raw r, repeat, stimulus',report['worm_raw_r'],report['gap_raw_r'],report['repeatability']['median'],report['instant_input_r'])
    print('synthetic',[(v['kind'],v['terms'],round(v['full']['r2'],3)) for v in results])
    (dest/'audit.json').write_text(json.dumps(report,allow_nan=False,indent=1)+'\n')
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
