"""Post hoc sensory-branch audit. Preserve the first pass and its failure."""
from pathlib import Path
import gzip,sys,json
import numpy as np, pandas as pd
from replay import load
from model import fit, predict, interval,save_book
from confirm import restore
from inputs import save

def examine(root,out):
    tq,p,heat,fold,d,_=load(root)
    history=lambda z:z.reshape(-1,20)[:,4:8]
    phi=history(p)*np.pi/1024
    delta=np.diff(p.reshape(-1,20)[:,3:8],axis=1)
    visual=((delta+2048)%4096-2048)*360/4096
    x=np.stack([history(tq),history(heat),visual,np.sin(phi),np.cos(phi)],axis=2)
    mirror=x.copy();mirror[:,:,[2,3]]*=-1
    y=tq.reshape(-1,20)[:,8:11].mean(1,keepdims=True)
    log=pd.read_csv(out/'replay_predictions.csv.gz')
    np.testing.assert_allclose(log.actual,y[:,0],atol=1e-4)
    assert np.array_equal(log.fold,np.repeat(fold,960))
    with gzip.open(out/'replay_models.json.gz') as f: models=json.load(f)
    book=[];pred={}
    for b in models:
        k=b['test'];te=(log.fold==k).values;va=(log.fold==((k+1)%len(models))).values;tr=~(te|va)
        rec=dict(test=k,models={})
        for tag in ['heat','joint']:
            idx,prior=restore(b['models'][tag])
            z=predict(prior,x[:,:,idx])
            np.testing.assert_allclose(z[te,0],log[tag].values[te],atol=.0001)
            if tag=='heat':base=z
            else:
                pred.setdefault('joint_mirror',np.full_like(y,np.nan))[te]=predict(prior,mirror[te][:,:,idx])
                pred.setdefault('joint',np.full_like(y,np.nan))[te]=z[te]
        pred.setdefault('base',np.full_like(y,np.nan))[te]=base[te]
        # A separate residual fit. The first stage is already frozen on the same split.
        for tag,idx in [('motion',[2]),('phase',[3,4]),('scene',[2,3,4])]:
            xx=np.ascontiguousarray(x[:,:,idx])
            win,lin=fit(xx,y-base,tr,va,True)
            for label,m in [(tag,win),(tag+'_linear',lin)]:
                rec['models'][label]=[idx,m]
                pred.setdefault(label,np.full_like(y,np.nan))[te]=base[te]+predict(m,xx[te])
                pred.setdefault(label+'_mirror',np.full_like(y,np.nan))[te]=base[te]+predict(m,mirror[te][:,:,idx])
        print(k,rec['models']['motion'][1]['terms'],rec['models']['scene'][1]['terms'])
        book.append(rec)
    save_book(out/'branch_models.json.gz',book)
    for n,u in pred.items():
        assert np.isfinite(u).all()
        log[n]=u[:,0]
    report={}
    for tag,sel in [('all',np.ones(len(log),bool)),('cold',log.cold.values),('turn',log.turn.values),('cold_turn',(log.cold&log.turn).values)]:
        a=log[sel];loss={k:(v[sel,0]-y[sel,0])**2 for k,v in pred.items()}
        rep={}
        for key,v in loss.items():
            if key.endswith('_mirror') or key=='base':continue
            group=a.date.values
            rep[key]=dict(heat=interval(v,loss['base'],group),mirror=interval(v,loss[key+'_mirror'],group),
                          block=interval(v,loss['base'],a.fold.values),rmse=v.mean()**.5,
                          components=[1-v[a.fold.values==k].sum()/loss['base'][a.fold.values==k].sum() for k in sorted(set(a.fold))])
        report[tag]=rep
        print(tag,[(k,round(r['heat']['skill'],4),round(r['mirror']['skill'],4)) for k,r in rep.items()])
    save(out/'branch.json',report)
    # Save residuals alone alongside the immutable first pass.
    jj=log[['fly','period','second']].copy()
    for k,v in pred.items():
        if k!='base':jj[k]=(v-pred['base'])[:,0]
    jj.to_csv(out/'branch_corrections.csv.gz',index=False,float_format='%.7g',compression=dict(method='gzip',mtime=0))

def ambiguity(out):
    # Any measured scalar trace can be matched by many distributed representations.
    w=np.load('../../results/wing12.npz')['transfer']
    u,s,v=np.linalg.svd(w,full_matrices=False)
    rank=int(np.linalg.matrix_rank(w));assert rank==12
    # Arbitrary example readout, NOT a biological yaw weight or sensory measurement.
    q=np.random.default_rng(270622).normal(size=12);q/=np.linalg.norm(q)
    pattern=w.T@q;pattern/=pattern@pattern
    alternative=pattern+(u[:,1]@q*v[0]/s[0]-u[:,0]@q*v[1]/s[1])
    z=pd.read_csv(out/'replay_predictions.csv.gz').joint.values
    output=w@np.stack([pattern,alternative]).T
    assert np.linalg.norm(output[:,0]-output[:,1])>1e-4
    replay=z[:,None]*(q@output)
    np.testing.assert_allclose(replay,np.column_stack((z,z)),atol=1e-9,rtol=0)
    save(out/'ambiguity.json',dict(rank=rank,input_count=w.shape[1],hidden_dimension=w.shape[1]-rank,
        readout=q,example_motor_vectors=output,scalar_max_error=abs(replay-z[:,None]).max(),
        example_motor_difference=np.linalg.norm(output[:,0]-output[:,1]),nonzero_sources=[int(np.count_nonzero(k)) for k in (pattern,alternative)]))
if __name__=='__main__':
    root,out=map(Path,sys.argv[1:])
    examine(root,out);ambiguity(out)
