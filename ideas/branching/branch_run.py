#!/usr/bin/env python3
"""Matched matrix searches. Python 3.10+, NumPy and PyTorch. No data downloads."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import signal
import time
import zipfile

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch

RULES=('independent','nested','switch','overlap','gaussian','smooth','shuffle','pure_noise')
SCALES=(.45,1.)
ARMS=('parallel','recursive','branching','reversible')
METHODS=('constant','one')+ARMS
TESTS=(('parallel','branching'),('recursive','branching'),('branching','reversible'),('parallel','recursive'))
STAGES={'smoke':(31001,1),'confirm':(31101,100)}
N,V,T,P,D=2048,512,2048,512,128
BUDGET=84
STOP=False
METRICS=('mse','rare','common','effect_mse','predicted_change_ms','true_change_ms','validation')


def rng(seed,stream):
    return np.random.default_rng([seed,stream,1987])


def settings():
    return [(r,s,D) for r in RULES for s in SCALES]+[(r,1.,2*D) for r in RULES[:2]]


def indices(rule):
    if rule=='nested':
        return (0,1,2,3)
    if rule=='overlap':
        return (1,2,3,4,5)
    return (2,3,4,5)


def state_sets(seed,rule):
    g=rng(seed,0)
    pool=np.stack([g.permutation(256) for _ in range(256)])
    def sample(start,width):
        ids=np.arange(256)[:,None]+256*pool[:,start:start+width]
        return g.permutation(ids.ravel())
    train=sample(0,8)
    val=sample(8,2)
    test=sample(10,8)
    mask=sum(1<<i for i in indices(rule))
    bit=1<<indices(rule)[-1]
    prefix=[i for i in range(256) if i&mask==mask]
    on=[]
    for i in prefix:
        available=np.intersect1d(pool[i,18:],pool[i-bit,18:])
        on.extend(i+256*g.choice(available,P//len(prefix),replace=False))
    on=np.asarray(on)
    ids=np.concatenate([train,val,test,on-bit,on])
    if len(ids)!=N+V+T+2*P or np.unique(ids).size!=ids.size:
        raise ValueError('Overlapping latent states')
    return ((ids[:,None]>>np.arange(16)&1)*2-1).astype(float)


def truth(z,rule):
    a=((z[:,0]>0)&(z[:,1]>0)).astype(float)
    r=(z[:,indices(rule)]>0).all(1)
    y=2*(a-.25)-3*(r-.0625)
    if rule=='switch':
        y=z[:,0]*z[:,1]*(1-2*r)
    elif rule=='overlap':
        y=2*(a-.25)+(1.6*z[:,6]-2.)*r+.55*z[:,7]*z[:,8]
    elif rule=='smooth':
        y=np.tanh(z[:,0]+.7*z[:,1]-.45*z[:,6])*(1-2*r)+.45*z[:,7]
    elif rule=='pure_noise':
        y=np.zeros(len(z))
    return y,r


def data(seed,rule,scale,width,device,inspect=False):
    z=state_sets(seed,rule)
    g=rng(seed,1)
    rotation=np.linalg.qr(g.normal(size=(D,D)))[0]
    def paired(a):
        return np.concatenate((a,a[-P:]),axis=0)
    size=N+V+T+P
    magnitude=paired(abs(g.normal(size=(size,16))))
    if rule in ('gaussian','smooth'):
        z*=magnitude
    noise=paired(g.normal(size=(size,D-16)))
    x=np.column_stack([z,scale*noise])@rotation
    if width==D*2:
        extra=rng(seed,5)
        more=paired(extra.normal(size=(size,D)))
        q=np.linalg.qr(extra.normal(size=(width,width)))[0]
        x=np.column_stack((x,more*scale))@q
    elif width!=D:
        raise ValueError('Unknown dimension')
    y,r=truth(z,rule)
    if r[-2*P:-P].any() or not r[-P:].all():
        raise ValueError('Bad intervention')
    response=y[:N+V]+.35*g.normal(size=N+V)
    if rule=='pure_noise':
        response=rng(seed,3).normal(size=N+V)
    if rule=='shuffle':
        p=rng(seed,4)
        groups=2*(z[:,0]>0)+(z[:,1]>0)
        for left,right in ((0,N),(N,N+V)):
            for typ in range(4):
                idx=left+np.flatnonzero(groups[left:right]==typ)
                response[idx]=p.permutation(response[idx])
    def tensor(a):
        return torch.as_tensor(a,dtype=torch.float32,device=device)
    fit=(tensor(x),tensor(response[:N]),tensor(response[N:]))
    score=(tensor(y[N+V:]),torch.as_tensor(r[N+V:N+V+T],device=device))
    if inspect:
        return fit,score,z
    return fit,score


class Search:
    """Rows are examples. Columns are proposals, batched on device."""
    def __init__(self,x,y,val):
        self.y,self.val=y,val
        self.h=x-x[:N].mean(0)
        self.x=self.h[:N]
        self.k=torch.arange(2,9,device=x.device,dtype=x.dtype)
        self.inv=torch.linalg.solve(self.x.T@self.x,self.x.T)
        mat=(self.x.T*(y-y.mean()))@self.x/N
        ev,q=torch.linalg.eigh(.5*(mat+mat.T))
        self.sign=(((self.h@q[:,[0,-1]]).square()@ev[[0,-1]])>=0).long()
        self.columns=0
        self.checks=[]
        self.slots=torch.arange(81,device=x.device)

    def bank(self,signals):
        # Four sources, seven equally spaced count hypotheses per source.
        if signals.shape!=(N,4):
            raise ValueError('Incorrect search budget')
        k=self.k.repeat(4)
        def counts(a):
            return torch.minimum(((a+k)*.5).round().clamp_min(0.),k)
        def scale(p):
            return (k/p.square().mean(0).clamp_min(1e-12)).sqrt()
        w=(self.inv@(signals-signals.mean(0))).repeat_interleave(7,dim=1)
        for _ in range(8):
            p=self.x@w
            w=self.inv@(2*counts(p*scale(p))-k)
        scores=self.h@(w*scale(self.x@w))
        self.checks.append(torch.isfinite(scores).all())
        self.columns+=w.shape[1]
        return counts(scores).long()

    def levels(self,codes,default):
        # Fixed-size reductions avoid nondeterministic floating-point scatter updates.
        hit=(codes[:N].T[:,:,None]==self.slots).float()
        amounts=hit.transpose(1,2)@torch.stack((torch.ones_like(self.y),self.y),1)
        count,total=amounts.unbind(-1)
        out=(total/count.clamp_min(1)).T.gather(0,codes)
        return torch.where(count.T.gather(0,codes)>0,out,default)

    def loss(self,pred):
        return (pred[N:N+V]-self.val[:,None]).square().mean(0)

    def roots(self):
        y=self.y
        u=y-y.mean()
        cols=torch.stack(((y*(2*self.sign[:N]-1)<0).float(),u,u.square(),(u>u.std()).float()),1)
        a=self.bank(cols)
        raw=self.levels(a,y.mean())
        signed=self.levels(2*a+self.sign[:,None],raw)
        choices=torch.cat((raw,signed),1)
        # Rank roots by their single-axis fit. Keep the sign readout for final selection.
        losses=self.loss(raw)
        self.best=losses.argmin().expand(4)
        self.roots4=losses.view(4,7).argmin(1)+7*torch.arange(4,device=y.device)
        self.root_codes=a
        self.root_mean=raw
        self.initial=choices
        self.constant=y.mean().expand(len(self.h),1)

    def propose(self,base,mean,parallel,last):
        y=self.y[:,None]
        r=(y-y.mean()).expand(-1,4) if parallel else y-mean[:N]
        r=r-r.mean(0)
        u=r/r.square().mean(0).clamp_min(1e-10).sqrt()
        # First slot reproduces the prior absolute deviation trigger.
        if last:
            signals=torch.stack((u[:,0].square()*(u[:,0].abs()>1.5),
                (u[:,1]<-1.25).float(),(u[:,2]>1.5).float(),u[:,3].clamp(-1.5,1.5)),1)
        else:
            signals=torch.stack(((u[:,0].abs()>2).float(),(u[:,1]<-2).float(),
                (u[:,2]>2).float(),u[:,3].abs()),1)
        extra=self.bank(signals)
        codes=9*base.repeat_interleave(7,dim=1)+extra
        pred=self.levels(codes,mean.repeat_interleave(7,dim=1))
        return extra,pred

    def decide(self,arm):
        if arm=='constant':
            return self.constant[:,0],torch.full((6,),-1,device=self.y.device,dtype=torch.long)
        blocks=[self.initial]
        axes=torch.arange(28,device=self.y.device)
        trace=[torch.stack((axes//7,axes%7+2,axes*0-1,axes*0-1,axes*0),1).repeat(2,1)]
        if arm!='one':
            branch=arm in ('branching','reversible')
            ix=self.roots4 if branch else self.best
            base,mean=self.root_codes[:,ix],self.root_mean[:,ix]
            child,pred=self.propose(base,mean,arm=='parallel',False)
            blocks.append(pred)
            roots=ix.repeat_interleave(7)
            trace.append(torch.stack((roots//7,roots%7+2,axes//7,axes%7+2,axes*0+1),1))
            if arm=='reversible':
                kept=self.loss(pred).view(4,7).argmin(1)+7*torch.arange(4,device=ix.device)
                base=child[:,kept]
                mean=self.levels(base,self.y.mean())
                parent_width=kept.repeat_interleave(7)%7+2
            else:
                # Compute the same four independent marginal tables as in the revision arm.
                mean=self.levels(base,self.y.mean())
                parent_width=roots%7+2
            _,last=self.propose(base,mean,arm=='parallel',True)
            blocks.append(last)
            trace.append(torch.stack((roots//7,parent_width,axes//7,axes%7+2,axes*0+2),1))
        all_pred=torch.cat(blocks,1)
        losses=self.loss(all_pred)
        self.checks.append(torch.isfinite(losses).all())
        choice=losses.argmin()
        selected=torch.cat(trace).index_select(0,choice.view(1))[0]
        return all_pred.index_select(1,choice.view(1))[:,0],torch.cat((selected,choice.view(1)))


@torch.no_grad()
def predict(x,y,val):
    model=Search(x,y,val)
    model.roots()
    values=[]
    for arm in METHODS:
        start=model.columns
        values.append(model.decide(arm))
        if arm in ARMS and model.columns-start+28!=BUDGET:
            raise RuntimeError('Unmatched number of proposals')
    if not bool(torch.stack(model.checks).all()):
        raise FloatingPointError('Nonfinite candidate')
    return torch.stack([v[0] for v in values]),torch.stack([v[1] for v in values])


def evaluate(fit,score):
    truth_y,rare=score
    pred,trace=predict(*fit)
    delta=truth_y[-P:]-truth_y[-2*P:-P]
    change=pred[:,-P:]-pred[:,-2*P:-P]
    err=(pred[:,N+V:N+V+T]-truth_y[:T]).square()
    metrics=torch.stack((err.mean(1),err[:,rare].mean(1),err[:,~rare].mean(1),
                         (change-delta).square().mean(1),change.square().mean(1),
                         delta.square().mean().expand(len(pred)),
                         (pred[:,N:N+V]-fit[2]).square().mean(1)),1).cpu().numpy()
    if not np.isfinite(metrics).all():
        raise FloatingPointError('Invalid trial')
    fields=('root_source','kept_width','proposal_slot','new_width','round','candidate_index')
    return {arm:dict(**dict(zip(METRICS,map(float,row))),**dict(zip(fields,path)))
            for arm,row,path in zip(METHODS,metrics,trace.cpu().tolist())}


def paired_p(x):
    obs=abs(x.sum())
    g=rng(31337,51)
    count=0
    for _ in range(20):
        s=2*g.integers(0,2,(5000,len(x)),dtype=np.int8)-1
        count+=np.count_nonzero(np.abs(s@x)>=obs-1.e-12)
    return (count+1)/100001


def holm(p):
    ix=np.argsort(p)
    adjusted=np.empty(len(p))
    adjusted[ix]=np.minimum(1,np.maximum.accumulate(np.asarray(p)[ix]*np.arange(len(p),0,-1)))
    return adjusted


def tsv(rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def reports(records,stage):
    first,total=STAGES[stage]
    if len(records)!=total*len(settings()):
        return {}
    by_key={(r['seed'],r['rule'],r['scale'],r['width']):r for r in records}
    if len(by_key)!=len(records):
        raise ValueError('Duplicate case')
    rows=[]
    for seed in range(first,first+total):
        for rule,scale,width in settings():
            row=by_key[seed,rule,scale,width]
            for arm in METHODS:
                rows.append(dict(seed=seed,rule=rule,scale=scale,width=width,method=arm,**row['results'][arm]))
    cube=np.array([[r[k] for k in METRICS] for r in rows],dtype=float).reshape(
        total,len(settings()),len(METHODS),len(METRICS))
    if not np.isfinite(cube).all():
        raise ValueError('Invalid aggregate')
    wide=cube[:,-2:]
    cube=cube[:,:-2].reshape(total,len(RULES),2,len(METHODS),len(METRICS))
    means=[]
    for group,data in [('primary',cube[:,:2].mean(1))]+[(r,cube[:,i]) for i,r in enumerate(RULES)]:
        for j,scale in enumerate(SCALES):
            for k,arm in enumerate(METHODS):
                vals=data[:,j,k,:]
                means.append(dict(rule=group,scale=scale,width=D,method=arm,seeds=total,
                                  **dict(zip(METRICS,vals.mean(0)))))
    for group,data in [('primary',wide.mean(1))]+[(r,wide[:,i]) for i,r in enumerate(RULES[:2])]:
        for k,arm in enumerate(METHODS):
            means.append(dict(rule=group,scale=1.,width=2*D,method=arm,seeds=total,
                              **dict(zip(METRICS,data[:,k].mean(0)))))
    out={'scores.tsv':tsv(rows),'means.tsv':tsv(means)}
    if stage=='smoke':
        return out
    primary=cube[:,:2].mean(1)
    draw=rng(31337,52).integers(total,size=(20000,total))
    contrasts=[]
    for ref,cand in TESTS:
        delta=primary[:,:,METHODS.index(ref)]-primary[:,:,METHODS.index(cand)]
        x=delta[:,1,0]
        row=dict(reference=ref,candidate=cand,seeds=total,wins=int((x>0).sum()),
                 losses=int((x<0).sum()),p=paired_p(x))
        for name,ix,col in [('high_mse',1,0),('low_mse',0,0),('high_rare',1,1),('low_rare',0,1),
                            ('high_effect',1,3),('low_effect',0,3)]:
            d=delta[:,ix,col]
            samples=d[draw].mean(1)
            row[name+'_reduction']=d.mean()
            row[name+'_lo'],row[name+'_hi']=np.quantile(samples,[.025,.975])
            if name in ('high_rare','low_mse'):
                row[name+'_worsening_upper']=-np.quantile(samples,.05/(2*len(TESTS)))
        contrasts.append(row)
    for row,p in zip(contrasts,holm([r['p'] for r in contrasts])):
        row['holm']=p
        row['passes']=bool(row['high_mse_reduction']>0 and p<.05 and
                           row['low_mse_worsening_upper']<.01 and row['high_rare_worsening_upper']<.05)
    out['primary.tsv']=tsv(contrasts)
    sensitivity=[]
    high=primary[:,1]
    broad=wide.mean(1)
    for group,comp in [('extra_dimensions',[(name,name,broad[:,i]-high[:,i]) for i,name in enumerate(METHODS)]),
                       ('wide_reduction',[(ref,alt,broad[:,METHODS.index(ref)]-broad[:,METHODS.index(alt)])
                                          for ref,alt in TESTS])]:
        for ref,alt,diff in comp:
            row=dict(comparison=group,reference=ref,candidate=alt,seeds=total)
            for j,key in [(0,'mse'),(1,'rare'),(3,'effect_mse')]:
                row[key]=diff[:,j].mean()
                row[key+'_lo'],row[key+'_hi']=np.quantile(diff[:,j][draw].mean(1),[.025,.975])
            sensitivity.append(row)
    out['dimensions.tsv']=tsv(sensitivity)
    return out


def jobs(stage):
    first,total=STAGES[stage]
    cells=settings()
    for seed in range(first,first+total):
        for j in rng(seed,19).permutation(len(cells)):
            yield seed,*cells[j]


def manifest(stage,device):
    return dict(version=1,stage=stage,seed_start=STAGES[stage][0],panels=STAGES[stage][1],
                methods=list(METHODS),tests=list(map(list,TESTS)),proposals=BUDGET,rounds=3,
                cells=list(map(list,settings())),widths=[D,2*D],n_train=N,n_validation=V,n_test=T,pairs=P,
                python=platform.python_version(),numpy=np.__version__,torch=str(torch.__version__),
                device=device,model=torch.cuda.get_device_name() if device=='cuda' else platform.machine(),
                cuda=torch.version.cuda if device=='cuda' else None,
                sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def atomic(path,text):
    tmp=path.with_suffix(path.suffix+'.part')
    tmp.write_text(text,encoding='utf-8')
    tmp.replace(path)


def path_for(folder,job):
    seed,rule,scale,width=job
    return folder/f'cell_{seed}_{rule}_{scale}_{width}.json'


def load(folder,stage,device,report):
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'manifest.json'
    current=manifest(stage,device)
    if path.exists():
        meta=json.loads(path.read_text())
        if meta['stage']!=stage or meta['sha256']!=current['sha256'] or (not report and meta!=current):
            raise ValueError('Source or environment changed. Use the original run setup or a fresh output directory.')
    else:
        if report or any(folder.glob('cell_*.json')):
            raise ValueError('Missing run manifest in '+str(folder))
        meta=current
        atomic(path,json.dumps(meta,indent=2))
    records=[]
    todo=[]
    for job in jobs(stage):
        path=path_for(folder,job)
        if path.exists():
            r=json.loads(path.read_text())
            if (r['seed'],r['rule'],r['scale'],r['width'])!=job or set(r['results'])!=set(METHODS):
                raise ValueError('Wrong case in '+str(path))
            if not all(math.isfinite(v[k]) for v in r['results'].values() for k in METRICS):
                raise ValueError('Bad metrics in '+str(path))
            records.append(r)
        else:
            todo.append(job)
    return meta,records,todo


def package(root,states):
    tmp=root/'branch_results.tmp'
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as archive:
        archive.write(Path(__file__),'branch_run.py')
        for stage,(meta,records) in states.items():
            total=STAGES[stage][1]*len(settings())
            prefix=stage+'/'
            archive.writestr(prefix+'manifest.json',json.dumps(meta,indent=2))
            archive.writestr(prefix+'progress.txt',f'{len(records)}/{total} cells\n')
            if len(records)==total:
                files=reports(records,stage)
                files['timings.tsv']=tsv([{k:r[k] for k in ('seed','rule','scale','width','seconds')} for r in records])
                for name,content in files.items():
                    archive.writestr(prefix+name,content)
                    atomic(root/stage/name,content)
    tmp.replace(root/'branch_results.zip')


def stop(*_):
    global STOP
    if STOP:
        raise KeyboardInterrupt
    STOP=True
    print('Saving after this cell. Repeat the command to resume.',flush=True)


def run():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    ap.add_argument('--stage',choices=['suite','smoke','confirm'],default='suite')
    ap.add_argument('--out',type=Path,default=Path('branch_run'))
    ap.add_argument('--hours',type=float,default=0.,help='Budget per invocation, 0 for all')
    ap.add_argument('--max-cells',type=int,default=0,help='New cells before pausing, 0 for all')
    ap.add_argument('--report-only',action='store_true')
    args=ap.parse_args()
    if args.hours<0 or not math.isfinite(args.hours) or args.max_cells<0:
        ap.error('Invalid budget')
    device='cpu' if args.report_only else args.device
    if device=='cuda' and not torch.cuda.is_available():
        ap.error('CUDA unavailable in this Python environment. Use a CUDA build of PyTorch.')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
    root=args.out
    root.mkdir(parents=True,exist_ok=True)
    if os.name=='posix':
        import fcntl
        lock=(root/'.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGINT,stop)
    stages=list(STAGES) if args.stage=='suite' else [args.stage]
    states={}
    remaining=args.max_cells or math.inf
    deadline=time.perf_counter()+3600*args.hours if args.hours else math.inf
    paused=False
    for stage in stages:
        folder=root/stage
        if args.report_only and not (folder/'manifest.json').exists():
            continue
        meta,records,todo=load(folder,stage,device,args.report_only)
        states[stage]=(meta,records)
        total=len(records)+len(todo)
        print(f"{stage}  {len(records)}/{total} saved  {meta['model']}",flush=True)
        if args.report_only:
            continue
        for job in todo:
            started=time.perf_counter()
            if STOP or not remaining or started>=deadline:
                paused=True
                break
            trial=data(*job,device)
            result=evaluate(*trial)
            if stage=='smoke' and not records:
                if evaluate(*trial)!=result:
                    raise RuntimeError('Identical-input repeat failed')
            r=dict(seed=job[0],rule=job[1],scale=job[2],width=job[3],results=result,seconds=time.perf_counter()-started)
            atomic(path_for(folder,job),json.dumps(r,allow_nan=False))
            records.append(r)
            remaining-=1
            count=len(records)
            pace=np.median([t['seconds'] for t in records[-32:]])
            left=total-count+(len(settings())*STAGES['confirm'][1] if stage=='smoke' and args.stage=='suite' else 0)
            print(f'{stage} {count:4}/{total}  {100*count/total:5.1f}%  {job[0]} {job[1]:11} '
                  f'{job[2]:4.2f} d={job[3]}  {r["seconds"]:.2f}s  ETA {left*pace/60:.1f} min',flush=True)
        if paused:
            break
        if stage=='smoke':
            package(root,states)
    if not states:
        ap.error('No stages found')
    package(root,states)
    if paused:
        print('Paused. Keep all checkpoints and repeat this command to continue.')
    print('Archive:',root/'branch_results.zip',flush=True)


if __name__=='__main__':
    run()
