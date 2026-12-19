#!/usr/bin/env python3
"""PT005. Shared and private prediction on five noisy numerical tasks."""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var] = os.environ.get('PT_THREADS','1')
import argparse, csv, datetime, hashlib, io, json, math, platform, signal, sys, time, zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np

VERSION='PT005-v1'
T=5
CASES=('shared','mixed','conflict','unrelated')
MODELS=('pooled','local','multi','rank1','function1','adaptive')
STOP=False

def stop(*args):
    global STOP
    STOP=True
    print('\nFinishing the current paired trial and writing a report. A second Ctrl-C exits now.',flush=True)
    signal.signal(signal.SIGINT,signal.default_int_handler)

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-35,35)))

def generate(seed,case,n,d,quick=False):
    """Draw fresh blocks within each task. No membership, truth or task
    relation supplied to any learner. Two noisy count draws per row."""
    r=np.random.default_rng(seed)
    # Different cases matched on raw covariates, block effects and source basis.
    W=r.normal(size=(d,24))/np.sqrt(d)
    W*=r.uniform(.4,1.6,size=(1,24))
    H=r.normal(size=(24,2));H[:,1]=.85*H[:,0]+.53*H[:,1]
    shift=r.normal(size=(24,2));shift[:,1]=.85*shift[:,0]+.53*shift[:,1]
    local=r.normal(size=(T,24,2));local[:,:,1]=.85*local[:,:,0]+.53*local[:,:,1]
    direction=r.permutation(np.linspace(-1.5,1.5,T))
    coef=H[None,:,:]+.85*direction[:,None,None]*shift[None,:,:]+.32*local
    if case=='shared':coef=np.broadcast_to(H,(T,24,2)).copy()
    if case=='unrelated':coef=local.copy()
    if case=='conflict':coef[:,:,1]=-.60*coef[:,:,0]+.8*local[:,:,1]
    coef/=np.maximum(np.linalg.norm(coef,axis=1,keepdims=True),1e-6)
    def split(rows,split_id):
        # Every block is wholly assigned to one split.
        r=np.random.default_rng(np.random.SeedSequence([seed,split_id,87]))
        blocks=rows//32
        raw=r.standard_normal((T,blocks,32,d)).astype('f')
        shared=r.standard_normal((T,blocks,1,d)).astype('f')
        x=(.8*raw+.6*shared).reshape(T,rows,d)
        nuisance=r.standard_normal((T,blocks,1,1)).astype('f')
        nuisance=np.broadcast_to(nuisance,(T,blocks,32,1)).reshape(T,rows,1)
        latent=np.tanh(x@W.astype('f'))@coef.astype('f')
        logits=-2.6+2.5*latent[:,:,:1]+.45*nuisance
        rate=np.exp(np.clip(.35+1.42*latent[:,:,1:]+.20*nuisance,-3,3))
        # Replicate-specific noise plus a shared block effect. Both draws are
        # merged before computing the event and the positive-only label.
        y=np.zeros_like(rate)
        for _ in range(2):
            y+=(r.random(rate.shape)<sigmoid(logits))*(1+r.poisson(rate))
        return x,y[:,:,0]
    return [split(n,1),split(512 if quick else 2048,2),split(512 if quick else 2048,3),split(1024 if quick else 4096,4)]

def targets(y,scale=None):
    m=(y>0).astype('f')
    if scale is None:
        pos=np.log1p(y[m>0]);scale=(float(pos.mean()),max(.1,float(pos.std())))
    a=(np.log1p(y)-scale[0])/scale[1]
    return np.stack((m,a),axis=-1).astype('f'),scale

def loss_grad(o,t):
    p=sigmoid(o[...,0]);m=t[...,0];e=o[...,1]-t[...,1]
    den=max(1.,float(m.sum()))
    loss=float(np.mean(np.logaddexp(0.,o[...,0])-m*o[...,0])+.5*np.sum(m*e*e)/den)
    g=np.stack(((p-m)/m.size,m*e/den),axis=-1).astype('f')
    return loss,g

def init(r,d,w,mode):
    k=T if mode=='local' else 1
    h=1 if mode=='pooled' else T
    return [(r.normal(size=(k,d,w))/np.sqrt(d)).astype('f'),np.zeros((k,1,w),'f'),
            (r.normal(size=(h,w,2))*.025).astype('f'),np.tile(np.array([[[-1.5,0.]]],'f'),(h,1,1))]

def forward(x,a):
    u=np.tanh(x@a[0]+a[1])
    return u@a[2]+a[3],u

def gradients(x,t,a):
    o,u=forward(x,a);loss,g=loss_grad(o,t)
    b=(g@a[2].swapaxes(1,2))*(1-u*u)
    raw=[x.swapaxes(1,2)@b,b.sum(1,keepdims=True),u.swapaxes(1,2)@g,g.sum(1,keepdims=True)]
    return loss,[v.sum(0,keepdims=True) if p.shape[0]==1 else v for v,p in zip(raw,a)]

def train(dataset,mode,seed,w,epochs,patience,batch):
    (x,y),(v,vy)=dataset[:2]
    r=np.random.default_rng(seed+101);t,scale=targets(y);tv,_=targets(vy,scale)
    a=init(r,x.shape[-1],w,mode)
    m=[np.zeros_like(q) for q in a];s=[np.zeros_like(q) for q in a]
    best=float('inf');step=0;best_ep=0;ops=0;clock=time.monotonic()
    for ep in range(1,epochs+1):
        perm=r.permutation(x.shape[1])
        for j in range(0,len(perm),batch):
            ids=perm[j:j+batch];step+=1
            loss,g=gradients(x[:,ids],t[:,ids],a)
            if not np.isfinite(loss):raise FloatingPointError('nonfinite training loss')
            for i in range(4):
                m[i]*=.9;m[i]+=.1*g[i];s[i]*=.999;s[i]+=.001*g[i]**2
                a[i]-=.004*((m[i]/(1-.9**step))/(np.sqrt(s[i]/(1-.999**step))+1e-7)+.001*a[i])
        val=loss_grad(forward(v,a)[0],tv)[0]
        if not np.isfinite(val):raise FloatingPointError('nonfinite validation loss')
        # Matrix products only. X is fixed, hence no input-gradient multiply.
        dw=x.shape[-1]*w
        ops+=int(T*(x.shape[1]*(4*dw+12*w)+v.shape[1]*2*(dw+2*w)))
        if val<best-1e-5:
            best=val;keep=[z.copy() for z in a];best_ep=ep;best_ops=ops
        if ep-best_ep>=patience:break
    info=dict(epochs=ep,best_epoch=best_ep,train_ops=ops,ops_to_best=best_ops,
              train_seconds=time.monotonic()-clock,stored_params=sum(z.size for z in a))
    return keep,info

def shrink(a,rank,basis=None):
    # Orthogonal SVD truncation of task-head deviations with intercept.
    H=np.concatenate((a[2],a[3]),axis=1);M=H.reshape(T,-1)
    if rank==T-1:return a
    base=M.mean(0)
    if basis is None:basis=np.linalg.svd(M-base,full_matrices=False)[0]
    u=basis[:,:rank]
    truncated=(base+u@(u.T@(M-base))).reshape(H.shape)
    return a[:2]+[truncated[:,:-1],truncated[:,-1:]]

def function_basis(a,x):
    # Compare all task heads on the SAME reference inputs. The leading left
    # singular vectors minimise squared changes to the two raw predictions.
    inputs=x[:,:min(512,x.shape[1])].reshape(1,-1,x.shape[-1])
    F=forward(inputs,a)[0].reshape(T,-1).astype(float)
    F-=F.mean(0)
    return np.linalg.eigh(F@F.T)[1][:,::-1].astype('f')

def dense(a):
    return np.unique(a,return_inverse=True)[1].reshape(-1).astype(float)

def metric(y,pred):
    # Strict prediction order, ties scored as tied groups. Dense ranks for both
    # positive-only variables. AP equals sum(precision * delta recall).
    b=y>0;num=int(b.sum())
    if num==0:raise ValueError("no positives in an evaluation task")
    idx=np.argsort(-pred,kind='stable');hits=np.cumsum(b[idx])
    end=np.r_[np.flatnonzero(np.diff(pred[idx])!=0),len(idx)-1]
    ap=float(np.dot(hits[end]/(1+end),np.diff(np.r_[0,hits[end]]))/num)
    a=dense(y[b]);z=dense(pred[b]);a-=a.mean();z-=z.mean()
    rho=float(a@z/max(float(np.linalg.norm(a)*np.linalg.norm(z)),1e-14))
    return ap,rho

def quality(y,o,alpha):
    vals=[metric(y[t],alpha*o[t,:,0]+(1-alpha)*o[t,:,1]) for t in range(T)]
    return np.array(vals)

def aggregate(v):
    # Predeclared scalar proxy used ONLY on calibration to choose a setting.
    return float(.5*v[:,0].mean()+.25*(1+v[:,1].mean()))

def evaluate(data,models):
    (cal,cy),(test,ty)=data[2:]
    candidates=[0,1,2,4]
    basis=function_basis(models['multi'][0],data[0][0])
    ranks={r:shrink(models['multi'][0],r,basis) for r in candidates}
    # Use exactly one common fixed mixing weight for the primary contrast.
    # Validation-selected rank uses only calibration, never test.
    rank_eval={r:aggregate(quality(cy,forward(cal,a)[0],.5)) for r,a in ranks.items()}
    chosen=max(candidates,key=lambda r:rank_eval[r])
    rows=[]
    for mode in MODELS:
        parent='multi' if mode in ('rank1','function1','adaptive') else mode
        a,info=models[parent]
        rank={'rank1':1,'function1':1,'adaptive':chosen,'multi':4,'pooled':0,'local':-1}[mode]
        if mode=='rank1':a=shrink(a,1)
        if mode in ('function1','adaptive'):a=ranks[rank]
        co=forward(cal,a)[0];out=forward(test,a)[0]
        if not np.isfinite(out).all():raise FloatingPointError('nonfinite predictions')
        alphas=(0.,.25,.5,.75,1.)
        scores={w:aggregate(quality(cy,co,w)) for w in alphas}
        val_alpha=max(alphas,key=lambda w:scores[w])
        for rule,alpha in [('equal',.5),('validated',val_alpha),('presence',1.),('amount',0.)]:
            v=quality(ty,out,alpha)
            # Number of coefficients needed if storing the chosen low-rank
            # head as mean + two factors. Inference actually uses dense arrays.
            p=info['stored_params'];k=2*(a[0].shape[-1]+1)
            if mode in ('rank1','function1','adaptive'):
                p=p-T*k+min(T*k,k+rank*(T+k))
            row=dict(method=mode,rule=rule,rank=rank,alpha=alpha,ap=float(v[:,0].mean()),
                     rho=float(v[:,1].mean()),proxy=aggregate(v),worst_ap=float(v[:,0].min()),
                     worst_rho=float(v[:,1].min()),inference_params_proxy=p,**info)
            for t in range(T):
                row['ap'+str(t)]=float(v[t,0]);row['rho'+str(t)]=float(v[t,1])
            rows.append(row)
    return rows

NOTES="""PT005 | Sharing across five synthetic numerical tasks
A trial pairs methods on identical train, early-stop, calibration and test blocks.
The full design crosses 3 sample sizes per task with 4 conditions per seed.
Shared has equal heads. Mixed has a common component, a directional shift
and private deviations. Conflict changes the alignment of the two outputs.
Unrelated has independent task heads but still shares the generating basis.
Do not count conditions, sizes, tasks or prediction rules as independent seeds.

Primary analysis is mixed, n=2048, equal mixing, adaptive minus multi.
Read paired differences in AP and positive dense-rank correlation separately.
A tradeoff is not a joint win. Inspect both metrics and worst-task outcomes
on unrelated as a check on excessive sharing. SEM is across paired seeds.
Blank SEM means one seed. These summaries are exploratory, not a significance
test or an official competition score. All data are synthetic.

Pooled shares everything, local fits separate networks in one batched run,
and multi shares a hidden layer with unconstrained task heads.
Rank1 compresses multi in coefficient space. Function1 compresses it using
the top task eigenvector of centered outputs on training inputs. Adaptive
selects function rank 0,1,2 or 4 on separate calibration data at alpha=0.5.
Rank 4 leaves multi unchanged. A local rank of -1 means inapplicable.
All three compressed methods reuse multi. Do not sum their training costs.
Ops count dense matrix multiplies through best epoch or stopped training,
including early validation. One multiply-add counts as two. Elementwise
work, optimiser, projection, calibration and final scoring are excluded.
Inference parameter counts assume factorisation if smaller than dense.

Score is alpha times event logit plus (1-alpha) times predicted standardised
log amount. Equal uses alpha=0.5 in these raw units. Validated picks a
single alpha across tasks on calibration after rank selection. Presence and
amount isolate the outputs. Proxy = AP/2 + (1+rho)/4 is a selection heuristic.
AP groups tied predictions. Rho is Pearson correlation of dense ranks on
positive rows, with zero used for a constant vector. Metrics average tasks.
The final incomplete seed can contribute to completed cells only.
"""
def atomic(path,content):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(content,encoding='utf8')
    tmp.replace(path)

def tsv(rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()

def summarise(trials):
    groups=defaultdict(list)
    raw=[]
    for tr in trials:
        base={q['rule']:q for q in tr['rows'] if q['method']=='multi'}
        for q in tr['rows']:
            line={**tr['design'],**q}
            for key in ('ap','rho','worst_ap','worst_rho','proxy'):
                line['delta_'+key]=q[key]-base[q['rule']][key]
            raw.append(line)
            groups[tr['design']['condition'],tr['design']['n'],q['method'],q['rule']].append(line)
    summary=[]
    for (case,n,model,rule),rows in sorted(groups.items()):
        count=len(rows)
        out=dict(condition=case,n=n,method=model,rule=rule,seeds=count)
        for key in ('ap','rho','delta_ap','delta_rho','worst_ap','worst_rho',
                    'delta_worst_ap','delta_worst_rho','proxy','delta_proxy',
                    'rank','alpha','best_epoch','epochs','ops_to_best','train_ops',
                    'train_seconds','stored_params','inference_params_proxy'):
            v=np.array([row[key] for row in rows],dtype=float)
            out[key]=float(v.mean())
            if key.startswith('delta_'):
                out['sem_'+key]=float(v.std(ddof=1)/math.sqrt(count)) if count>1 else ''
        for r in (0,1,2,4):
            out['rank'+str(r)+'_count']=sum(row['rank']==r for row in rows)
        summary.append(out)
    return raw,summary

def report(out,trials):
    if not trials:
        print("No completed trials yet.")
        return
    raw,summary=summarise(trials)
    lines=['Adaptive minus multi | equal mixing | synthetic test sets',
           'condition     n/task   seeds    delta AP (SEM)    delta rho (SEM)']
    for s in summary:
        if s['method']!='adaptive' or s['rule']!='equal':continue
        def diff(k):
            sem=s['sem_delta_'+k]
            margin='  n/a ' if sem=='' else format(sem,'.4f')
            return f"{s['delta_'+k]:+.4f} ({margin})"
        lines.append(f"{s['condition']:12} {s['n']:7} {s['seeds']:7}    {diff('ap')}    {diff('rho')}")
    overview='\n'.join(lines)+'\n'
    for name,body in [('runs.tsv',tsv(raw)),('summary.tsv',tsv(summary)),
                      ('overview.txt',overview),('README.txt',NOTES)]:
        atomic(out/name,body)
    tmp=out/'morning.zip.tmp'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for fname in ('runs.tsv','summary.tsv','overview.txt','manifest.json','README.txt'):
            z.write(out/fname,fname)
        z.write(__file__,'night_share.py')
    tmp.replace(out/'morning.zip')
    return overview

def design(i,smoke):
    if smoke:
        return dict(index=i,seed=95001+i,condition='mixed',n=1024,width=32)
    cycle,j=divmod(i,12)
    # First four trials cover all conditions. Vary size order after each cycle.
    case=('mixed','shared','conflict','unrelated')[(j+cycle)%4]
    n=(2048,8192,16384)[(j//4+cycle)%3]
    return dict(index=i,seed=96001+cycle,condition=case,n=n,width=96)

def run_one(cfg,smoke):
    start=time.monotonic()
    data=generate(cfg['seed'],cfg['condition'],cfg['n'],64,smoke)
    models={m:train(data,m,cfg['seed'],cfg['width'],8 if smoke else 60,
                    3 if smoke else 8,256) for m in MODELS[:3]}
    rows=evaluate(data,models)
    return dict(design=cfg,rows=rows,seconds=time.monotonic()-start)

def main():
    import fcntl
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--hours',type=float,default=4.,help='fresh wall-time budget per launch')
    ap.add_argument('--out',type=Path,help='directory to create or resume')
    ap.add_argument('--smoke',action='store_true',help='one short check in a separate directory')
    ap.add_argument('--pairs',type=int,default=0,help='limit on additional paired trials')
    ap.add_argument('--report-only',action='store_true',help='rebuild archive from completed trials')
    args=ap.parse_args()
    if not math.isfinite(args.hours) or args.hours<=0 or args.pairs<0:
        ap.error('Hours must be positive and pairs nonnegative.')
    out=args.out or Path('night_share_smoke' if args.smoke else 'night_share_results')
    root=out/'trials'
    if args.report_only and not (out/'manifest.json').exists():ap.error('No experiment in this directory.')
    root.mkdir(parents=True,exist_ok=True)
    lock=(out/'.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:ap.error('Another run owns this output directory.')
    path=out/'manifest.json'
    meta=dict(version=VERSION,sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              smoke=args.smoke,numpy=np.__version__,python=platform.python_version(),
              system=platform.system(),machine=platform.machine(),threads=os.environ['OMP_NUM_THREADS'])
    if path.exists():
        old=json.loads(path.read_text())
        if args.report_only:meta['smoke']=old['smoke']
        if old!=meta and (not args.report_only or old['sha256']!=meta['sha256']):
            ap.error('Experiment or environment changed. Use --out with a new folder.')
    else:atomic(path,json.dumps(meta,indent=2))
    trials=[]
    for fn in sorted(root.glob('*.json')):
        trial=json.loads(fn.read_text())
        if trial['design']!=design(len(trials),meta['smoke']):ap.error('Trial gap or incompatible schedule.')
        trials.append(trial)
    if args.report_only:
        print(report(out,trials) or '')
        return
    signal.signal(signal.SIGINT,stop)
    signal.signal(signal.SIGTERM,stop)
    start=time.monotonic()
    budget=args.hours*3600
    limit=args.pairs or (1 if args.smoke else math.inf)
    new=0
    last=start
    print(f"NumPy CPU | {len(trials)} trials restored | {args.hours:g} h | Ctrl-C to finish the current trial",flush=True)
    try:
        while not STOP and new<limit and time.monotonic()-start<budget:
            i=len(trials)
            cfg=design(i,args.smoke)
            elapsed=time.monotonic()-start
            frac=elapsed/budget if limit==math.inf else max(elapsed/budget,new/limit)
            filled=int(min(1.,frac)*24)
            bar='#'*filled+'-'*(24-filled)
            left=datetime.timedelta(seconds=max(0,int(budget-elapsed)))
            print(f"\r[{bar}] {frac:6.1%}  budget left {left}  done {i}  {cfg['condition']:10} n={cfg['n']:5} seed={cfg['seed']}   ",
                  end='' if sys.stdout.isatty() else '\n',flush=True)
            trial=run_one(cfg,args.smoke)
            atomic(root/f'{i:08d}.json',json.dumps(trial,allow_nan=False))
            trials.append(trial)
            new+=1
            if new==1 or time.monotonic()-last>=300:
                report(out,trials)
                last=time.monotonic()
    except KeyboardInterrupt:
        print('\nInterrupted. Keeping all completed trials.')
    finally:
        print(f"\n{new} new paired trials | {len(trials)} total | {time.monotonic()-start:.1f}s this session")
        overview=report(out,trials)
        if overview:print(overview+'Send '+str((out/'morning.zip').resolve()))
        lock.close()

if __name__=='__main__':
    main()
