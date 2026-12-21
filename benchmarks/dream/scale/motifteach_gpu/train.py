"""Matched DREAM CNN teaching experiment for one RTX 3060 (or CPU smoke).
Training, calibration and scoring are separate. All variants share warm weights
and the same minibatches. Checkpoints are atomically updated every epoch.
"""
import argparse,json,hashlib,math,os,sys,time,copy
from pathlib import Path
# CUDA deterministic GEMM requires this before context initialization.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from teacher import Teacher,encode,attribution,selftest

K=64; W=17
ARMS=('task','original','full','split','split_seq','loo_seq')

class CNN(nn.Module):
    """The exact RC tied motif layer plus a nonlinear interaction branch.
    Channel contributions are additive; the interaction branch is separate.
    No batch norm, dropout, or cross-row operations in forward.
    """
    def __init__(self,bank=None,deep=True):
        super().__init__();self.deep=deep
        self.filters=nn.Parameter(torch.empty(K,4,W));nn.init.kaiming_uniform_(self.filters,a=math.sqrt(5))
        if bank is not None:
            with torch.no_grad():self.filters[:len(bank)//2].copy_(bank[:len(bank)//2]*.1)
        self.bias=nn.Parameter(torch.zeros(K));self.readout=nn.Parameter(torch.empty(K,2,2,4))
        nn.init.normal_(self.readout,std=.015);self.intercept=nn.Parameter(torch.zeros(()))
        if deep:
            self.mix=nn.Sequential(nn.Conv1d(2*K,64,5,padding=2),nn.SiLU(),nn.Conv1d(64,64,3,padding=1),nn.SiLU())
            self.mixout=nn.Linear(64*4,1,bias=False);nn.init.normal_(self.mixout.weight,std=.005)
    def forward(self,x,contrib=False):
        w=torch.cat((self.filters,self.filters.flip((1,2))),0)
        h=F.softplus(F.conv1d(x,w,self.bias.repeat(2),padding=W//2))-math.log(2)
        g=h.reshape(len(x),2,K,4,20).transpose(1,2)
        p=torch.stack((g.mean(-1),(torch.logsumexp(3*g,dim=-1)-math.log(20))/3),dim=3)
        c=(p*self.readout).sum((2,3,4));y=c.sum(1)+self.intercept
        if self.deep:
            v=self.mix(h).reshape(len(x),64,4,20).mean(-1).reshape(len(x),-1)
            d=self.mixout(v).squeeze(1);y=y+d
            c=torch.cat((c,d[:,None]),1)
        return (y,c) if contrib else y

def atomic_save(x,f):
    tmp=f.with_suffix(f.suffix+'.tmp');torch.save(x,tmp);os.replace(tmp,f)
def atomic_json(x,f):
    t=f.with_suffix(f.suffix+'.tmp');t.write_text(json.dumps(x,indent=2)+'\n');os.replace(t,f)
def journal(path,row):
    with open(path,'a') as f:f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())

def seed_all(seed):
    torch.manual_seed(seed);np.random.seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def canon(x):
    b=x.tobytes();rc=(3-x[::-1]).tobytes();return min(b,rc)

def split_data(x,a):
    rng=np.random.default_rng(20261222)
    i=rng.permutation(300000)
    off=3*a.cal_n;assert a.ntrain+off<=300000
    tr=i[off:off+a.ntrain];bg=i[:a.cal_n];ca=i[a.cal_n:2*a.cal_n];au=i[2*a.cal_n:off]
    val=np.arange(300000,300000+a.nval)
    assert len(np.unique(np.r_[tr,bg,ca,au,val]))==len(tr)+len(bg)+len(ca)+len(au)+len(val)
    # Exact + reverse complement disjointness within and between task/calibration/validation.
    keys={canon(x[j]) for j in np.r_[tr,bg,ca,au,val]}
    if len(keys)!=len(tr)+len(bg)+len(ca)+len(au)+len(val):raise RuntimeError("duplicate/RC leakage in fit inputs")
    return tr,bg,ca,au,val

def catalog(parent,device,decoy_seed=0):
    sys.path.insert(0,str(parent.resolve()))
    import motifteach as mt
    f=parent/'dream_residual_leashed_model.json';raw=f.read_bytes()
    if hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\x00'+raw).hexdigest()!='a2c0f97f00baefac7d63aa823ef18f21f47ab488':raise RuntimeError('catalogue hash mismatch')
    c=json.loads(raw)
    pfms=[np.array(p).T for p in c['pfm_effective']]
    if len(pfms)!=50 or max(p.shape[1] for p in pfms)>17:raise ValueError('unexpected catalogue')
    bank=torch.tensor(mt.pwm_filters(pfms,width=W,strands=2,scale=1.),device=device)
    sig=torch.tensor(np.tile([m['sign'] for m in c['motifs']],2),device=device,dtype=torch.float32)
    assert len(bank)==100
    teacher_bank=bank
    if decoy_seed:
        rng=np.random.default_rng(decoy_seed);q=[p[:,rng.permutation(p.shape[1])] for p in pfms]
        teacher_bank=torch.tensor(mt.pwm_filters(q,width=W,strands=2,scale=1.),device=device)
    return mt,bank,sig,teacher_bank

def eval_val(model,x,y,batch=512):
    model.eval();s=0.;n=0;pp=[]
    with torch.no_grad():
        for xi,yi in zip(x.split(batch),y.split(batch)):
            p=model(encode(xi));s+=float((p-yi).square().sum());n+=len(xi);pp.append(p.cpu().numpy())
    pred=np.concatenate(pp);yt=y.cpu().numpy();cc=float(np.corrcoef(pred,yt)[0,1])
    if not np.isfinite(cc):cc=0.
    return s/n,cc**2

def fit_phase(args,seed,arm,model,teacher,mt,tr,y,vx,vy,bg,cal,audit,root,warm,mu,sd):
    path=root/f'seed_{seed}'/arm;path.mkdir(parents=True,exist_ok=True)
    latest=path/'last.pt';bestfile=path/'best.pt'
    N=args.warm_epochs if warm else args.fine_epochs
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr if warm else args.fine_lr,weight_decay=args.wd)
    start=0;best=float('inf');cumulative=0.;steps=0
    if latest.exists():
        if not args.resume:raise FileExistsError(f'{latest}; use --resume or a new --out')
        q=torch.load(latest,map_location=tr.device,weights_only=True);model.load_state_dict(q['model']);opt.load_state_dict(q['optimizer'])
        start=int(q['epoch']);best=float(q['best']);cumulative=float(q['cumulative_seconds']);steps=int(q['steps'])
    if start>N:raise RuntimeError('checkpoint beyond requested epochs')
    if start==N:
        if not latest.exists():raise RuntimeError('missing completed checkpoint')
        print(seed,arm,'already complete',flush=True);return latest
    if not warm and start==0:
        # Epoch zero is eligible on every fine-tune branch, not only control.
        val0,r20=eval_val(model,vx,vy,args.eval_batch);best=val0
        atomic_save(dict(model=model.state_dict(),epoch=0,val_mse=val0,mu=mu,sd=sd,arm=arm,seed=seed,deep=not args.shallow),bestfile)
        journal(path/'epochs.jsonl',dict(seed=seed,arm=arm,epoch=0,val_mse=val0,val_r2=r20,steps=steps,cumulative_seconds=0.))
    for ep in range(start,N):
        st=time.monotonic()
        if tr.device.type=='cuda':torch.cuda.reset_peak_memory_stats(tr.device)
        # Model-specific gate calibration, repeated on TRAINING-ONLY data.
        thresholds={};audit_result={}
        if arm in ('full','split','split_seq','loo_seq'):
            teacher.fit_conditional(model,bg,args.cal_batch)
            thresholds=teacher.calibrate(model,cal,seed+10000+ep,args.cal_batch)
            audit_result=teacher.audit(model,audit,seed+20000+ep,args.cal_batch)
            atomic_save(dict(mean=teacher.mean.cpu(),sd=teacher.sd.cpu(),thresholds=thresholds,cut=[v.cpu() for v in teacher.cut],
                scale=[v.cpu() for v in teacher.scale],loo_mean=teacher.loo_mean.cpu(),loo_sd=teacher.loo_sd.cpu(),loo_valid=teacher.loo_valid.cpu(),masks=[v.cpu() for v in teacher.masks],valid=teacher.valid.cpu(),
                epoch=ep+1,seed=seed,arm=arm),path/f'gate_{ep+1:03d}.pt')
        model.train();rng=np.random.default_rng(seed+(0 if warm else 100000)+ep)
        order=torch.as_tensor(rng.permutation(len(tr)),device=tr.device)
        task_sum=teach_sum=hits=eligible=teach_rows=0.;n=0
        nb=(len(tr)+args.batch-1)//args.batch
        for j,ix in enumerate(order.split(args.batch)):
            xb=encode(tr[ix]);yb=y[ix]
            opt.zero_grad(set_to_none=True);p=model(xb);task=F.mse_loss(p,yb);loss=task
            tl=task.detach()*0.
            if arm in ('original','full','split','split_seq','loo_seq'):
                nteach=min(args.teach_n,len(xb));u=xb[:nteach].detach().requires_grad_(True);z=model(u)
                gr,=torch.autograd.grad(z.sum(),u,create_graph=True)
                att=(gr*u).sum(1)
                if arm=='original':
                    tl,h=mt.pwm_profile_loss(u,att,teacher.bank,thr=.6,return_hits=True)
                    hcount=int(h.sum());rcount=int(h.any(1).sum())
                else:tl,hcount,rcount=teacher.loss(u,att,arm)
                # Same lambda and per-batch sampling in all teaching variants.
                rate=args.lam*min(1.,(ep*nb+j+1)/nb)
                loss=loss+rate*tl
                teach_rows+=nteach;hits+=hcount;eligible+=rcount
            if not torch.isfinite(loss):raise RuntimeError(f'nonfinite loss seed={seed} arm={arm} epoch={ep} batch={j}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
            opt.step();steps+=1;n+=len(ix);task_sum+=float(task.detach())*len(ix);teach_sum+=float(tl.detach())
            if j==0 or (j+1)%args.progress_every==0 or j+1==nb:
                t=time.monotonic()-st;eta=t/(j+1)*(nb-j-1)
                print(f'{seed} {arm:9s} epoch {ep+1}/{N} batch {j+1}/{nb} task={task_sum/n:.4f} teach={teach_sum/(j+1):.4f} teacher_hits={int(hits)} ETA_epoch={eta:.0f}s',flush=True)
        vm,vr=eval_val(model,vx,vy,args.eval_batch)
        if not np.isfinite(vm):raise RuntimeError('nonfinite validation')
        elapsed=time.monotonic()-st;cumulative+=elapsed
        row=dict(seed=seed,arm=arm,epoch=ep+1,task_mse=task_sum/n,teacher_loss=teach_sum/nb,hits=int(hits),
                 teaching_sequences=int(teach_rows),hit_sequence_fraction=eligible/max(teach_rows,1.),
                 val_mse=vm,val_r2=vr,seconds=elapsed,cumulative_seconds=cumulative,steps=steps,
                 task_examples=(ep+1)*len(tr),teacher_examples=teach_rows,peak_gpu_bytes=(torch.cuda.max_memory_allocated(tr.device) if tr.device.type=='cuda' else 0),gate_thresholds=thresholds,train_pool_gate_audit=audit_result)
        if vm<best:
            best=vm
            atomic_save(dict(model=model.state_dict(),epoch=ep+1,val_mse=vm,mu=mu,sd=sd,arm=arm,seed=seed,deep=not args.shallow),bestfile)
        atomic_save(dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=ep+1,best=best,
            cumulative_seconds=cumulative,steps=steps,mu=mu,sd=sd,arm=arm,seed=seed,deep=not args.shallow),latest)
        journal(path/'epochs.jsonl',row);print(json.dumps(row,allow_nan=False),flush=True)
    return latest

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--parent',type=Path,default=Path(__file__).resolve().parent.parent/'motifteach_pilot')
    p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    p.add_argument('--ntrain',type=int,default=20000);p.add_argument('--nval',type=int,default=5000)
    p.add_argument('--cal-n',type=int,default=512);p.add_argument('--batch',type=int,default=128)
    p.add_argument('--teach-n',type=int,default=16);p.add_argument('--cal-batch',type=int,default=32)
    p.add_argument('--eval-batch',type=int,default=512);p.add_argument('--warm-epochs',type=int,default=3)
    p.add_argument('--fine-epochs',type=int,default=3);p.add_argument('--seeds',default='1729')
    p.add_argument('--arms',default=','.join(ARMS));p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--fine-lr',type=float,default=.001);p.add_argument('--wd',type=float,default=1e-4)
    p.add_argument('--lam',type=float,default=.2);p.add_argument('--q',type=float,default=.99);p.add_argument('--alpha',type=float,default=.05)
    p.add_argument('--progress-every',type=int,default=20);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--shallow',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--permute-labels',action='store_true',help='independent train and validation label permutations; separate warm fit')
    p.add_argument('--teacher-decoy-seed',type=int,default=0,help='shuffle teacher PWM columns, not CNN initialization')
    args=p.parse_args();args.parent=args.parent.resolve();args.out=args.out.resolve()
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable in current PyTorch; activate your working GPU environment')
    if not (0<args.nval<=20000 and args.cal_n>=64 and 1<=args.teach_n<=args.batch and args.ntrain>=128 and args.warm_epochs>=1 and args.fine_epochs>=1 and 0<args.q<1 and 0<args.alpha<1):
        raise ValueError('invalid size/threshold/epoch configuration')
    seeds=[int(v) for v in args.seeds.split(',')];arms=args.arms.split(',')
    if len(set(seeds))!=len(seeds) or len(set(arms))!=len(arms) or set(arms)-set(ARMS) or 'task' not in arms:raise ValueError('unique seeds and arms including task required')
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    device=torch.device(args.device);selftest()
    with np.load(args.parent/'scaled.npz') as d:xx=d['x'];yy=d['y']
    if xx.shape!=(340000,80) or len(yy)!=340000:raise ValueError('unexpected original DREAM split')
    expected=json.loads(Path(__file__).with_name('expected_arrays.json').read_text())
    if sha(xx)!=expected['x'] or sha(yy[:320000])!=expected['trainval_y']:raise RuntimeError('original train/validation array hashes differ from pinned DREAM data')
    tr,bg,cal,audit,val=split_data(xx,args)
    manifest=dict(vars(args));manifest['parent']=str(args.parent);manifest['out']=str(args.out);manifest.pop('resume')
    manifest.update(torch_version=str(torch.__version__),device_name=torch.cuda.get_device_name() if args.device=='cuda' else 'CPU',
        data_hash=sha(xx),target_hash=sha(yy[:320000]),train_code_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),teacher_code_sha=hashlib.sha256(Path(__file__).with_name('teacher.py').read_bytes()).hexdigest(),train_ids_hash=sha(tr.astype('<i8')),bg_ids_hash=sha(bg.astype('<i8')),
        calibration_ids_hash=sha(cal.astype('<i8')),audit_ids_hash=sha(audit.astype('<i8')),val_ids_hash=sha(val.astype('<i8')))
    args.out.mkdir(parents=True,exist_ok=True);mf=args.out/'manifest.json'
    if mf.exists():
        if not args.resume or json.loads(mf.read_text())!=manifest:raise RuntimeError('existing run manifest differs; use identical arguments with --resume or new --out')
    else:atomic_json(manifest,mf);np.savez(args.out/'split_ids.npz',train=tr,bg=bg,cal=cal,audit=audit,val=val)
    def xt(i):return torch.as_tensor(xx[i].copy(),device=device)
    mu=float(yy[tr].mean());sd=float(yy[tr].std())
    X,V,B,C,A=map(xt,(tr,val,bg,cal,audit))
    ty=yy[tr].copy();vy0=yy[val].copy()
    if args.permute_labels:
        ty=np.random.default_rng(20261223).permutation(ty);vy0=np.random.default_rng(20261224).permutation(vy0)
    y=torch.tensor((ty-mu)/sd,device=device);vy=torch.tensor((vy0-mu)/sd,device=device)
    mt,bank,sign,teacher_bank=catalog(args.parent,device,args.teacher_decoy_seed);teacher=Teacher(teacher_bank,sign,args.q,args.alpha)
    teacher.fit_sequence(B,args.cal_batch);teacher.fit_sequence_null(C,20261225,args.cal_batch);teacher.fit_loo(B,C,20261226,args.cal_batch)
    print(f'Device {manifest["device_name"]}; {len(X)} task, {len(B)} background/calibration/audit each; {int(teacher.valid.sum())}/100 split-capable orientations; {args.nval} validation',flush=True)
    for seed in seeds:
        seed_all(seed);model=CNN(bank,not args.shallow).to(device)
        w=fit_phase(args,seed,'warm',model,teacher,mt,X,y,V,vy,B,C,A,args.out,True,mu,sd)
        warm_state=torch.load(w,map_location=device,weights_only=True)['model']
        for arm in arms:
            seed_all(seed+9);m=CNN(None,not args.shallow).to(device);m.load_state_dict(warm_state)
            fit_phase(args,seed,arm,m,teacher,mt,X,y,V,vy,B,C,A,args.out,False,mu,sd)
    atomic_json({'complete':True,'seeds':seeds,'arms':arms},args.out/'training_complete.json')
    print('TRAINING COMPLETE; run score.py separately',flush=True)
if __name__=='__main__':main()
