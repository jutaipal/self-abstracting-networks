#!/usr/bin/env python3
"""DREAM: training-only discovered PFMs, one stringency per motif or shared,
and exact 10%-TV per-column probability leash. CPU/GPU PyTorch.
Selection is by random held-out validation MSE, never the designed test.
"""
import argparse,copy,json,time,math
from pathlib import Path
import numpy as np
import torch as T
from torch import nn
from torch.nn import functional as F
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from scipy import sparse
from sklearn.preprocessing import StandardScaler

def report(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float)
    return {'r2_pearson':float(np.corrcoef(y,p)[0,1]**2),'r2_variance':float(1-np.mean((y-p)**2)/np.var(y)), 'mse':float(np.mean((y-p)**2)), 'spearman':float(spearmanr(y,p).statistic)}

def designed_report(y,p):
    # Different target units; the uncalibrated MSE and variance R² are meaningless here.
    r=report(y,p)
    return {k:r[k] for k in ("r2_pearson","spearman")}

def kmers(x,maxk,chunk=12000):
    parts=[]
    for i in range(0,len(x),chunk):
        z=x[i:i+chunk].astype(np.int32); ids=np.zeros_like(z,dtype=np.int32)
        cs=[]
        for k in range(1,maxk+1):
            if k==1:ids=z
            else:ids=ids[:,:-1]*4+z[:,k-1:]
            n,L=ids.shape
            mat=sparse.coo_matrix((np.ones(n*L,np.float32),(np.repeat(np.arange(n,dtype=np.int32),L),ids.ravel())),shape=(n,4**k)).tocsr()
            cs.append(mat)
        parts.append(sparse.hstack(cs,format='csr'))
    return sparse.vstack(parts,format='csr')

def baseline(x,y,xt,yt,ntrain,nval,maxk):
    X=kmers(x,maxk);Xt=kmers(xt,maxk);print('baseline matrix',maxk,X.shape,X.nnz,flush=True)
    tr=slice(0,ntrain);v=slice(ntrain,ntrain+nval);te=slice(ntrain+nval,None)
    # normalize columns on training only; regularization on validation only
    sc=StandardScaler(with_mean=False).fit(X[tr]);X=sc.transform(X);Xt=sc.transform(Xt)
    best=None
    for a in [10,100,1000] if maxk<=3 else [100,1000,10000]:
        m=Ridge(alpha=a,solver='lsqr',tol=1e-4,max_iter=150).fit(X[tr],y[tr])
        loss=np.mean((m.predict(X[v])-y[v])**2)
        print('ridge val',maxk,a,float(loss),flush=True)
        if best is None or loss<best[0]:best=(loss,a,m)
    loss,a,m=best;ans={'model':f'kmer_1_{maxk}','n_features':X.shape[1],'ridge_alpha':a,'validation_mse':float(loss),'random_test':report(y[te],m.predict(X[te])),'designed_test':designed_report(yt,m.predict(Xt))}
    print(json.dumps(ans),flush=True)
    return ans

def bank_tensor(pfms,device):
    w=max(map(len,pfms));p=np.full((len(pfms),w,4),.25,np.float32)
    for j,v in enumerate(pfms):p[j,:len(v)]=v
    return T.tensor(p,device=device),T.tensor(list(map(len,pfms)),device=device)

def conv_max(seq,logw,width,return_indices=False):
    # logw M x W x 4; pad right so each PWM can scan its own full legal range.
    B,L=seq.shape;w=logw.shape[1]
    two=T.cat([seq,3-seq.flip(1)],dim=0)
    one=F.one_hot(two.long(),4).permute(0,2,1).float()
    one=F.pad(one,(0,w-1))
    z=F.conv1d(one,logw.permute(0,2,1).contiguous())
    z=z.masked_fill(T.arange(L,device=seq.device)[None,None,:]>L-width[None,:,None],-T.inf)
    # max over both strand and position
    z=z.reshape(2,B,len(width),L).permute(1,2,0,3).reshape(B,len(width),2*L)
    if not return_indices:return z.amax(-1)
    return z.argmax(-1)

def scored(seq,p,width):
    """Exact argmax forward, differentiate only the chosen site (piecewise exact).
    This avoids storing the dense convolution activations during backpropagation."""
    logw=T.log(p*4)
    with T.no_grad():ids=conv_max(seq,logw.detach(),width,True)
    B,L=seq.shape;M,W,_=logw.shape;device=seq.device
    which=(ids>=L).long()
    pos=ids%L
    oriented=T.stack([seq,3-seq.flip(1)],dim=1)
    idx=(pos[:,:,None]+T.arange(W,device=device)[None,None,:]).clamp(max=L-1)
    base=oriented[T.arange(B,device=device)[:,None,None],which[:,:,None],idx].long()
    vals=logw[T.arange(M,device=device)[None,:,None],T.arange(W,device=device)[None,None,:],base]
    return vals.sum(-1)

def act(z):
    # same exponential activation as the original PFM-CNN (cap 5, floor 0).
    return T.expm1(z.clamp(0,5))

class PWMNet(nn.Module):
    def __init__(self,base,width,alpha_mode='motif',leash=0.,hidden=0,n_bg=4):
        super().__init__();self.register_buffer('base',base);self.register_buffer('width',width)
        self.alpha_mode=alpha_mode;self.leash=leash
        raw=math.log(math.expm1(1.))
        self.raw_alpha=nn.Parameter(T.full((1 if alpha_mode=='shared' else len(base),),raw,device=base.device),requires_grad=alpha_mode!='fixed')
        self.delta=nn.Parameter(T.zeros_like(base),requires_grad=leash>0)
        self.register_buffer('mask',(T.arange(base.shape[1],device=base.device)[None,:]<width[:,None])[:,:,None])
        self.fc=nn.Linear(len(base)+n_bg,1,device=base.device) if not hidden else nn.Sequential(nn.Linear(len(base)+n_bg,hidden,device=base.device),nn.GELU(),nn.Linear(hidden,1,device=base.device))
        self.register_buffer('mean',T.zeros(len(base)+n_bg,device=base.device));self.register_buffer('std',T.ones_like(self.mean))
    def alpha(self):
        return F.softplus(self.raw_alpha).clamp(.05,5).expand(len(self.base))
    def alpha_p(self):
        return (T.log(self.base)*self.alpha()[:,None,None]).softmax(-1)
    def p(self):
        p=self.alpha_p()
        if not self.leash:return p
        q=(T.log(p)+self.delta*self.mask).softmax(-1)
        d=(q-p)*self.mask
        tv=d.abs().sum(-1,keepdim=True)*.5
        scale=(self.leash/tv.clamp_min(1e-8)).clamp(max=1)
        return p+d*scale
    def raw_features(self,score,mono):
        if self.leash:raise ValueError('leash requires sequence')
        # For p_alpha, max over sites is preserved by positive alpha.
        # S_alpha = alpha*S + (1-alpha)*W*log(4) - sum log(sum p^alpha)
        a=self.alpha()
        c=(1-a)*self.base.shape[1]*math.log(4)-T.logsumexp(T.log(self.base)*a[:,None,None],-1).sum(-1)
        return T.cat([act(score*a+c),mono],-1)
    def forward(self,score,mono,seq=None):
        if self.leash:
            p=self.p()
            if self.training:
                z=scored(seq,p,self.width)
            else:z=conv_max(seq,T.log(p*4),self.width)
            v=T.cat([act(z),mono],-1)
        else:v=self.raw_features(score,mono)
        return self.fc((v-self.mean)/self.std).squeeze(-1)

def fixed_cache(x,base,width,device,batch):
    out=[];mono=[]
    with T.no_grad():
        for i in range(0,len(x),batch):
            z=T.as_tensor(x[i:i+batch],device=device)
            out.append(conv_max(z,T.log(base*4),width).cpu())
            mono.append(T.stack([(z==j).sum(-1) for j in range(4)],-1).float().cpu())
    return T.cat(out),T.cat(mono)

def experiment(a):
    T.manual_seed(a.seed);T.set_num_threads(a.threads)
    device=T.device(a.device)
    data=np.load(a.data);x=data['x'];y=data['y'];xt=data['xt'];yt=data['yt']
    ntr=a.ntrain; nv=a.nval
    assert ntr+nv<len(y)
    results=[]; out=Path(a.out)
    def save():out.write_text(json.dumps({'ntrain':ntr,'nvalidation':nv,'ntest':len(y)-ntr-nv,'ndesigned':len(yt),'results':results},indent=2)+'\n')
    if a.baseline:
        for k in a.baseline:
            results.append(baseline(x,y,xt,yt,ntr,nv,k));save()
        if a.baseline_only:return
    bank=json.loads(Path(a.bank).read_text());pfms=bank['pfms']
    base,width=bank_tensor(pfms,device);print('bank',len(width),'maxwidth',base.shape[1],flush=True)
    tick=time.monotonic()
    if a.init_checkpoint and a.modes and all('leash' in v for v in a.modes):
        score=T.zeros(len(x),len(width));st=T.zeros(len(xt),len(width));mono=T.from_numpy(np.column_stack([(x==j).sum(1) for j in range(4)]).astype(np.float32));mt=T.from_numpy(np.column_stack([(xt==j).sum(1) for j in range(4)]).astype(np.float32))
    else:
        score,mono=fixed_cache(x,base,width,device,a.batch);st,mt=fixed_cache(xt,base,width,device,a.batch)
    print('cached',round(time.monotonic()-tick,2),flush=True)
    if a.background_k>1:
        mono=T.from_numpy(kmers(x,a.background_k).toarray());mt=T.from_numpy(kmers(xt,a.background_k).toarray())
    ym=float(y[:ntr].mean()); ys=float(y[:ntr].std());yn=T.tensor((y-ym)/ys)
    xT=T.from_numpy(x);xtT=T.from_numpy(xt);val=np.arange(ntr,ntr+nv);te=np.arange(ntr+nv,len(y));des=np.arange(len(yt))
    def predict(m,indices,s=score,mo=mono,xx=xT):
        m.eval();p=[]
        with T.no_grad():
            for i in range(0,len(indices),a.batch):
                ix=indices[i:i+a.batch]
                z=m(s[ix].to(device),mo[ix].to(device),xx[ix].to(device) if m.leash else None)
                p.append(z.cpu().numpy())
        return np.concatenate(p)*ys+ym
    beststates={}
    if a.init_checkpoint:
        init=T.load(a.init_checkpoint,map_location=device,weights_only=True)
        assert init['pfms']==pfms and init['name']=='per_motif_alpha'
        beststates['per_motif_alpha']=init['state_dict']
    modes=[('fixed','fixed',0.,0),('shared_alpha','shared',0.,0),('per_motif_alpha','motif',0.,0),('per_motif_alpha_leash','motif',.1,0)]
    if a.hidden:modes.append(('per_motif_alpha_leash_hidden','motif',.1,a.hidden))
    if a.modes:modes=[m for m in modes if m[0] in a.modes]
    for name,mode,leash,hidden in modes:
        t=time.monotonic();T.manual_seed(a.seed);m=PWMNet(base,width,mode,leash,hidden,mono.shape[1])
        with T.no_grad():
            q=m.raw_features(score[:min(30000,ntr)].to(device),mono[:min(30000,ntr)].to(device)) if not leash else T.cat([act(score[:min(30000,ntr)]).to(device),mono[:min(30000,ntr)].to(device)],-1)
            m.mean.copy_(q.mean(0));m.std.copy_(q.std(0).clamp_min(.1))
        if leash and not hidden and 'per_motif_alpha' in beststates:
            m.load_state_dict(beststates['per_motif_alpha'])
        best=(float('inf'),None,-1);ep=a.leash_epochs if leash else a.epochs
        opt=T.optim.Adam([p for p in m.parameters() if p.requires_grad],lr=a.leash_lr if leash else a.lr)
        rng=np.random.default_rng(a.seed)
        # full training set per epoch; select checkpoint by validation only
        for e in range(ep+1):
            if e:
                m.train()
                for ix in np.array_split(rng.permutation(ntr),math.ceil(ntr/a.batch)):
                    pred=m(score[ix].to(device),mono[ix].to(device),xT[ix].to(device) if leash else None)
                    loss=((pred-yn[ix].to(device))**2).mean();opt.zero_grad();loss.backward();opt.step()
            vp=predict(m,val);vl=float(np.mean((vp-y[val])**2))
            if vl<best[0]:best=(vl,copy.deepcopy(m.state_dict()),e)
            print(name,'epoch',e,'val',round(vl,5),'seconds',round(time.monotonic()-t,1),flush=True)
        m.load_state_dict(best[1]);beststates[name]=best[1]
        pt=predict(m,te);pd=predict(m,des,st,mt,xtT)
        with T.no_grad():
            delta=.5*(m.p()-m.alpha_p()).abs().sum(-1)
            max_tv=float(delta.max());mean_tv=float(delta[m.mask[:,:,0]].mean())
            assert max_tv<=leash+1e-5
        r={'model':name,'n_motifs':len(width),'background_k':a.background_k,'trainable_parameters':sum(p.numel() for p in m.parameters() if p.requires_grad),'validation_mse':best[0],'best_epoch':best[2],'random_test':report(y[te],pt),'designed_test':designed_report(yt,pd),'alpha':m.alpha().detach().cpu().numpy().tolist(),'max_column_tv':max_tv,'mean_column_tv':mean_tv,'seconds':time.monotonic()-t}
        results.append(r);print(json.dumps(r),flush=True);save()
        T.save({'state_dict':m.state_dict(),'motifs':bank['motifs'],'pfms':pfms,'target_mean':ym,'target_std':ys,'name':name},str(out.with_suffix(''))+'_'+name+'.pt')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data');p.add_argument('--bank',required=True);p.add_argument('--out',required=True);p.add_argument('--ntrain',type=int,default=300000);p.add_argument('--nval',type=int,default=20000);p.add_argument('--threads',type=int,default=6);p.add_argument('--batch',type=int,default=1024);p.add_argument('--device',default='cpu');p.add_argument('--seed',type=int,default=1729);p.add_argument('--epochs',type=int,default=8);p.add_argument('--leash-epochs',type=int,default=3);p.add_argument('--lr',type=float,default=.006);p.add_argument('--leash-lr',type=float,default=.001);p.add_argument('--hidden',type=int,default=0);p.add_argument('--init-checkpoint');p.add_argument('--background-k',type=int,default=1);p.add_argument('--baseline',type=int,nargs='*');p.add_argument('--baseline-only',action='store_true');p.add_argument('--modes',nargs='*');a=p.parse_args();experiment(a)
