#!/usr/bin/env python3
"""Position relative to theoretical scaffold TSS, orientation, and occupancy.
Frozen fitted PFM bank; regularized linear readouts; optional free residual
convolutional filters. Same 300k/20k/20k split as preceding experiments.
"""
import argparse,copy,json,math,time
from pathlib import Path
import numpy as np
import torch as T
from torch import nn
from torch.nn import functional as F
from scipy.linalg import solve
from dream_scale import bank_tensor,act,kmers,report,designed_report
from dream_leaderboard import load_official,score
# GEO GSE254493 states proximal scaffold sequence to theoretical TSS is 89 nt.
PROXIMAL='GGTTACGGCTGTTTCTTAATTAAAAAAAGATAGAAAACATTAGGAGTGTAACACAAGACTTTCGGATCCTGAGCAGGCAAGATAAACGA'
assert len(PROXIMAL)==89
OFFSET=80+len(PROXIMAL)
KNOTS=np.linspace(0,79,5)
def hats(width,L=80,device='cpu'):
    """Position bases are triangular hats over motif centre in the original orientation.
    For valid starts these sum to one; invalid starts receive zero."""
    start=T.arange(L,device=device)[None,:];valid=start<=L-width[:,None]
    center=start+(width[:,None]-1)/2
    knots=T.tensor(np.linspace(0,L-1,5),dtype=T.float32,device=device)
    h=(1-(center[:,:,None]-knots).abs()/(knots[1]-knots[0])).clamp(0,1)*valid[:,:,None]
    return h,valid
def orientation_maps(seq,logw,width):
    B,L=seq.shape;W=logw.shape[1]
    two=T.cat([seq,3-seq.flip(1)],0)
    one=F.one_hot(two.long(),4).permute(0,2,1).float()
    z=F.conv1d(F.pad(one,(0,W-1)),logw.permute(0,2,1).contiguous())
    f,r=z[:B],z[B:]
    # Reverse-complement window start i_rc maps to original start L-width-i_rc.
    ix=L-width[:,None]-T.arange(L,device=seq.device)[None,:]
    r=r.gather(2,ix.clamp(min=0)[None].expand(B,-1,-1))
    valid=ix>=0
    f=f.masked_fill(~valid[None],-T.inf);r=r.masked_fill(~valid[None],-T.inf)
    return f,r

def feature_parts(seq,logw,width,h,valid):
    f,r=orientation_maps(seq,logw,width);f=act(f);r=act(r)
    g=T.maximum(f.amax(-1),r.amax(-1))
    s=T.cat([f.sum(-1),r.sum(-1)],-1)
    sums=T.cat([T.einsum('bml,mlk->bmk',a,h).flatten(1) for a in (f,r)],1)
    mx=T.cat([T.stack([(a*h[:,:,j]).amax(-1) for j in range(h.shape[-1])],dim=-1).flatten(1) for a in (f,r)],1)
    return g,s,sums,mx

def get_features(x,model,cache,threads,batch=2048):
    """Cache in a memory-mapped array: 84 short k-mers + shared global max
    + 2 strand sums + 2 strand x 5 smooth sums + 2 strand x 5 smooth maxima."""
    p,w=bank_tensor(model['pfm_effective'],'cpu');logw=T.log(p*4);h,valid=hats(w)
    m=len(w);D=84+23*m
    out=np.lib.format.open_memmap(cache,mode='w+',dtype='float32',shape=(len(x),D))
    tick=time.monotonic()
    with T.no_grad():
        for i in range(0,len(x),batch):
            z=x[i:i+batch];b=kmers(z,3).toarray()
            features=feature_parts(T.from_numpy(z),logw,w,h,valid)
            out[i:i+len(z)]=np.concatenate([b]+[v.numpy() for v in features],axis=1)
            if i//batch%50==0:print('cache',i,len(x),round(time.monotonic()-tick,1),flush=True)
    out.flush();print('feature cache completed',out.shape,time.monotonic()-tick,flush=True)
    return out

def sufficient_stats(X,y,ntrain,block=8192):
    D=X.shape[1];mu=np.zeros(D,np.float64);sq=mu.copy();yy=float(y[:ntrain].mean())
    for a in range(0,ntrain,block):
        z=X[a:min(a+block,ntrain)]
        mu+=z.sum(0,dtype=np.float64);sq+=(z.astype(np.float64)**2).sum(0)
    mu/=ntrain;sd=np.sqrt(np.maximum(sq/ntrain-mu*mu,1e-8))
    A=np.zeros((D,D),np.float64);b=np.zeros(D,np.float64);tick=time.monotonic()
    for a in range(0,ntrain,block):
        z=(X[a:min(a+block,ntrain)]-mu.astype(np.float32))/sd.astype(np.float32)
        A+=z.T@z;b+=z.T@(y[a:min(a+block,ntrain)]-yy)
    print('normal equations done',round(time.monotonic()-tick,1),flush=True)
    return A,b,mu,sd,yy

def predict_linear(X,w,mu,sd,ym,ids,chunk=12000):
    if not isinstance(ids,np.ndarray):ids=np.asarray(ids)
    coeff=w/sd;intercept=ym-mu@coeff
    return np.concatenate([X[ids[i:i+chunk]]@coeff+intercept for i in range(0,len(ids),chunk)])

def fit_variants(X,y,A,b,mu,sd,ym,ntr,nval,M):
    # Active position and multiplicity differ only via the readout.
    groups={'global_max':np.arange(84+M),
            'global_max_strand_sum':np.arange(84+3*M),
            'positional_max':np.r_[0:84+M,84+13*M:84+23*M],
            'positional_sum':np.r_[0:84+M,84+3*M:84+13*M],
            'positional_both':np.r_[0:84+M,84+3*M:84+23*M]}
    models={};v=np.arange(ntr,ntr+nval)
    for name,idx in groups.items():
        a=A[np.ix_(idx,idx)];bb=b[idx];best=None
        for penalty in (1.,10.,100.,1000.,10000.):
            w=solve(a+penalty*np.eye(len(idx)),bb,assume_a='pos')
            full=np.zeros(len(b));full[idx]=w
            p=predict_linear(X,full,mu,sd,ym,v)
            loss=float(np.mean((p-y[v])**2))
            if best is None or loss<best[0]:best=loss,penalty,full
        models[name]=best;print('ridge',name,'features',len(idx),'val',best[0],'alpha',best[1],flush=True)
    return models

class FreeResidual(nn.Module):
    """Trainable convolutions only; fixed readout prediction is an external offset.
    One filter has shared RC weights but independent positional readout by orientation.
    Five smooth position knots, ReLU activation, weighted site sums + local maxima.
    """
    def __init__(self,nfree=24,width=11):
        super().__init__();self.nfree=nfree;self.width=width
        self.conv=nn.Conv1d(4,nfree,width)
        self.fc=nn.Linear(20*nfree,1)
        nn.init.zeros_(self.fc.weight);nn.init.zeros_(self.fc.bias)
        w=T.full((nfree,),width);h,_=hats(w)
        self.register_buffer('h',h[0,:80-width+1,:])
    def forward(self,x):
        B,L=x.shape
        one=F.one_hot(T.cat([x,3-x.flip(1)],0).long(),4).permute(0,2,1).float()
        z=F.relu(self.conv(one))
        f,r=z[:B],z[B:].flip(-1)
        fs=[]
        for a in (f,r):
            # scale weighted sum by each hat's mass, keeping all activations (not just top site)
            sums=a@self.h/self.h.sum(0).clamp_min(1)
            mx=T.stack([(a*self.h[:,j]).amax(-1) for j in range(self.h.shape[-1])],-1)
            fs.extend([sums.flatten(1),mx.flatten(1)])
        return self.fc(T.cat(fs,-1)).squeeze(-1)

def free_train(x,y,base,ntr,nval,epochs,batch,threads,nfree,width,seed,lr):
    T.manual_seed(seed);rng=np.random.default_rng(seed);torch_x=T.from_numpy(x)
    offset=T.tensor(base.astype(np.float32));Y=T.tensor(y.astype(np.float32))
    model=FreeResidual(nfree,width);opt=T.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    val=np.arange(ntr,ntr+nval);t=time.monotonic();best=(float('inf'),None,-1);hist=[]
    def pred(ids):
        model.eval()
        with T.no_grad():
            return np.concatenate([(offset[ix]+model(torch_x[ix])).numpy() for ix in np.array_split(ids,math.ceil(len(ids)/batch))])
    for e in range(epochs+1):
        if e:
            model.train()
            for ix in np.array_split(rng.permutation(ntr),math.ceil(ntr/batch)):
                # Fixed bank/readout remain frozen; learned filter branch fits residual expression.
                loss=((offset[ix]+model(torch_x[ix])-Y[ix])**2).mean()
                opt.zero_grad();loss.backward();opt.step()
        loss=float(np.mean((pred(val)-y[val])**2));hist.append(loss)
        if loss<best[0]:best=(loss,copy.deepcopy(model.state_dict()),e)
        print('free residual',e,'val',loss,'seconds',round(time.monotonic()-t,1),flush=True)
    model.load_state_dict(best[1]);p=pred(np.arange(len(x)))
    return p,model,best[0],best[2],hist

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--sample',required=True);ap.add_argument('--model',required=True);ap.add_argument('--official',required=True);ap.add_argument('--cache',required=True);ap.add_argument('--out',required=True);ap.add_argument('--threads',type=int,default=6);ap.add_argument('--batch',type=int,default=2048);ap.add_argument('--ntrain',type=int,default=300000);ap.add_argument('--nval',type=int,default=20000);ap.add_argument('--epochs',type=int,default=4);ap.add_argument('--nfree',type=int,default=24);ap.add_argument('--width',type=int,default=11);ap.add_argument('--seed',type=int,default=1729);ap.add_argument('--lr',type=float,default=.002);ap.add_argument('--reuse-cache',action='store_true');a=ap.parse_args()
    T.set_num_threads(a.threads);d=np.load(a.sample);model=json.loads(Path(a.model).read_text())
    seq,xt,yt,private,full=load_official(a.official)
    assert np.array_equal(xt,d['xt']) and np.array_equal(seq,d['seqt'])
    x=np.concatenate([d['x'],xt]);y=np.concatenate([d['y'],yt]);n=len(d['x']);ntr=a.ntrain;nval=a.nval;m=len(model['motifs'])
    if a.reuse_cache:X=np.load(a.cache,mmap_mode='r')
    else:X=get_features(x,model,a.cache,a.threads,a.batch)
    assert X.shape==(len(x),84+23*m)
    A,b,mu,sd,ym=sufficient_stats(X,y,ntr)
    variants=fit_variants(X,y,A,b,mu,sd,ym,ntr,nval,m)
    # Use validation ONLY to select the positional model to augment with free filters.
    best_name=min(variants,key=lambda k:variants[k][0]);valbest=variants[best_name][0]
    results={'ntrain':ntr,'nval':nval,'nrandom_test':n-ntr-nval,'ndesigned':len(xt),'tss_offset':OFFSET,'knots_theoretical_TSS':(KNOTS-OFFSET).tolist(),'source_model':str(a.model),'selected_fixed':best_name,'models':{}}
    out=Path(a.out);te=np.arange(ntr+nval,n);de=np.arange(n,len(x))
    def add_result(name,p,extra):
        r={'random_test':report(y[te],p[te]),'designed_test':designed_report(yt,p[de]),'official_private':score(yt,p[de],private),**extra};results['models'][name]=r;out.write_text(json.dumps(results,indent=2)+'\n')
        print('RESULT',name,'random',r['random_test']['r2_pearson'],'official',r['official_private']['pearson_score'],'designed',r['designed_test']['r2_pearson'],flush=True)
    for name,(loss,reg,w) in variants.items():
        p=predict_linear(X,w,mu,sd,ym,np.arange(len(x)))
        add_result(name,p,{'validation_mse':loss,'ridge_alpha':reg,'nonzero_readout':int(np.count_nonzero(w))})
        if name==best_name:base=p;best_w=w
    out.with_suffix('.fixed.json').write_text(json.dumps({'source_model':model,'readout_coeff':(best_w/sd).tolist(),'readout_intercept':float(ym-mu@(best_w/sd)),'selected_fixed':best_name,'tss_offset':OFFSET,'knots':KNOTS.tolist()})+'\n')
    if a.epochs>0:
        p,free,loss,e,hist=free_train(x,y,base,ntr,nval,a.epochs,a.batch,a.threads,a.nfree,a.width,a.seed,a.lr)
        add_result('positional_free_residual',p,{'validation_mse':loss,'best_epoch':e,'validation_history':hist,'nfree':a.nfree,'filter_width':a.width,'free_parameters':sum(p.numel() for p in free.parameters())})
        out.with_suffix('.free.json').write_text(json.dumps({'width':a.width,'nfree':a.nfree,'state_dict':{k:v.detach().numpy().tolist() for k,v in free.state_dict().items()}},separators=(',',':'))+'\n')
if __name__=='__main__':main()
