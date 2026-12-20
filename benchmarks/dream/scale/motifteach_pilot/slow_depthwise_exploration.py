"""Exploratory DREAM CNN: fixed catalogue, exact motifteach loss, contribution decorrelation.
All task/validation outcomes are standardized by training mean/std. Test outcomes are opened
only by the separate scorer. Existing catalogue was discovered on the original 300k training data.
"""
import argparse, json, time, hashlib, csv, copy
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import motifteach as mt
from scipy.stats import pearsonr

W=17; K=64; M=50
class CNN(nn.Module):
    """Two convolutional stages, channelwise spatial grammar, additive contribution head.
    RC-paired filters share canonical weights; forward and RC spatial features remain distinct.
    Every channel contribution is exactly the change on deleting its final readout, not an
    attribution surrogate. No readout bypass; no penalty on raw PWM dot products.
    """
    def __init__(self, anchors=None):
        super().__init__()
        self.filters=nn.Parameter(torch.empty(K,4,W))
        nn.init.kaiming_uniform_(self.filters,a=np.sqrt(5))
        if anchors is not None:
            with torch.no_grad():self.filters[:M].copy_(anchors)
        self.bias=nn.Parameter(torch.zeros(K))
        # depthwise second convolution, shared by the two orientations
        self.local=nn.Parameter(torch.zeros(K,1,3))
        with torch.no_grad():self.local[:,:,1]=1
        self.readout=nn.Parameter(torch.empty(K,2,2,4))
        nn.init.normal_(self.readout,std=.015)
        self.intercept=nn.Parameter(torch.zeros(()))
    def forward(self,x,contrib=False):
        w=torch.cat((self.filters,self.filters.flip((1,2))),0)
        h=F.softplus(F.conv1d(x,w,self.bias.repeat(2),padding=W//2))
        h=F.softplus(F.conv1d(h,self.local.repeat(2,1,1),padding=1,groups=2*K))
        h=h.reshape(len(x),2,K,4,20).transpose(1,2)
        # smooth max and average per 20bp bin; smooth max minus uniform constant.
        g=torch.stack((h.mean(-1),(torch.logsumexp(3*h,dim=-1)-np.log(20))/3),dim=3)
        c=(g*self.readout).sum((2,3,4))
        p=c.sum(1)+self.intercept
        return (p,c) if contrib else p

def ortho(c):
    # All motifs including free channels. Correlations across sequences are
    # centered predictive contributions; no false guarantee of causal independence.
    q=c-c.mean(0)
    q=q/(q.square().sum(0,keepdim=True)+1e-8).sqrt()
    G=q.T@q; off=G-torch.diag_embed(G.diag())
    return off.square().sum()/(K*(K-1))

def encode(z):
    return F.one_hot(torch.as_tensor(z,dtype=torch.long),4).float().transpose(1,2).contiguous()

def mean_corr(c):
    a=c-c.mean(0); sd=np.sqrt(np.mean(a*a,axis=0)); z=a/np.maximum(sd,1e-9)
    g=z.T@z/len(z); off=g[~np.eye(g.shape[0],dtype=bool)]
    return float(np.sqrt(np.mean(off**2))),float(np.mean(np.abs(off))),float(np.sum(sd>.01)),float(np.mean(sd)),float(np.std(c.sum(1)))

def pred(model,x,chunk=512):
    p=[];cs=[]
    model.eval()
    with torch.no_grad():
        for i in range(0,len(x),chunk):
            a,b=model(encode(x[i:i+chunk]),True);p.append(a.numpy());cs.append(b.numpy())
    return np.concatenate(p),np.concatenate(cs)

def train(model,x,y,valid,vy,bank,n_epoch,seed,label,teach=0.,orth=0.,start_ep=0,batch=128,teach_n=12):
    rng=np.random.default_rng(seed); opt=torch.optim.AdamW(model.parameters(),lr=.002 if start_ep==0 else .001,weight_decay=1e-4)
    rows=[]
    for e in range(n_epoch):
        st=time.monotonic();model.train();tot=np.zeros(5);order=rng.permutation(len(x))
        for j in range(0,len(x),batch):
            ix=order[j:j+batch]; z=encode(x[ix]);t=torch.as_tensor(y[ix])
            p,c=model(z,True); task=F.mse_loss(p,t); loss=task
            oc=ortho(c)
            if orth:loss=loss+orth*oc
            tloss=torch.zeros(());hit=0.
            if teach:
                # Unmodified package loss, on a fixed-size random subset of each task batch.
                # No target correlation gate selected using test labels. A ramp from 0 to lambda.
                u=z[:teach_n].detach().requires_grad_()
                out=model(u)
                gr,=torch.autograd.grad(out.sum(),u,create_graph=True)
                att=(gr*u).sum(1)
                tloss,hits=mt.pwm_profile_loss(u,att,bank,thr=.6,return_hits=True)
                hit=float(hits.float().mean())
                rate=teach*min(1.,(e*len(x)+j+batch)/len(x))
                loss=loss+rate*tloss
            if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            tot+=np.array([float(task.detach()),float(tloss.detach()),float(oc.detach()),hit,1.])
        pp,cc=pred(model,valid);rm,ma,active,amp,csd=mean_corr(cc)
        row=dict(arm=label,epoch=start_ep+e+1,seed=seed,task_mse=tot[0]/tot[4],profile_loss=tot[1]/tot[4],orth_loss=tot[2]/tot[4],hit_rate=tot[3]/tot[4],
            val_mse=float(np.mean((pp-vy)**2)),val_r2=float(pearsonr(pp,vy).statistic**2),val_contrib_rms_cos=rm,val_active=active,val_mean_amplitude=amp,seconds=time.monotonic()-st)
        rows.append(row);print(json.dumps(row),flush=True)
        with open('train.jsonl','a') as f:f.write(json.dumps(row)+'\n')
    return model

def main():
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,default=1729);a.add_argument('--n',type=int,default=12000);a.add_argument('--val',type=int,default=3000)
    a.add_argument('--warm',type=int,default=2);a.add_argument('--fine',type=int,default=1);a.add_argument('--threads',type=int,default=4);a.add_argument('--null',action='store_true');a.add_argument('--smoke',action='store_true');args=a.parse_args()
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);torch.manual_seed(args.seed);torch.use_deterministic_algorithms(True)
    with np.load('scaled.npz') as d:
        X=d['x'];Y=d['y']
    rng=np.random.default_rng(20261220);i=rng.permutation(300000)[:args.n];v=np.arange(300000,300000+args.val)
    x=X[i];y=Y[i].copy();valid=X[v];vy=Y[v].copy()
    # The teacher catalogue has been learned on the original 300k, so a random initialization control is not an equal-information comparison.
    cat=json.loads(Path('dream_residual_leashed_model.json').read_text()); pfms=[np.array(p).T for p in cat['pfm_effective']]
    assert len(pfms)==M and max(p.shape[1] for p in pfms)<=W
    anchors=torch.tensor(mt.pwm_filters(pfms,width=W,strands=1,scale=.1))
    bank=torch.tensor(mt.pwm_filters(pfms,width=W,strands=2,scale=1.))
    assert anchors.shape==(M,4,W) and bank.shape==(2*M,4,W)
    if args.null:
        y=np.random.default_rng(args.seed+991).permutation(y)
        vy=np.random.default_rng(args.seed+992).permutation(vy)
    mu=float(y.mean());std=float(y.std()); y=(y-mu)/std;vy=(vy-mu)/std
    def save(m,name):
        torch.save(dict(model=m.state_dict(),mu=mu,std=std,seed=args.seed,arm=name,n=args.n,validation=args.val,
                        index_sha256=hashlib.sha256(i.astype('<i8').tobytes()).hexdigest()),f'{name}_{args.seed}.pt')
    if args.smoke:
        m=CNN(anchors);u=encode(x[:12]).requires_grad_()
        out,c=m(u,True);q=ortho(c);gr,=torch.autograd.grad(out.sum(),u,create_graph=True)
        loss=mt.pwm_profile_loss(u,(gr*u).sum(1),bank,return_hits=True)
        (out.square().mean()+q+loss[0]).backward()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        print('smoke passed, hit fraction',float(loss[1].float().mean()),flush=True);return
    if not args.null:
        torch.manual_seed(args.seed);m=CNN()
        train(m,x,y,valid,vy,bank,args.warm,args.seed,'random_warm')
        train(m,x,y,valid,vy,bank,args.fine,args.seed+100,'random',start_ep=args.warm)
        save(m,'random')
    torch.manual_seed(args.seed);base=CNN(anchors)
    train(base,x,y,valid,vy,bank,args.warm,args.seed,'null_warm' if args.null else 'pwm_warm')
    if not args.null:save(base,'pwm_warm')
    arms=[('null_taught_orth',.2,2.)] if args.null else [('pwm',0.,0.),('teach',.2,0.),('orth',0.,2.),('teach_orth',.2,2.)]
    for name,t,o in arms:
        m=copy.deepcopy(base)
        train(m,x,y,valid,vy,bank,args.fine,args.seed+100,name,teach=t,orth=o,start_ep=args.warm)
        save(m,name)
    print('COMPLETE',args.seed,args.null,flush=True)
if __name__=='__main__':main()
