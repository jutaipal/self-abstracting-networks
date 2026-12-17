"""MR003: fixed sequence motifs with learned affinity alpha, free filters and staged growth.
Alpha is an explicit proposed parameterization, not transcribed from clutter notebook.
"""
import argparse,copy,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from mr001 import data,discover,evaluate,tensor,POW,K,CNN,pred,fit_bank,word
from mr002 import ranked,grow
torch.set_num_threads(2)

class RCFree(nn.Module):
    def __init__(self,k=7,width=96):
        super().__init__()
        self.conv=nn.Conv1d(4,width,k)
        self.conv2=nn.Conv1d(width,64,3,padding=1)
        self.head=nn.Sequential(nn.Linear(width+64,96),nn.Softplus(),nn.Linear(96,1))
    def strand(self,x):
        z=F.softplus(self.conv(x)); q=F.softplus(self.conv2(z))
        return torch.cat([z.amax(-1),q.amax(-1)],1)
    def forward(self,x):
        return self.head(torch.maximum(self.strand(x),self.strand(x.flip((1,2))))).squeeze(1)

def fixed_filters(bank,k=7):
    power=4**np.arange(k-1,-1,-1)
    return torch.tensor(np.eye(4)[(np.asarray(bank)[:,None]//power)%4].transpose(0,2,1),dtype=torch.float32)

class FixedAlpha(nn.Module):
    def __init__(self,bank,free=True,learn_alpha=True,k=7,filters=None):
        super().__init__()
        self.free=RCFree(k) if free else None
        self.learn_alpha=learn_alpha;self.k=k
        self.bias=nn.Parameter(torch.zeros(()))
        self.register_buffer("filters",fixed_filters(bank,k) if filters is None else filters.clone())
        n=len(bank)
        self.alpha=nn.Parameter(torch.full((n,),math.log(6.)),requires_grad=learn_alpha)
        self.threshold=nn.Parameter(torch.full((n,),k-.5),requires_grad=learn_alpha)
        self.beta=nn.Parameter(torch.zeros(n))
    def fixed(self,x):
        if self.beta.numel()==0:return self.bias.expand(len(x))
        f=self.filters; m=torch.maximum(F.conv1d(x,f).amax(-1), F.conv1d(x,f.flip((1,2))).amax(-1))
        return torch.sigmoid(self.alpha.exp().clamp(.1,40)*(m-self.threshold))@self.beta+self.bias
    def forward(self,x):
        y=self.fixed(x)
        return y if self.free is None else y+self.free(x)
    def expand(self,bank):
        f=fixed_filters(bank,self.k); n=len(f)
        self.filters=torch.cat([self.filters,f])
        # Exact prediction-preserving addition, since new coefficients are zero.
        for name,val in (("alpha",math.log(6.)),("threshold",self.k-.5),("beta",0.)):
            p=getattr(self,name); setattr(self,name,nn.Parameter(torch.cat([p.detach(),torch.full((n,),val)]),requires_grad=p.requires_grad))

def fit(net,x,y,v,yv,seed,epochs,patience=18,growth=None,teacher=None):
    rng=np.random.default_rng(seed); yt=torch.tensor(y,dtype=torch.float32)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    best=(float("inf"),None,0); hist=[]; events=[]
    for ep in range(epochs):
        if growth is not None and ep in (8,16,24):
            extra=growth(net)
            if len(extra):
                before=pred(net,v[:64]);net.expand(extra);after=pred(net,v[:64])
                events.append(dict(epoch=ep,n=len(extra),max_anchor_error=float(np.max(np.abs(before-after)))))
                opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
        for j,ix in enumerate(np.array_split(rng.permutation(len(y)),math.ceil(len(y)/128))):
            z=x[ix];opt.zero_grad();use=teacher is not None and j%4==0
            if use:z=z.detach().requires_grad_(True)
            yh=net(z);loss=F.mse_loss(yh,yt[ix])
            if use:
                import motifteach as mt
                g=torch.autograd.grad(yh.sum(),z,create_graph=True)[0]
                loss=loss+.5*mt.pwm_profile_loss(z,(g*z).sum(1),teacher,thr=.6)
            loss.backward();opt.step()
        score=float(np.mean((pred(net,v)-yv)**2));hist.append(score)
        if score<best[0]-1e-5:best=(score,copy.deepcopy(net),ep+1)
        if ep+1-best[2]>=patience and (growth is None or ep>=25):break
    return best[1],dict(val=hist,best_epoch=best[2],growth=events)
def run(seed,epochs=100):
    import motifteach as mt
    ids,beta,prob,x,X,t,y,a,b,A,B,d=data(seed)
    tr=slice(0,6000);va=slice(6000,7500);te=slice(7500,None)
    D=X[tr][:4500]; yy=y[:4500];xx=x[:4500]
    xt,xv,xe=map(tensor,(x[tr],x[va],x[te]));at,bt=tensor(a),tensor(b)
    pool=discover(D,yy,xx,64,"motifscan"); bank=ranked(D,yy,pool)[:64]; rec=grow(D,yy,xx,64,"motifscan")
    out=[]; traces={}
    def record(name,net,trace,bank=None):
        traces[name]=trace
        e=evaluate(name,lambda Z,z:pred(net,z),X[te],xe,t[te],y[te],at,bt,A,B,d,ids,beta,prob,X[tr],seed,bank)
        e["params"]=sum(p.numel() for p in net.parameters() if p.requires_grad)
        if isinstance(net,FixedAlpha):
            e["alpha"]=net.alpha.detach().exp().tolist();e["threshold"]=net.threshold.detach().tolist();e["beta"]=net.beta.detach().tolist()
        out.append(e)
        print(seed,name,"IID",e["iid_excess"],"tail",np.mean([v["clean_recovery"] for v in e["rows"][-12:] if v["clean_recovery"] is not None]),"epoch",trace.get("best_epoch"),flush=True)
    def fresh(name,net,bank=None,**kw):
        model,trace=fit(net,xt,y[tr],xv,y[va],seed,epochs,**kw);record(name,model,trace,bank);return model
    torch.manual_seed(seed);fresh("original_cnn_long",CNN())
    torch.manual_seed(seed);base=fresh("rc_free_cnn",RCFree())
    torch.manual_seed(seed);fresh("fixed_alpha_only",FixedAlpha(bank,False),bank)
    torch.manual_seed(seed);fresh("fixed_no_alpha_plus_free",FixedAlpha(bank,True,False),bank)
    torch.manual_seed(seed);fresh("fixed_alpha_plus_free",FixedAlpha(bank,True),bank)
    torch.manual_seed(seed);fresh("recursive_bank_alpha_plus_free",FixedAlpha(rec,True),rec)
    torch.manual_seed(seed);fresh("oracle_alpha_plus_free",FixedAlpha(ids,True),ids)
    torch.manual_seed(seed);init=RCFree()
    # Motif-initialised filters remain free, contrasting with fixed identity.
    with torch.no_grad():
        w=fixed_filters(bank);init.conv.weight[:len(w)].copy_(w-.25);init.conv.bias[:len(w)].fill_(-4.)
    fresh("motif_initialised_free",init,bank)
    active=list(ranked(D,yy,pool)[:16])
    def growth(net):
        res=yy-pred(net,xt[:4500]);p=discover(D,res,xx,64,"motifscan")
        new=ranked(D,res,p,set(active))[:16];active.extend(new.tolist());return new
    torch.manual_seed(seed);model,trace=fit(FixedAlpha(active,True),xt,y[tr],xv,y[va],seed,epochs,growth=growth)
    record("anchor_preserving_growth",model,trace,active[:len(model.beta)])
    # Same checkpoint, same extra training, real motifteach loss vs no teaching.
    mats=[np.eye(4)[(int(k)//POW)%4].T*20+1 for k in rec]
    filt=torch.tensor(mt.pwm_filters(mats,width=K,strands=2,scale=.1),dtype=torch.float32)
    for name,teacher in (("rc_continued",None),("rc_motifteach",filt)):
        model,trace=fit(copy.deepcopy(base),xt,y[tr],xv,y[va],seed+1,12,teacher=teacher)
        record(name,model,trace)
    return dict(seed=seed,results=out,traces=traces,bank=[word(k) for k in bank],recursive=[word(k) for k in rec])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,default=41001);p.add_argument("--epochs",type=int,default=100);p.add_argument("--out",default="mr003.json");a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(a.seed,a.epochs),indent=2))
