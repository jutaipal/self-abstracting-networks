"""Frozen CNN structural repair on sklearn digits. Run with --seeds 8."""
import argparse,csv,sys,copy
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from scipy.ndimage import rotate
torch.set_num_threads(1)
class Net(nn.Module):
    def __init__(self):
        super().__init__();self.features=nn.Sequential(nn.Conv2d(1,12,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(12,16,3,padding=1),nn.ReLU(),nn.Flatten(),nn.Linear(256,32),nn.ReLU());self.head=nn.Linear(32,10)
    def forward(self,x):return self.head(self.features(x))
def train(net,x,y,epochs,lr,seed):
    g=torch.Generator().manual_seed(seed);opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01)
    for _ in range(epochs):
        for ix in torch.randperm(len(x),generator=g).split(64):
            opt.zero_grad();nn.functional.cross_entropy(net(x[ix]),y[ix]).backward();opt.step()
def fit(F,y,offset,reg=.02):
    W=torch.zeros(F.shape[1],offset.shape[1],requires_grad=True);opt=torch.optim.LBFGS([W],max_iter=25,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad();loss=nn.functional.cross_entropy(offset+F@W,y)+reg*W.square().sum();loss.backward();return loss
    opt.step(closure);return W.detach()
def ce(p,y):return float(nn.functional.cross_entropy(p,y))
def svd(A):return torch.linalg.svd(A,full_matrices=False)[0]
def run(seed,noise,arch,prevalence):
    torch.manual_seed(seed);rng=np.random.default_rng(seed+100)
    X,Y=load_digits(return_X_y=True);X=X.reshape(-1,8,8)/16
    ix=rng.permutation(len(Y));base,wake,val,confirm,test=np.split(ix,[450,1050,1200,1350]);domain=(rng.random(len(Y))<prevalence).astype(int);domain[base]=0
    Z=np.stack([rotate(x,25,reshape=False,order=1,mode='constant') if d else x for x,d in zip(X,domain)])
    x=torch.tensor(Z[:,None],dtype=torch.float32);y=torch.tensor(Y,dtype=torch.long)
    net=Net()
    if arch=="mlp":net.features=nn.Sequential(nn.Flatten(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU())
    train(net,x[base],y[base],20,.003,seed)
    with torch.no_grad():h=net.features(x);logits=net.head(h)
    h=(h-h[wake].mean(0))/h[wake].std(0).clamp_min(.1);H=torch.cat([h,torch.ones(len(h),1)],1)
    yw=y.clone();batches=np.array_split(wake,4)
    if noise=='swap':
        for b in batches:
            for a,c in rng.choice(10,4,replace=False).reshape(2,2):
                yw[b[Y[b]==a]]=int(c);yw[b[Y[b]==c]]=int(a)
    R=nn.functional.one_hot(yw,10).float()-logits.softmax(1)
    G=[H[b].T@R[b]/len(b) for b in batches];S=sum(G);C=(S@S.T-sum(g@g.T for g in G))/(len(G)*(len(G)-1));cross=torch.linalg.eigh(C)[1].flip(1);pooled=svd(S)
    results=[]
    def report(method,p,cost,detail):
        ok=(p[test].argmax(1)==y[test]).numpy();d=domain[test]
        results.append(dict(seed=seed,arch=arch,prevalence=prevalence,noise=noise,method=method,acc=ok.mean(),original=ok[d==0].mean(),rotated=ok[d==1].mean() if d.any() else float("nan"),test_ce=ce(p[test],y[test]),val_ce=ce(p[val],y[val]),added_params=cost,detail=detail))
    def choose(candidates):return min(candidates,key=lambda q:ce(q[0][val],y[val]))
    report('base',logits,0,'');full=[(logits,0,'zero')];Ws=[]
    for reg in [.002,.02,.2]:
        W=fit(H[wake],yw[wake],logits[wake],reg);Ws.append(W);full.append((logits+H@W,H.shape[1]*10,str(reg)))
    report('head',*choose(full))
    for name,basis in [('pooled',pooled),('cross',cross),('posthoc',svd(Ws[1]))]:
        pool=[(logits,0,'zero')]
        for rank in [2,4,8]:
            F=H@basis[:,:rank]
            for reg in [.002,.02,.2]:
                W=fit(F[wake],yw[wake],logits[wake],reg);pool.append((logits+F@W,rank*(H.shape[1]+10),f'{rank}:{reg}'))
        best=choose(pool);report(name,*best)
        if name=='pooled':parent=best
    p,cost,detail=parent;res=nn.functional.one_hot(yw,10).float()-p.softmax(1)
    grads=(H[wake,:,None]*res[wake,None,:]).flatten(1);z=h[wake]-h[wake].mean(0);M=z.T@(grads-grads.mean(0))/len(wake)
    directions=svd(M)[:,:4];random=torch.linalg.qr(torch.randn(h.shape[1],4))[0]
    for name,dirs in [('gate_random',random),('gate_learned',directions)]:
        pool=[(parent,None)]
        for j in range(4):
            v=h@dirs[:,j]
            for quantile in [.1,.5,.9]:
                t=v[wake].quantile(quantile);gate=(v>t).float()
                for side in [gate,1-gate]:
                    if side[wake].sum()<20:continue
                    F=(H@pooled[:,:4])*side[:,None];W=fit(F[wake],yw[wake],p[wake],.02)
                    pool.append(((p+F@W,cost+h.shape[1]+1+4*10,f'{detail}|{j}:{quantile}'),side))
        best,side=min(pool,key=lambda q:ce(q[0][0][val],y[val]));report(name,*best)
        if name=='gate_learned':
            q=best[0];diff=nn.functional.cross_entropy(p[confirm],y[confirm],reduction='none')-nn.functional.cross_entropy(q[confirm],y[confirm],reduction='none')
            def supported(d):return len(d)>=8 and d.mean()>1.7*d.std()/np.sqrt(len(d))
            report('gate_confirm',*(best if supported(diff) else parent))
            local=diff[side[confirm].bool()] if side is not None else diff[:0]
            report('gate_local_confirm',*(best if supported(local) else parent))
    ft=copy.deepcopy(net);pool=[(logits,0,'zero')]
    for stage in range(3):
        train(ft,x[wake],yw[wake],3,.001,seed+stage)
        with torch.no_grad():pool.append((ft(x),sum(p.numel() for p in ft.parameters()),str(3*(stage+1))))
    report('finetune',*choose(pool));return results
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--seeds',type=int,default=8);a.add_argument('--arch',choices=['cnn','mlp'],default='cnn');a.add_argument('--prevalence',type=float,default=.12);args=a.parse_args();writer=None
    for s in range(args.seeds):
        for noise in ['clean','swap']:
            rows=run(s,noise,args.arch,args.prevalence)
            if writer is None:
                writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n');writer.writeheader()
            writer.writerows(rows);sys.stdout.flush()
