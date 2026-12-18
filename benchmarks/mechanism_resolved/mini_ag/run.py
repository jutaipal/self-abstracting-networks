import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np, torch, math, copy, csv, json
from torch import nn
from torch.nn import functional as F
from scipy import sparse
from sklearn.linear_model import Ridge
from pathlib import Path
torch.set_num_threads(2)
K,L,M=7,80,48; V=4**K; POW=4**np.arange(K-1,-1,-1)
def canon(x):
    z=x.copy(); r=np.zeros_like(z)
    for _ in range(K): r=4*r+3-z%4; z=z//4
    return np.minimum(x,r)
def matrix(x):
    a=canon(np.lib.stride_tricks.sliding_window_view(x,K,axis=1)@POW)
    z=sparse.csr_matrix((np.ones(a.size,dtype=np.float32),(np.repeat(np.arange(len(x)),a.shape[1]),a.ravel())),shape=(len(x),V));z.data[:]=1
    return z
def generate(r,n,motifs,prob):
    x=r.integers(0,4,(n,L),dtype=np.int16)
    for i in range(n):
        hits=np.flatnonzero(r.random(M)<prob)
        for j,s in zip(r.permutation(hits),r.permutation(8)):
            a=motifs[j];a=a if r.random()<.5 else 3-a[::-1];p=s*10+int(r.integers(0,4));x[i,p:p+K]=a
    return x
def data(seed):
    r=np.random.default_rng(seed);ids=np.sort(np.unique(canon(np.arange(V))));ids=r.choice(ids,M,replace=False);motifs=(ids[:,None]//POW)%4
    beta=r.choice([-1.,1.],M)*r.uniform(2,4,M);beta[5::6]=0;prob=.5*np.arange(1,M+1)**(-1.25)
    x=generate(r,9500,motifs,prob);X=matrix(x);truth=X[:,ids]@beta;y=truth+r.normal(0,2,len(x))
    a=generate(r,M*64,motifs,prob);b=a.copy()
    for i in range(len(a)):
        j=i//64;p=int(r.integers(0,L-K+1));m=motifs[j];b[i,p:p+K]=m if r.random()<.5 else 3-m[::-1]
    A,B=matrix(a),matrix(b);delta=(B[:,ids]-A[:,ids])@beta
    return ids,beta,x,X,truth,y,a,b,A,B,delta
def tensor(x):return F.one_hot(torch.from_numpy(x.astype(np.int64)),4).permute(0,2,1).float()
class Block(nn.Module):
    def __init__(self,c):
        super().__init__();self.net=nn.Sequential(nn.BatchNorm1d(c),nn.GELU(),nn.Conv1d(c,c,5,padding=2),nn.BatchNorm1d(c),nn.GELU(),nn.Conv1d(c,c,1))
    def forward(self,x):return x+self.net(x)
class MiniAG(nn.Module):
    def __init__(self,c=32,length=L):
        super().__init__();self.stem=nn.Conv1d(4,c,15,padding=7);self.enc=Block(c);self.down=Block(c);self.attn=nn.TransformerEncoderLayer(c,4,2*c,dropout=.1,batch_first=True,norm_first=True,activation='gelu');self.pos=nn.Parameter(torch.zeros(1,length//4,c));self.dec=Block(c);self.head=nn.Sequential(nn.Linear(3*c,64),nn.GELU(),nn.Linear(64,1))
    def forward(self,x):
        z=self.enc(self.stem(x));q=self.down(F.max_pool1d(z,4));q=self.attn(q.transpose(1,2)+self.pos).transpose(1,2);d=self.dec(z+F.interpolate(q,size=x.shape[-1],mode='nearest'));return self.head(torch.cat([d.amax(-1),d.mean(-1),q.amax(-1)],1)).squeeze(1)
def predict(m,x):
    m.eval()
    with torch.no_grad():return torch.cat([(m(z)+m(z.flip((1,2))))/2 for z in x.split(256)]).numpy()
def fit(m,x,y,v,yv,seed,epochs):
    r=np.random.default_rng(seed);y=torch.tensor(y,dtype=torch.float32);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.001);best=(1e30,None,0);trace=[]
    for e in range(epochs):
        m.train()
        for i in np.array_split(r.permutation(len(x)),math.ceil(len(x)/128)):
            z=x[i];z=z.flip((1,2)) if r.random()<.5 else z;opt.zero_grad();loss=F.mse_loss(m(z),y[i]);loss.backward();opt.step()
        vloss=float(np.mean((predict(m,v)-yv)**2));trace.append(vloss)
        if vloss<best[0]:best=(vloss,copy.deepcopy(m),e+1)
        print('epoch',e+1,vloss,flush=True)
    return best[1],best[2],trace

def bank(X,y,budget,recursive):
    X=X[:4500];y=y[:4500];c=np.asarray(X.sum(0)).ravel();den=np.sqrt(np.maximum(c*(1-c/len(y)),1));chosen=[];r=y.copy()
    for _ in range(4 if recursive else 1):
        s=np.abs(X.T@(r-r.mean()))/den;s[c<4]=-1;s[chosen]=-1;chosen.extend(np.argsort(-s)[:budget//(4 if recursive else 1)].tolist());f=X[:,chosen].toarray();r=y-Ridge(alpha=5).fit(f,y).predict(f)
    return np.array(chosen)
def main(seed=41001,epochs=12):
    ids,beta,x,X,t,y,a,b,A,B,d=data(seed);xt,xv,xe=map(tensor,(x[:6000],x[6000:7500],x[7500:]));at,bt=tensor(a),tensor(b);out=[];summary=[];traces={}
    def record(name,p,pa,pb,selected=None,params=None,epoch=None):
        rec=pb-pa;rs=[]
        for j in range(M):
            s=slice(j*64,(j+1)*64);ch=(B[s][:,ids]-A[s][:,ids]).toarray();cl=(ch[:,j]==1)&(np.count_nonzero(ch,axis=1)==1);cv=rec[s][cl];ct=d[s][cl];rs.append(dict(seed=seed,method=name,rank=j+1,motif=''.join('ACGT'[i] for i in (ids[j]//POW)%4),beta=float(beta[j]),train_support=int(X[:6000,ids[j]].sum()),clean_n=int(cl.sum()),clean_recovery=float(cv.mean()/beta[j]) if len(cv) and beta[j] else None,clean_mse=float(np.mean((cv-ct)**2)) if len(cv) else None,identity_selected=int(ids[j] in selected) if selected is not None else None))
        out.extend(rs);bins=[np.mean([z['clean_recovery'] for z in rs if lo<z['rank']<=lo+12 and z['clean_recovery'] is not None]) for lo in range(0,48,12)];s=dict(seed=seed,method=name,iid_excess=float(np.mean((p-t[7500:])**2)),iid_mse=float(np.mean((p-y[7500:])**2)),**{f'bin{i+1}':v for i,v in enumerate(bins)},functional_recovered=sum(z['clean_recovery'] is not None and .5<=z['clean_recovery']<=1.5 for z in rs),null_rms=float(np.sqrt(np.mean([z['clean_mse'] for z in rs if z['beta']==0]))),params=params,epoch=epoch);summary.append(s);print(s,flush=True)
        path=Path(__file__).parent
        for name,rows in [('runs',out),('summary',summary)]:
            with (path/f'{name}_{seed}.tsv').open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t');w.writeheader();w.writerows(rows)
        (path/f'trace_{seed}.json').write_text(json.dumps(traces))
    for name,selected in [('one_pass64',bank(X,y,64,False)),('recursive64',bank(X,y,64,True)),('oracle',ids)]:
        q=X[:,selected].toarray();m=min([Ridge(alpha=l).fit(q[:6000],y[:6000]) for l in (1,5,20,80)],key=lambda z:np.mean((z.predict(q[6000:7500])-y[6000:7500])**2));record(name,m.predict(q[7500:]),m.predict(A[:,selected].toarray()),m.predict(B[:,selected].toarray()),selected,len(selected)+1)
    torch.manual_seed(seed);m,ep,tr=fit(MiniAG(),xt,y[:6000],xv,y[6000:7500],seed,epochs);traces['mini_ag']=tr;record('mini_ag',predict(m,xe),predict(m,at),predict(m,bt),params=sum(p.numel() for p in m.parameters()),epoch=ep)
    resid=y-predict(m,tensor(x));selected=bank(X,resid,64,True);q=X[:,selected].toarray();ridge=min([Ridge(alpha=l).fit(q[:6000],resid[:6000]) for l in (1,5,20,80)],key=lambda z:np.mean((z.predict(q[6000:7500])-resid[6000:7500])**2));record('mini_ag_residual',predict(m,xe)+ridge.predict(q[7500:]),predict(m,at)+ridge.predict(A[:,selected].toarray()),predict(m,bt)+ridge.predict(B[:,selected].toarray()),selected,sum(p.numel() for p in m.parameters())+65,ep)
if __name__=='__main__':
    import sys
    main(int(sys.argv[1]) if len(sys.argv)>1 else 41001,int(sys.argv[2]) if len(sys.argv)>2 else 12)
