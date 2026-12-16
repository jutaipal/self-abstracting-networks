"""CNN control: same gate primitives, but sequence features learned through global MSE."""
from realistic_motif import *
class GateCNN(nn.Module):
 def __init__(self):
  super().__init__();self.conv=nn.Sequential(nn.Conv1d(4,32,9,padding=4),nn.ReLU(),nn.Conv1d(32,48,5,padding=2),nn.ReLU());self.head=nn.Sequential(nn.Linear(96,64),nn.ReLU(),nn.Linear(64,len(G)))
 def forward(self,x,g):
  z=self.conv(torch.cat([x,x.flip([1,2])],0));z=torch.cat([z.amax(2),z.mean(2)],1);u,v=z.chunk(2);return self.head((u+v)/2)@g.T

def train(s,a,y,sv,av,yv,seed,epochs):
 torch.manual_seed(seed);torch.set_num_threads(2);net=GateCNN();opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=1e-4);x=onehot(s);v=onehot(sv);a=torch.tensor(gates(a));av=torch.tensor(gates(av));y=torch.tensor(y);yv=torch.tensor(yv);best=None
 for ep in range(epochs):
  net.train()
  for ix in torch.randperm(len(x)).split(128):
   opt.zero_grad();loss=(net(x[ix],a)-y[ix]).square().mean();loss.backward();opt.step()
  net.eval()
  with torch.no_grad():loss=torch.cat([(net(vv,av)-yy).square().flatten() for vv,yy in zip(v.split(256),yv.split(256))]).mean().item()
  if best is None or loss<best[0]:best=(loss,{k:v.detach().clone() for k,v in net.state_dict().items()})
 net.load_state_dict(best[1]);net.eval()
 def pr(s,a):
  with torch.no_grad():return torch.cat([net(z,torch.tensor(gates(a))) for z in onehot(s).split(256)]).numpy()
 return pr
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--reps',type=int,default=3);p.add_argument('--n',type=int,default=1800);p.add_argument('--epochs',type=int,default=20);args=p.parse_args();rows=[];details=[]
 for seed in range(20261218,20261218+args.reps):
  r=np.random.default_rng(seed);ms,types=setup(seed);a,av,at=[contexts(r,types) for _ in range(3)];an=contexts(r,types,True);s,y,f=data(r,args.n,a,ms);sv,yv,fv=data(r,args.n//2,av,ms);st,yt,ft=data(r,args.n//2,at,ms);sn,yn,fn=data(r,args.n//2,an,ms);b=background(r,100);bs=[]
  for m in ms:
   q=b.copy()
   for z in q:insert(r,z,m,rate=.08)
   bs.append(q)
  ab=np.concatenate([an,np.ones((5,P),'f'),np.zeros((5,P),'f')]);truth=np.stack([signal(q,ab,ms)-signal(b,ab,ms) for q in bs]);pr=train(s,a,y,sv,av,yv,seed,args.epochs);pt=pr(st,at);pn=pr(sn,an);base=pr(b,ab);delta=np.stack([pr(q,ab)-base for q in bs]);ratio=np.sum((delta-truth)**2,axis=(1,2))/np.maximum(np.sum(truth**2,axis=(1,2)),1e-9);rows.append(dict(seed=seed,method='CNN_gates',test_mse=np.mean((pt-yt)**2),novel_mse=np.mean((pn-yn)**2),signal_mse=np.mean((pn-fn)**2),common_delta_nrmse=np.sqrt(ratio[:3]).mean(),rare_delta_nrmse=np.sqrt(ratio[3:]).mean(),rare_recovered=np.sum(ratio[3:]<.25),common_recovered=np.sum(ratio[:3]<.25),motif_recovered=np.nan))
  for j in range(K):details.append(dict(seed=seed,method='CNN_gates',motif=j,gate=G[TRUE[j]][0],freq=FREQ[j],delta_nrmse=np.sqrt(ratio[j]),similarity=np.nan))
  pd.DataFrame(rows).to_csv('gated_cnn_runs.tsv',sep='\t',index=False);pd.DataFrame(details).to_csv('gated_cnn_detail.tsv',sep='\t',index=False);print(rows[-1],flush=True)
