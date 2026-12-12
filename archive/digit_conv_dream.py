import torch,numpy as np,csv,argparse
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
torch.set_num_threads(1)
def run(seed,n,steps):
 torch.manual_seed(seed)
 X,y=load_digits(return_X_y=True); X=torch.tensor(X/16,dtype=torch.float32); y=torch.tensor(y); tr,te=train_test_split(np.arange(len(y)),train_size=n,stratify=y.numpy(),random_state=seed); P=X[tr].clone(); l=y[tr].clone(); test=X[te]; truth=y[te]; del X,y,tr,te
 def teacher(x):return l[torch.cdist(x,P).argmin(1)]
 def dream(n,jitter):
  z=P[torch.randint(len(P),(n,))].reshape(-1,1,8,8)
  if jitter:
   theta=torch.eye(2,3).repeat(n,1,1); theta[:,:,2]=torch.randn(n,2)*.12; theta[:,:,:2]+=torch.randn(n,2,2)*.06
   z=nn.functional.grid_sample(z,nn.functional.affine_grid(theta,z.shape,align_corners=False),align_corners=False); z=(z+torch.randn_like(z)*.06).clamp(0,1)
  return z
 val=dream(2048,True); target=teacher(val.flatten(1)); rows=[]
 def rec(mode,c,pred,agree):rows.append(dict(seed=seed,memories=n,mode=mode,parameters=c,accuracy=float((pred==truth).float().mean()),agreement=agree))
 rec('original',65*n,teacher(test),1.)
 for h in [8,16]:
  for jitter in [False,True]:
   net=nn.Sequential(nn.Conv2d(1,h,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(h,h,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(h*4,10)); opt=torch.optim.Adam(net.parameters(),lr=.003)
   for _ in range(steps):
    x=dream(128,jitter); t=teacher(x.flatten(1));opt.zero_grad();loss=nn.functional.cross_entropy(net(x),t);loss.backward();opt.step()
   with torch.no_grad():rec(f'conv{h}_jitter{int(jitter)}',sum(p.numel() for p in net.parameters()),net(test.reshape(-1,1,8,8)).argmax(1),float((net(val).argmax(1)==target).float().mean()))
 return rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=500);p.add_argument('--seeds',type=int,default=3);p.add_argument('--memories',type=int,nargs='+',default=[60,300]);a=p.parse_args();rows=[]
 for n in a.memories:
  for seed in range(a.seeds):
   rows+=run(seed,n,a.steps)
   with open('digit_conv_dream.tsv','w') as f:w=csv.DictWriter(f,fieldnames=rows[0],delimiter='\t');w.writeheader();w.writerows(rows)
   print(n,seed,flush=True)
