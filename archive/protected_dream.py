import argparse,csv,torch
from torch import nn
torch.set_num_threads(1)
class Graph(nn.Module):
    def __init__(self):
        super().__init__(); self.w=nn.ParameterList([nn.Parameter(torch.randn(a,b)*.25) for a,b in [(8,12),(20,8),(28,4)]]); self.g=nn.ParameterList([nn.Parameter(torch.ones_like(w)*1) for w in self.w]); self.b=nn.ParameterList([nn.Parameter(torch.zeros(w.shape[1])) for w in self.w])
    def forward(self,x,hard=False,noise=False,drop=0.):
        for i,(w,g,b) in enumerate(zip(self.w,self.g,self.b)):
            p=g.sigmoid()
            if noise:
                u=torch.rand_like(g).clamp(1e-5,1-1e-5); p=((g+u.log()-(-u).log1p())/.67).sigmoid()
            if hard: p=(g>0).float()
            z=x@(w*p)+b
            if i<2:
                z=z.tanh(); z=nn.functional.dropout(z,drop,True) if drop else z; x=torch.cat([x,z],1)
        return z
    def cost(self): return sum(g.sigmoid().sum() for g in self.g)
    def stats(self):
        a,b,c=[g.detach()>0 for g in self.g]; live2=c[20:].any(1); live1=c[8:20].any(1)|b[8:,live2].any(1); return int(a[:,live1].sum()+b[:8,live2].sum()+b[8:][live1][:,live2].sum()+c[:8].sum()+c[8:20][live1].sum()+c[20:][live2].sum()),int(live1.sum()+live2.sum()),int(b[8:][live1][:,live2].sum())
def run(seed,steps,lam):
    torch.manual_seed(seed); truth=nn.Sequential(nn.Linear(8,3),nn.Tanh(),nn.Linear(3,4),nn.Tanh(),nn.Linear(4,4)); teacher=nn.Sequential(nn.Linear(8,24),nn.Tanh(),nn.Linear(24,4)); opt=torch.optim.Adam(teacher.parameters(),lr=.01); x=torch.randn(512,8); y=truth(x).detach()+.02*torch.randn(512,4)
    for i in range(800):
        ix=torch.randint(512,(128,)); loss=(teacher(x[ix])-y[ix]).square().mean(); opt.zero_grad();loss.backward();opt.step()
    del x,y
    test=torch.randn(8192,8); target=teacher(test).detach(); actual=truth(test).detach(); base=(target-actual).square().mean().sqrt().item(); rows=[]
    for mode in ['immediate','protected','protected_dropout','prune']:
        torch.manual_seed(seed+1000); model=Graph()
        if mode=='prune':
            model.w=nn.ParameterList([nn.Parameter(teacher[0].weight.T.detach().clone()),nn.Parameter(torch.zeros(32,0)),nn.Parameter(torch.cat([torch.zeros(8,4),teacher[2].weight.T.detach().clone()]))]); model.g=nn.ParameterList([nn.Parameter(torch.ones_like(w)*4) for w in model.w]); model.g[2].data[:8]=-30; model.b=nn.ParameterList([nn.Parameter(teacher[0].bias.detach().clone()),nn.Parameter(torch.zeros(0)),nn.Parameter(teacher[2].bias.detach().clone())]);
        opt=torch.optim.Adam(model.parameters(),lr=.01)
        for i in range(steps):
            x=torch.randn(256,8); y=teacher(x).detach(); protect=mode.startswith('protected') and i<steps//3; pred=model(x,noise=not protect,drop=.1 if mode=='protected_dropout' and i<steps//2 else 0.); loss=(pred-y).square().mean()+(0 if protect else lam)*model.cost(); opt.zero_grad();loss.backward();opt.step()
            if mode=='prune': model.g[2].data[:8]=-30
        opt=torch.optim.Adam(list(model.w)+list(model.b),lr=.003)
        for i in range(steps//4):
            x=torch.randn(256,8); loss=(model(x,hard=True)-teacher(x).detach()).square().mean(); opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            p=model(test,hard=True); err=(p-target).square().mean().sqrt().item(); gen=(p-actual).square().mean().sqrt().item(); edges,neurons,cross=model.stats() if mode!='prune' else (int(sum((g>0).sum() for g in model.g)),int((model.g[2][8:]>0).any(1).sum()),0)
        row=[seed,mode,edges,neurons,cross,err,gen,base]; rows.append(row);print(*row,flush=True)
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=3);p.add_argument('--steps',type=int,default=1200);p.add_argument('--penalty',type=float,default=.0001);p.add_argument('--out',default='protected_results.tsv');a=p.parse_args(); rows=[]
    for s in range(a.seeds): rows+=run(s,a.steps,a.penalty)
    with open(a.out,'w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['seed','mode','edges','hidden','cross_edges','teacher_rmse','truth_rmse','original_truth_rmse']);w.writerows(rows)
