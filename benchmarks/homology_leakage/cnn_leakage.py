"""Raw CNN stress test on identical injected-leakage sequences."""
import json, time, copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Export generated data without changing the generator or random draws.
src=Path(__file__).with_name('experiment.py').read_text()
old='    audit=None'
new="    np.savez_compressed('cnn_data.npz', beta=beta, **{prefix+k:v for prefix,dct in [('x_',raw),('t_',true),('hit_',hit),('e_',eps),('f_',f)] for k,v in dct.items()})\n    audit=None"
assert src.count(old)==1
if not Path('cnn_data.npz').exists():
    ns={'__name__':'export'}; exec(compile(src.replace(old,new),'export.py','exec'),ns); ns['run'](43001)
d=np.load('cnn_data.npz'); keys=['train','val_clean','val_leak','test_clean','test_leak','int0','int1']
torch.set_num_threads(2)
torch.manual_seed(43001)
X={k:F.one_hot(torch.tensor(d['x_'+k],dtype=torch.long),4).permute(0,2,1).float().contiguous() for k in keys}
H={k:torch.tensor(d['hit_'+k],dtype=torch.long) for k in keys}
T={k:d['t_'+k] for k in keys}; beta=d['beta']; active=np.flatnonzero(beta); rare=active[-5:]
td=(T['int1']-T['int0']).reshape(24,32)
class Net(nn.Module):
    def __init__(self,shortcut):
        super().__init__()
        self.conv=nn.Conv1d(4,96,9); self.head=nn.Linear(96,1)
        self.mem=nn.Parameter(torch.zeros(1800)) if shortcut else None
        with torch.no_grad():self.conv.bias.fill_(-1.)
    def forward(self,x,h):
        w,b=self.conv.weight,self.conv.bias
        a=torch.sigmoid(torch.maximum(F.conv1d(x,w,b).amax(-1),F.conv1d(x,w.flip((1,2)),b).amax(-1)))
        y=self.head(a).squeeze(-1)
        return y if self.mem is None else y+8*self.mem[h.clamp_min(0)]*(h>=0)
def run(sd,shortcut):
    torch.manual_seed(43001)
    net=Net(shortcut); opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01); gen=torch.Generator().manual_seed(43001)
    y={k:T[k]+d['e_'+k]+sd*d['f_'+k] for k in keys[:5]}; Y=torch.tensor(y['train'],dtype=torch.float32)
    def pred(k):
        with torch.no_grad():return torch.cat([net(x,h) for x,h in zip(X[k].split(256),H[k].split(256))]).numpy()
    def metrics():
        p={k:pred(k) for k in keys}; delta=(p['int1']-p['int0']).reshape(24,32); ratio=delta.mean(1)/td.mean(1)
        return dict(val_clean=float(np.mean((p['val_clean']-y['val_clean'])**2)),val_leak=float(np.mean((p['val_leak']-y['val_leak'])**2)),test_clean=float(np.mean((p['test_clean']-y['test_clean'])**2)),test_leak=float(np.mean((p['test_leak']-y['test_leak'])**2)),clean_excess=float(np.mean((p['test_clean']-T['test_clean'])**2)),train_noise_tracking=float(np.mean((p['train']-T['train'])*(y['train']-T['train']))),recovery=int(((ratio[active]>=.5)&(ratio[active]<=1.5)).sum()),rare_recovery=int(((ratio[rare]>=.5)&(ratio[rare]<=1.5)).sum()),rare_ratio=float(ratio[rare].mean()),null_mse=float(np.mean((delta[beta==0]-td[beta==0])**2)))
    best={}; curve=[]; checkpoints=[]; start=time.perf_counter()
    for epoch in range(1,65):
        net.train()
        for ids in torch.randperm(len(Y),generator=gen).split(128):
            opt.zero_grad(); loss=F.mse_loss(net(X['train'][ids],H['train'][ids]),Y[ids]); loss.backward(); opt.step()
        net.eval()
        row=dict(epoch=epoch,seconds=time.perf_counter()-start)
        for k in ['val_clean','val_leak']:
            v=float(np.mean((pred(k)-y[k])**2)); row[k]=v
            if k not in best or v<best[k][0]:best[k]=(v,epoch,copy.deepcopy(net.state_dict()))
        curve.append(row)
        if epoch in [8,16,32,64]:
            checkpoints.append(dict(epoch=epoch,**metrics()))
            print(sd,shortcut,checkpoints[-1],flush=True)
    selected={}
    for k,(_,epoch,state) in best.items():
        net.load_state_dict(state); selected[k]=dict(epoch=epoch,**metrics())
    return dict(family_sd=sd,shortcut=shortcut,curve=curve,checkpoints=checkpoints,selected=selected,seconds=time.perf_counter()-start)
if __name__=='__main__':
    results=[]
    for sd in [0.,4.]:
        for shortcut in [False,True]:
            results.append(run(sd,shortcut));Path('cnn_results.json').write_text(json.dumps(results,indent=2)+'\n')
            print('SELECTED',sd,shortcut,results[-1]['selected'],flush=True)
