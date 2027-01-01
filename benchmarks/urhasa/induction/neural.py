"""Causal transformer. Predict a variable-length word autoregressively after SEP."""
import hashlib
import json
import math
from pathlib import Path
import resource
import time

import numpy as np
import torch
from torch import nn

from world import SEEDS,dataset,digest

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
SEP, START_Y, EOS, PAD = 11,12,5,18
BATCH,EPOCHS = 96,20
DEST = Path('results')


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(PAD+1,32,padding_idx=PAD)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(32,4,64,dropout=0.,activation='gelu',batch_first=True)
            for _ in range(2)])
        self.head = nn.Linear(32,EOS+1)
        t = torch.arange(80)[:,None]*torch.exp(-math.log(10000)*torch.arange(16)/16)
        self.register_buffer('pos',torch.stack((t.sin(),t.cos()),-1).flatten(1))
        self.register_buffer('mask',torch.ones(80,80,dtype=torch.bool).triu(1))

    def forward(self,x):
        n = x.size(1)
        h = self.embed(x)+self.pos[:n]
        # Padding always follows scored positions, hence is masked by causality.
        for layer in self.layers:
            h = layer(h,src_mask=self.mask[:n,:n],is_causal=True)
        return self.head(h)


def encoded(pairs):
    n = max(len(x)+len(y)+1 for x,y in pairs)
    a = torch.full((len(pairs),n),PAD)
    b = torch.full_like(a,-100)
    for i,(x,y) in enumerate(pairs):
        k = len(x)+len(y)+1
        a[i,:k] = torch.tensor((*x,SEP,*(START_Y+t for t in y)))
        b[i,len(x):k] = torch.tensor((*y,EOS))
    return a,b


def sha(m):
    h = hashlib.sha256()
    for name,x in sorted(m.state_dict().items()):
        h.update(name.encode()+x.numpy().tobytes())
    return h.hexdigest()


def load(seed):
    m = Decoder()
    with np.load(DEST/f'{seed}.npz',allow_pickle=False) as z:
        m.load_state_dict({k:torch.from_numpy(z[k]) for k in z})
    assert sha(m)==json.loads((DEST/f'{seed}_fit.json').read_text())['sha']
    return m.eval()


def train(seed,replay=False):
    start = time.perf_counter()
    torch.manual_seed(seed)
    pairs = dataset(seed,'train')
    x,y = encoded(pairs)
    v,w = encoded(dataset(seed,'valid'))
    model = Decoder()
    opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    steps = math.ceil(len(x)/BATCH)
    hist,best = [],float('inf')
    ce = nn.CrossEntropyLoss()
    for e in range(EPOCHS):
        model.train()
        online,count = 0,0
        for j,ix in enumerate(torch.randperm(len(x)).split(BATCH)):
            t = (e*steps+j+1)/steps
            lr = .003*(t/2 if t<2 else .05+.95*(1+math.cos(math.pi*(t-2)/(EPOCHS-2)))/2)
            opt.param_groups[0]['lr'] = lr
            opt.zero_grad(set_to_none=True)
            logits = model(x[ix])
            loss = ce(logits.flatten(0,1),y[ix].flatten())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            n = int((y[ix]!=-100).sum())
            online += loss.item()*n
            count += n
        model.eval()
        with torch.no_grad():
            z = torch.cat([model(a) for a in v.split(BATCH)])
            value = ce(z.flatten(0,1),w.flatten()).item()
            ok = ((z.argmax(-1)==w)|(w==-100)).all(1).reshape(-1,8).double()
            hist.append(dict(epoch=e+1,lr=lr,train_nll=online/count,validation_nll=value,
                             exact=float(ok.mean()),numeric=float(ok[:,:2].mean()),
                             categorical=float(ok[:,2:].mean())))
            if value<best:
                epoch,best = e+1,value
                state = {k:t.clone() for k,t in model.state_dict().items()}
    model.load_state_dict(state)
    fit = dict(seed=seed,n=len(x),train_hash=digest(pairs),sha=sha(model),epoch=epoch,
               parameters=sum(a.numel() for a in model.parameters()),history=hist,
               torch=torch.__version__,numpy=np.__version__,seconds=time.perf_counter()-start,
               rss_kib=resource.getrusage(0).ru_maxrss)
    path = DEST/f'{seed}_fit.json'
    if replay:
        old = json.loads(path.read_text())
        assert all(fit[k]==old[k] for k in old if k not in ('rss_kib','seconds'))
        print('identical replay',seed,fit['sha'])
    else:
        path.write_text(json.dumps(fit,indent=1)+'\n')
        np.savez_compressed(DEST/f'{seed}.npz',**{k:t.numpy() for k,t in state.items()})
        print(seed,epoch,hist[epoch-1],round(fit['seconds'],2))


if __name__=='__main__':
    for seed in SEEDS:
        train(seed)
    train(SEEDS[0],True)
