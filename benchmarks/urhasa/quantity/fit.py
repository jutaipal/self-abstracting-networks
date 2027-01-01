"""Train without constructing any test examples. Save selected checkpoints separately."""
import argparse
import hashlib
import json
import math
import resource
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from terrain import SEEDS, VOCAB, SEEN, rows, digest

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
EPOCHS, BATCH = 20, 96
KINDS = ('standard','no_position','standard_null')


class Encoder(nn.Module):
    def __init__(self, positions):
        super().__init__()
        self.embed = nn.Embedding(VOCAB+2,32,padding_idx=VOCAB+1)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(
            32,4,64,dropout=0.0,activation='gelu',batch_first=True) for _ in range(2)])
        self.readout = nn.Linear(32,3)
        t = torch.arange(64)[:,None]*torch.exp(-math.log(10000)*torch.arange(16)/16)
        pos = torch.stack((t.sin(),t.cos()),-1).flatten(1)
        self.register_buffer('pos',pos if positions else torch.zeros_like(pos))

    def forward(self, x):
        h = self.embed(x) + self.pos[:x.size(1)]
        for layer in self.layers:
            h = layer(h,src_key_padding_mask=x.eq(VOCAB+1))
        return self.readout(h[:,0])


def encode(x):
    width = max(map(len,x))
    return torch.tensor([[VOCAB,*s,*([VOCAB+1]*(width-len(s)))] for s in x])


@torch.no_grad()
def outputs(model,x):
    model.eval()
    # Same computational path at every length.
    return torch.cat([model(t) for t in x.split(BATCH)])


def state_hash(state):
    h = hashlib.sha256()
    for name,t in sorted(state.items()):
        h.update(name.encode()+t.cpu().numpy().tobytes())
    return h.hexdigest()


def fit(seed,kind,cache,training=None):
    start = time.perf_counter()
    torch.manual_seed(seed)
    world = 'null' if kind=='standard_null' else 'true'
    x,y,g = rows(seed,'train',world) if training is None else training
    v,w,d = rows(seed,'valid',world)
    hashes = [digest(x,y),digest(v,w)]
    x,y,v,w = encode(x),torch.tensor(y),encode(v),torch.tensor(w)
    model = Encoder(kind!='no_position')
    opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    steps = math.ceil(len(x)/BATCH)
    history, best = [], float('inf')
    loss = nn.CrossEntropyLoss()
    for e in range(EPOCHS):
        model.train()
        nll, acc = 0., 0
        for j,ix in enumerate(torch.randperm(len(x)).split(BATCH)):
            t = (e*steps+j+1)/steps
            lr = .003*(t/2 if t<2 else .05+.95*(1+math.cos(math.pi*(t-2)/(EPOCHS-2)))/2)
            opt.param_groups[0]['lr'] = lr
            opt.zero_grad(set_to_none=True)
            logits = model(x[ix])
            value = loss(logits,y[ix])
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            nll += value.item()*len(ix)
            acc += int((logits.argmax(1)==y[ix]).sum())
        z = outputs(model,v)
        score = loss(z,w).item()
        ok = (z.argmax(1)==w).numpy().reshape(-1,len(SEEN))
        prob = z.softmax(1)
        conf = prob.amax(1).numpy()
        history.append(dict(epoch=e+1, lr=lr, train_nll=nll/len(x),train_online=acc/len(x),
            valid_nll=score, accuracy=ok.mean(), gap1=ok[abs(d)==1].mean(),
            tie=ok[d==0].mean(), both=ok[d!=0,:2].all(1).mean(),
            confident_wrong=((conf>=.9)&~ok.ravel()).mean(),
            brier=float(((prob-nn.functional.one_hot(w,3))**2).sum(1).mean())))
        if score < best:
            best, epoch = score, e+1
            state = {k:t.detach().clone() for k,t in model.state_dict().items()}
    dest = cache/f'{seed}_{kind}.pt'
    torch.save(state,dest)
    return dict(seed=seed,model=kind,epoch=epoch,history=history,sha256=state_hash(state),
                training_hashes=hashes,trainable=sum(p.numel() for p in model.parameters()),
                seconds=time.perf_counter()-start,max_rss_kib=resource.getrusage(0).ru_maxrss,
                torch=torch.__version__, numpy=np.__version__)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cache', type=Path)
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--replay',action='store_true')
    args = p.parse_args()
    args.cache.mkdir(exist_ok=True,parents=True)
    args.out.mkdir(exist_ok=True,parents=True)
    for seed in SEEDS:
        for kind in KINDS:
            r = fit(seed,kind,args.cache)
            out = args.out/f'{seed}_{kind}.json'
            if args.replay:
                original = json.loads(out.read_text())
                assert all(original[k]==r[k] for k in r if k not in ('seconds','max_rss_kib'))
                print("Identical training replay",kind,seed,r['sha256'])
                break
            out.write_text(json.dumps(r,indent=1)+'\n')
            print(seed,kind,r['epoch'],r['history'][r['epoch']-1]['accuracy'],round(r['seconds'],2))
        if args.replay:
            break
