"""Paired checks of the frozen fallback on related stimuli, archived independently."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.distance import cdist
from . import data, codec, protected
from .score import references, metrics, audit, SEEDS
from .freeze import all_logits
from .envelope import build

NOISE = 48191


def stimuli(d):
    x,y = d['test']
    pic = x.reshape(-1,8,8)
    left = np.zeros_like(pic)
    left[:,:,:-1] = pic[:,:,1:]
    right = np.zeros_like(pic)
    right[:,:,1:] = pic[:,:,:-1]
    noise = np.clip(x+np.random.default_rng(NOISE).integers(-1,2,x.shape),0,16)
    views = dict(ordinary=x,right=right.reshape(x.shape),left=left.reshape(x.shape),noise=noise)
    ref = np.vstack([v[0] for k,v in d.items() if k!='test'])
    minima = np.stack([cdist(v,ref).min(1) for v in views.values()])
    keep = minima.min(0)>10
    return {k:v[keep] for k,v in views.items()},y[keep],np.where(keep)[0].tolist(),float(minima[:,keep].min())


def evaluate(nets,packets,x,y):
    z = {p:all_logits([codec.trim(m,p) for m in nets],x) for p in (7,11,15,23)}
    whole = z[23]
    perms = np.stack([np.random.default_rng(i).permutation(len(x)) for i in SEEDS])
    delta = np.ptp(whole.astype(float)-z[7],axis=-1)
    record = dict(n=len(nets)*len(x),peak=float(delta.max()),x=codec.sha(x.tobytes()),
                  direct={str(k):metrics(v,whole,y) for k,v in z.items()},rows={})
    for k,(packet,f) in packets.items():
        result,flags,used = protected.run(packet,x)
        assert np.array_equal(result,np.where(flags[...,None],z[f],z[7]))
        assert used==int(flags.any(1).sum())*((codec.direct_record(nets[0]).words.size*(f-7)+7)//8)
        row = metrics(result,whole,y)
        row.update(audit(flags,z[7],z[f],whole,perms),detail_used=used)
        record['rows'][k] = row
    return record


def run(out):
    envelope = json.loads((out/'envelope.json').read_text())
    for group in data.GROUPS:
        info,_,nets = references(out,group)
        packets,prices = build(info,nets,envelope[group])
        d,_ = data.data(group)
        views,y,ids,closest = stimuli(d)
        report = dict(views={},prices=prices,noise_seed=NOISE,seeds=SEEDS,
                      kept=ids,closest=closest,labels=y.tolist())
        print(group,len(y),{k:v['total'] for k,v in prices.items()},flush=True)
        for k,x in views.items():
            item = evaluate(nets,packets,x,y)
            report['views'][k] = item
            t = item['direct']['23']
            print(k,[r['changed'] for r in item['direct'].values()],
                  [(n,r['calls'],r['changed'],round(r['nll']-t['nll'],6))
                   for n,r in item['rows'].items()],flush=True)
        data.save(out/(group+'_stress.json.gz'),report)


if __name__=='__main__':
    run(Path(sys.argv[1]))
