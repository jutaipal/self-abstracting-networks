"""Frozen evaluation. The learner never sees a dictionary or the held-out strings."""
import gzip
import json
from itertools import product
from math import log
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from world import (ASK, SEEDS, PANELS, lists, audit, dataset, code, digest, target, spell)
from neural import DEST, SEP, EOS, START_Y, PAD, BATCH, encoded, load
from san.hasa.urhasa.induction import induce, suggest
from world import answer_extra

NUM = (0,1,8,9)
CAT = (2,3,4,5,6,7,10,11,12,13)
LIMIT = 12


def frozen(seed,r):
    pairs = dataset(seed,'train',r)
    spec = json.loads((DEST/f'{seed}_{r}_rules.json').read_text())
    tag = 'observed'
    if r==3:
        assert json.loads(json.dumps(suggest(pairs)))==spec['selection']['queries']
        extra = list(map(tuple,spec['selection']['extra']))
        pairs += answer_extra(seed,r,extra)
        tag = 'acquired'
    else:
        assert digest(pairs)==json.loads((DEST/f'{seed}_fit.json').read_text())['train_hash']
    assert digest(pairs)==spec[tag]['hash']
    model,status = induce(pairs)
    assert status=='ok' and json.loads(json.dumps(model.describe()))==spec[tag]['program']
    return model


@torch.no_grad()
def greedy(m,inputs):
    # No true answer token or true output length is available during decoding.
    result = []
    for start in range(0,len(inputs),BATCH):
        batch = inputs[start:start+BATCH]
        lengths = torch.tensor(list(map(len,batch)))
        buf = torch.full((len(batch),int(lengths.max())+LIMIT+1),PAD)
        for j,x in enumerate(batch):
            buf[j,:len(x)+1]=torch.tensor((*x,SEP))
        active = torch.arange(len(batch))
        tokens = [[] for _ in batch]
        conf = np.ones(len(batch))
        for step in range(LIMIT):
            positions = lengths[active]+step
            out = m(buf[active,:int(positions.max())+1])
            prob = out[torch.arange(len(active)),positions].double().softmax(-1)
            top,z = prob.max(-1)
            conf[active.numpy()] *= top.numpy()
            for i,t in zip(active.tolist(),z.tolist()):
                tokens[i].append(t)
            buf[active,positions+1] = z+START_Y
            active = active[z!=EOS]
            if not len(active):
                break
        for ts,p in zip(tokens,conf):
            result.append((tuple(ts[:-1]) if ts[-1]==EOS else tuple(ts)+(-1,),float(p)))
    return result


@torch.no_grad()
def neural_scores(m,examples):
    pred = greedy(m,[x for x,_ in examples])
    xx,yy = encoded(examples)
    logits = torch.cat([m(a) for a in xx.split(BATCH)])
    loss = F.cross_entropy(logits.transpose(1,2).double(),yy,reduction='none')
    return [a for a,b in pred],[b for a,b in pred],loss.sum(1).tolist()


def independent_oracle(seed,r,x):
    t,digits,l,backward = code(seed,r)
    inv = {v:k for k,v in t.items()}
    s = ''.join(inv[k] for k in x)
    a,b = s.count('X'),s.count('Y')
    if (s.count('E')+s.count('F'))%2:
        a,b = b,a
    if 'U' in s or 'V' in s:
        n = a if 'U' in s else b
        word = tuple(digits[int(v)] for v in np.base_repr(n,base=r))
        return word[::-1] if backward else word
    if 'B' in s or 'D' in s:
        a,b = b,a
    return (l[2 if a==b else int(a<b)],)


def score(pred,y,gaps,confidence=None,nll=None):
    k = len(ASK)
    valid = np.array([a is not None for a in pred]).reshape(-1,k)
    ok = np.array([a==b for a,b in zip(pred,y)]).reshape(-1,k)
    nz = gaps!=0
    single = ok[nz][:,NUM]
    both = single.all(1)
    covered = valid.sum()
    z = dict(n=int(nz.sum()),hits=int(both.sum()),joint=both.mean(),
             accuracy=ok.mean(),coverage=valid.mean(),
             answered=float(ok.sum()/covered) if covered else None,
             false_emissions=int((~ok&valid).sum()),
             base_numeric=ok[:,:2].mean(),reverse_numeric=ok[:,8:10].mean(),
             reversed_both=single[:,2:].all(1).mean(),
             base_both=single[:,:2].all(1).mean(),
             double_numeric=ok[:,14:16].mean(),per_prompt=ok.mean(0).tolist(),
             numeric_pair_given_base=float(both.sum()/single[:,:2].all(1).sum())
                 if single[:,:2].all(1).any() else None,
             comparison=ok[:,CAT].mean(),comparison_coverage=valid[:,CAT].mean(),
             seen_comparison=ok[:,2:8].mean(),
             reverse_comparison=ok[:,10:12].mean(),
             reversed_joint=(ok[nz][:,[3,4]]&ok[nz][:,[10,11]]).mean(),
             double_comparison=(ok[nz][:,[6,7]]&ok[nz][:,[12,13]]).mean(),
             ties=ok[~nz].mean(),gap1=ok[abs(gaps)==1].mean())
    if confidence is not None:
        p = np.array(confidence)
        errors = ~ok.ravel()
        # Brier for the event that the greedy full word is correct.
        bins = np.minimum((10*p).astype(int),9)
        z.update(nll_word=np.mean(nll),brier_correct=np.mean((ok.ravel()-p)**2),
                 ece=sum(abs((ok.ravel()-p)[bins==j].sum()) for j in range(10))/len(p),
                 high_confidence_error=(errors&(p>=.9)).mean(),
                 unterminated=sum(-1 in a for a in pred))
    return z


def panel(seed,r,tag,program,net=None):
    examples = dataset(seed,tag,r)
    x,y = zip(*examples)
    g = np.array([w.count('X')-w.count('Y') for w in lists(seed,tag,r)])
    oracle = [independent_oracle(seed,r,a) for a in x]
    assert list(y)==oracle
    raw = dict(y=y,gaps=g.tolist(),input_hash=digest(examples))
    record = {}
    for name in ('writer','lookup','direct','oracle','transformer'):
        if name=='transformer' and net is None:
            continue
        start = perf_counter()
        conf,loss = None,None
        if name=='transformer':
            answers,conf,loss = neural_scores(net,examples)
            raw.update(confidence=conf,nll=loss)
        elif name=='oracle':
            answers = oracle
        else:
            answers = [program.predict(a,name) for a in x]
        elapsed = perf_counter()-start
        raw[name] = answers
        record[name] = score(answers,y,g,conf,loss)
        if name!='oracle':
            record[name]['seconds'] = elapsed
    assert dataset(seed,'train',r)==dataset(seed,'train',r,'counter')
    counter = dataset(seed,tag,r,'counter')
    record['counter_joint'] = score(raw['writer'],[v for _,v in counter],g)['joint']
    return record,raw


def stress(seed,r,m):
    t,d,l,b = code(seed,r)
    # Actual sequences at and around long carries. No precomputed input counts.
    trials = []
    for n in ((31,32,63,64,127,128,255,256,1023,1024,4096) if r==2
              else (26,27,80,81,242,243,728,729,2186,2187)):
        v = (t['X'],)*n+(t['Y'],)*(n-1)
        trials.append(dict(n=n,rows=[]))
        for q in ('U','V','EU','FV','EB','FC'):
            truth = target(q,n,n-1,d,l,b)
            response = m.predict(tuple(t[w] for w in q)+v)
            trials[-1]['rows'].append((q,truth,response))
    return trials


def paired(effects):
    return sum(abs(np.dot(s,effects))>=abs(sum(effects))-1.e-12
               for s in product((-1,1),repeat=len(effects)))/2**len(effects)


def main():
    models = {(s,r):frozen(s,r) for s,r in product(SEEDS,(2,3))}
    nets = {s:load(s) for s in SEEDS}
    summary = {}
    for r in (2,3):
        for s in SEEDS:
            m = models[s,r]
            row = {'audit':audit(s,r),'panels':{},'code':code(s,r)}
            dump = {}
            for p in PANELS if r==2 else ('far36',):
                metrics,raw = panel(s,r,p,m,nets[s] if r==2 else None)
                row['panels'][p],dump[p] = metrics,raw
                summary.setdefault(str(r)+'_'+p,[]).append(metrics)
                print(r,s,p,[(k,round(z['joint'],4),round(z['comparison'],4))
                             for k,z in metrics.items() if isinstance(z,dict)])
            dump['long'] = stress(s,r,m)
            for j,name in [(4,'long_numeric'),(6,'long_all')]:
                values = [v==w for a in dump['long'] for _,v,w in a['rows'][:j]]
                row[name] = [sum(values),len(values)]
            (DEST/f'{s}_{r}_raw.json.gz').write_bytes(gzip.compress(
                json.dumps(dump,allow_nan=False).encode(),mtime=0))
            (DEST/f'{s}_{r}_metrics.json').write_text(json.dumps(row,indent=1,allow_nan=False)+'\n')
    totals = {}
    for panel_id,rows in summary.items():
        totals[panel_id] = {}
        for k in rows[0]:
            if k=='counter_joint':
                totals[panel_id][k] = np.mean([z[k] for z in rows])
                continue
            mean = {}
            for key in rows[0][k]:
                values = [z[k][key] for z in rows if z[k][key] is not None]
                mean[key] = np.mean(values,axis=0).tolist() if values else None
            mean['total'] = [sum(z[k][key] for z in rows) for key in ('hits','n')]
            totals[panel_id][k] = mean
    effects = [r['writer']['joint']-r['transformer']['joint'] for r in summary['2_new20']]
    report = dict(panels=totals,paired_effects=effects,p=paired(effects))
    (DEST/'summary.json').write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')
    print('primary',effects,paired(effects))


if __name__=='__main__':
    main()
