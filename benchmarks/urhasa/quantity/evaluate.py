"""Locked scoring. Never select models, signs or hyperparameters here."""
import argparse
import json
import platform
from itertools import product
from pathlib import Path

import torch
import numpy as np

from terrain import ASK, SEEDS, SEEN, PAIRS, PANELS, rows, audit, grammar, digest
from fit import KINDS, Encoder, outputs, encode, state_hash
from freeze import features
from san.hasa.urhasa.quantity import learn

DEST = Path('results')


def onehot(values):
    return np.asarray([np.eye(3)[v] if v is not None else np.full(3,1/3)
                       for v in values])


def models(seed,cache):
    xf,yf,_ = rows(seed,'train')
    rec = json.loads((DEST/f'{seed}_program.json').read_text())
    assert rec['hash']==digest(xf,yf)
    f,stats = learn(xf,yf)
    assert json.loads(json.dumps(f.describe()))==rec['writer']['program']
    direct,_ = learn(xf,yf,bridge=False)
    base = np.arange(len(yf)).reshape(-1,len(SEEN))[:,:4].ravel()
    reduced,_ = learn([xf[i] for i in base],yf[base])
    nets = {}
    for k in KINDS:
        record = json.loads((DEST/f'{seed}_{k}.json').read_text())
        if k!='standard_null':
            assert record['training_hashes'][0]==rec['hash']
        state = torch.load(cache/f'{seed}_{k}.pt',weights_only=True,map_location='cpu')
        assert state_hash(state)==record['sha256']
        model = Encoder(k!='no_position')
        model.load_state_dict(state)
        nets[k] = model
    def predict(x):
        data = encode(x)
        p = {k:outputs(m,data).double().softmax(1).numpy() for k,m in nets.items()}
        p['writer'] = onehot([f.predict(r) for r in x])
        p['direct'] = onehot([direct.predict(r,'direct') for r in x])
        p['lookup'] = onehot([direct.predict(r,'lookup') for r in x])
        p['ungrounded'] = onehot([reduced.predict(r) for r in x])
        feat = features(x)
        logits = np.c_[feat,np.ones(len(x))]@np.array(rec['ridge'])
        z = np.exp(logits-logits.max(1,keepdims=True))
        p['ridge'] = z/z.sum(1,keepdims=True)
        # No extra training. Strip all but the final operator. Act on the
        # standard model's probabilities with inferred prefix permutations.
        inner, maps = [], []
        for seq in x:
            op = [t for t in seq if t in direct.roles]
            b = tuple(t for t in seq if t not in direct.roles)
            inner.append((op[-1],)+b)
            m = list(range(3))
            for t in reversed(op[:-1]):
                m = [direct.actions[t][i] for i in m]
            maps.append(np.argsort(m))
        out = outputs(nets['standard'],encode(inner)).double().softmax(1).numpy()
        p['hybrid'] = np.take_along_axis(out,np.array(maps),axis=1)
        return p
    return predict,f


def oracle(seed,x):
    tok,labels = grammar(seed)
    ans = []
    for seq in x:
        gap = seq.count(tok['X'])-seq.count(tok['Y'])
        if tok['B'] in seq or tok['D'] in seq:
            gap = -gap
        if (seq.count(tok['E'])+seq.count(tok['F']))%2:
            gap = -gap
        ans.append(labels[0 if gap>0 else 1 if gap<0 else 2])
    return onehot(ans)


def auc(y,x):
    if y.all() or not y.any():
        return None
    _,ix,n = np.unique(x,return_inverse=True,return_counts=True)
    r = (n.cumsum()-(n-1)/2)[ix]
    k = int(y.sum())
    return float((r[y].sum()-k*(k+1)/2)/(k*(len(y)-k)))


def call(p):
    pred = p.argmax(-1)
    pred[(p.max(-1)==p.min(-1))] = -1
    return pred


def metrics(p,p_rev,y,g,labels):
    # List-major, question-minor. Zero coverage costs a miss.
    yh = call(p)
    covered = yh!=-1
    ok = yh==y
    conf = p.max(1)
    truth = p[np.arange(len(y)),y]
    bins = np.minimum((10*conf).astype(int),9)
    tail = (~ok)&(conf>=.9)
    flipped = ((y==labels[0])&(yh==labels[1]))|((y==labels[1])&(yh==labels[0]))
    d = ok.reshape(-1,len(ASK))
    a = yh.reshape(d.shape)
    c = covered.reshape(d.shape)
    nonsame = g!=0
    groups = np.repeat(abs(g),len(ASK))
    result = dict(accuracy=ok.mean(),coverage=covered.mean(),
        answered=ok[covered].mean() if covered.any() else None,
        nll=-np.log(truth.clip(1.e-12,1)).mean(),
        brier=np.square(p-np.eye(3)[y]).sum(1).mean(),
        ece=sum(abs((ok-conf)[bins==j].sum()) for j in range(10))/len(ok),
        gap1=d[abs(g)==1].mean(),ties=d[~nonsame].mean(),
        nontie=d[nonsame].mean(),by_query=d.mean(0).tolist(),
        seen=d[:,:6].mean(),novel_only=d[:,6:8].mean(),
        novel_nontie=d[nonsame,6:8].mean(),base_nontie=d[nonsame,1:3].mean(),
        novel_both=d[nonsame,6:8].all(1).mean(),
        double_only=d[:,8:10].mean(),gap6=d[abs(g)==6].mean() if max(abs(g))>=6 else None,
        order_change=(yh!=call(p_rev)).mean(),reversed_accuracy=(call(p_rev)==y).mean(),
        wrong_sign=flipped[groups!=0].mean(),catastrophic=tail.mean(),
        resistance=1-tail.mean(),worst_gap_resistance=min(1-tail[groups==i].mean() for i in set(groups)),
        severity=(1-truth[tail]).mean() if tail.any() else None,
        q99_error=np.quantile(1-truth,.99),cat_uncertainty_auc=auc(tail,1-conf),
        error_uncertainty_auc=auc(~ok,1-conf))
    # Reversal must really exchange alternatives. A switch to tie fails.
    for name,pairs in PAIRS.items():
        i,j = np.array(pairs).T
        result[name+'_joint'] = (d[:,i]&d[:,j])[nonsame].mean()
        result[name+'_flip'] = ((a[:,i]!=a[:,j])&(a[:,i]!=labels[2])&
                                (a[:,j]!=labels[2])&c[:,i]&c[:,j])[nonsame].mean()
        result[name+'_given_base'] = ((d[:,i]&d[:,j])[nonsame].sum()/d[nonsame][:,i].sum()
                                      if d[nonsame][:,i].any() else None)
    return result


def evaluate(seed,model):
    predict,f = model
    tok,lab = grammar(seed)
    summary = {'audit':audit(seed),'grammar':[tok,lab],'panels':{}}
    dump = {}
    for panel in PANELS:
        x,y,g = rows(seed,panel)
        xr,yr,gr = rows(seed,panel,reverse=True)
        assert np.array_equal(y,yr)
        prob,rev = predict(x),predict(xr)
        prob['oracle'],rev['oracle'] = oracle(seed,x),oracle(seed,xr)
        assert np.array_equal(call(prob['oracle']),y)
        scores = np.array([f.score(tuple(t for t in s if t not in f.roles)) for s in x])
        assert np.array_equal(scores,f.weights[tok['X']]*np.repeat(g,len(ASK)))
        dump.update({panel+'_gap':g,panel+'_y':y,panel+'_internal':scores})
        summary['panels'][panel] = {}
        for name,p in prob.items():
            assert np.allclose(p.sum(1),1) and np.all(p>=0)
            summary['panels'][panel][name] = metrics(p,rev[name],y,g,lab)
            dump[panel+'_'+name] = p
            dump[panel+'_'+name+'_reversed'] = rev[name]
    summary['translations'] = {q:f.program(tuple(tok[t] for t in q)) for q in ASK}
    x,y,g = rows(seed,'new20','counter')
    assert np.array_equal(rows(seed,'train','counter')[1],rows(seed,'train')[1])
    assert np.array_equal(rows(seed,'valid','counter')[1],rows(seed,'valid')[1])
    counter = dump["new20_writer"]
    summary["counter_novel_joint"] = metrics(counter,counter,y,g,lab)['novel_joint']
    np.savez_compressed(DEST/f'{seed}_raw.npz',**dump)
    return summary


def paired(d):
    return sum(abs(np.dot(d,s))>=abs(sum(d))-1.e-12 for s in product([-1,1],repeat=len(d)))/2**len(d)


def aggregate(details):
    result = {}
    for panel in PANELS:
        all_seed = [v['panels'][panel] for v in details.values()]
        result[panel] = {}
        for method in all_seed[0]:
            means = {}
            for key in all_seed[0][method]:
                vals = [s[method][key] for s in all_seed if s[method][key] is not None]
                means[key] = np.mean(vals,axis=0).tolist() if vals else None
            result[panel][method] = means
    d = [v['panels']['new20']['writer']['novel_joint']-
         v['panels']['new20']['standard']['novel_joint'] for v in details.values()]
    return dict(mean=result,paired_differences=d,two_sided_p=paired(d),
                python=platform.python_version(),torch=torch.__version__,numpy=np.__version__)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('cache',type=Path)
    args = parser.parse_args()
    # All train records, writer fits and selected checkpoints exist before scoring.
    frozen = {seed:models(seed,args.cache) for seed in SEEDS}
    details = {}
    for seed in SEEDS:
        details[seed] = evaluate(seed,frozen[seed])
        (DEST/f'{seed}_metrics.json').write_text(json.dumps(details[seed],indent=1,allow_nan=False)+'\n')
    out = aggregate(details)
    (DEST/'summary.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    print(out['paired_differences'],out['two_sided_p'])
    for panel,s in out['mean'].items():
        print(panel,'seen, direct_joint, grounded_joint, novel_only, novel_joint, novel_flip, double_joint, gap1, ties')
        for method,r in s.items():
            print(method,*(round(r[k],4) for k in 'seen direct_joint grounded_joint novel_only novel_joint novel_flip double_joint gap1 ties'.split()))
