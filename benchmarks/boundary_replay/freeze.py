"""Write the full graph, fitted gates and audit trail before test evaluation."""
import sys
from pathlib import Path
import numpy as np
from san.hasa.prefix_return import direct_record
from . import data, codec, reader, deploy, induce
from .data import GROUPS, save


def all_logits(nets,x):
    return np.stack([reader.forward(net,x)[0] for net in nets])


def parts(nets,x):
    i,j = np.indices((8,8))
    m = ((abs(i-3.5)<2)&(abs(j-3.5)<2)).ravel()
    return np.stack([all_logits(nets,x*a) for a in (m,~m)],2)


def prepare(out,group):
    sets,meta = data.data(group)
    nets = data.original(group,sets,meta)
    direct,sizes = codec.prefix(nets)
    b = int(np.argmin(sizes))
    (out/(group+'.bin')).write_bytes(direct)
    meta.update(pfx_sizes=sizes,book=b,sha=codec.sha(direct))
    for net in nets:
        u = direct_record(net).words
        assert ((u & 0x7fffffff)==0).sum()==(((u>>23)&255)==0).sum()
        assert net.divisor==16 and max(w.shape[0] for w in net.weights)<256
    xs = [sets[key][0] for key in ('donor_train','donor_validation')]
    truth = [all_logits(nets,x) for x in xs]
    previews = {}
    if group!='fresh':
        rule = data.partcode(group)
        previews['parts'] = [codec.part_rule.predict(rule,parts(nets,x)) for x in xs]
        meta['part_rule'] = rule.hex()
    for p in [7,15]:
        base = [codec.trim(net,p) for net in nets]
        previews['p'+str(p)] = [all_logits(base,x) for x in xs]
    meta['gates'] = {}
    for kind,vals in previews.items():
        train,cal = zip(vals,truth,strict=True)
        fit = induce.learn(train,cal,kind)
        meta['gates'][kind] = fit
        print(group,kind,fit['learned']['term'],fit['learned']['cal'],flush=True)
    save(out/(group+'_fit.json.gz'),meta)


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    for group in GROUPS:
        prepare(out,group)


if __name__=='__main__':
    run(Path(sys.argv[1]))
