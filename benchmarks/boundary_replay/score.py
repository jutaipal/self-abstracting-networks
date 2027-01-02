"""Locked teacher check and actual packet replay. No threshold tuning here."""
import sys
from pathlib import Path
import numpy as np
from san.hasa.prefix_reader import decode_collection
from san.hasa.prefix_return import direct_record
from . import data, reader, codec, deploy, gate
from .freeze import all_logits,parts

SEEDS = list(range(47001,47100))


def metrics(out,teacher,y):
    z,w = out.astype(float),teacher.astype(float)
    choice,ref = z.argmax(2),w.argmax(2)
    bad = choice!=ref
    correct,ok = choice==y,ref==y
    rows = np.arange(len(y))
    loss = np.logaddexp.reduce(z,axis=2)-z[:,rows,y]
    diff = abs(z-w)
    return dict(changed=int(bad.sum()),per_model=bad.sum(1).tolist(),affected=int(bad.any(0).sum()),
                correct=int(correct.sum()),lost=int((bad & ok).sum()),gained=int((bad & correct).sum()),
                recall=[float(correct[:,y==j].mean()) if (y==j).any() else None for j in range(10)],
                nll=float(loss.mean()), p99=float(np.quantile(loss,.99)),
                high=int((loss>np.log(100)).sum()), max_loss=float(loss.max()),
                max_abs=float(diff.max()),mse=float((diff**2).mean()),
                identical_scores=bool(np.array_equal(z,w)),
                hash=codec.sha(out.tobytes()),choice=choice.tolist())


def audit(active,preview,fine,teacher,perms):
    problem = preview.argmax(2)!=teacher.argmax(2)
    remaining = fine.argmax(2)!=teacher.argmax(2)
    # Shuffle a whole column of routing decisions across all networks together.
    masks = active[:,perms]
    null = np.where(masks,remaining[:,None,:],problem[:,None,:]).sum(axis=(0,2))
    failures = int(np.where(active,remaining,problem).sum())
    return dict(calls=int(active.sum()),called_per_model=active.sum(1).tolist(),
                triggered=int(active.any(1).sum()), misses=int((problem&~active).sum()),
                introduced=int((active&remaining&~problem).sum()),
                found=int((problem&active).sum()),random_changes=null.tolist(),
                rank=(1+int((null<=failures).sum()))/(1+len(SEEDS)),
                mask=np.packbits(active).tobytes().hex())


def references(out,group):
    info = data.fetch(out/(group+'_fit.json.gz'))
    direct = (out/(group+'.bin')).read_bytes()
    assert info['sha']==codec.sha(direct)
    return info,direct,decode_collection(direct)


def bundles(out,group):
    info,direct,nets = references(out,group)
    b = info['book']
    book = dict(fp32=codec.price(direct,codec.common('prefix'),levels=info['pfx_sizes']))
    raw = [direct_record(n) for n in nets]
    book['literal'] = dict(total=6+sum(5+2*len(r.widths)+4*len(r.words) for r in raw))
    archives = {}
    for p in (7,15):
        small,_ = codec.nested(nets,p,p,b)
        book['direct'+str(p)] = codec.price(small,codec.common('direct'))
    for p,f in ((0,23),(7,15),(7,23),(15,23)):
        if p==0 and 'parts' not in info['gates']:
            continue
        kind = 'parts' if p==0 else 'p'+str(p)
        graph,tail = (direct,len(direct)) if p==0 else codec.nested(nets,p,f,b)
        rule = bytes.fromhex(info['part_rule']) if p==0 else b''
        for mode in (('learned','gap','guard') if p and f==23 else ('learned','gap')):
            code = bytes.fromhex(info['gates'][kind]['gap' if mode=='gap' else 'learned']['code'])
            blob = codec.pack(graph,code,rule,mode=='guard')
            name = kind+'_'+str(f)+'_'+mode
            book[name] = codec.price(blob,codec.common(kind),graph=len(graph),
                       detail=tail,splitter=len(blob)-len(graph)-len(rule),rule=len(rule))
            archives[name] = (blob,kind,f,mode)
    return info,nets,book,archives


def evaluate(group,nets,archives,x,y,with_parts):
    teacher = all_logits(nets,x)
    native = np.stack([n.logits(x) for n in nets])
    refs = {23:teacher}
    for p in (7,15):
        refs[p] = all_logits([codec.trim(n,p) for n in nets],x)
    plain = {'native':metrics(native,teacher,y)}
    for p,z in refs.items():
        plain['direct'+str(p)] = metrics(z,teacher,y)
    if with_parts:
        supplied = parts(nets,x)
        plain['parts'] = metrics(codec.part_rule.predict(data.partcode(group),supplied),teacher,y)
    perms = np.stack([np.random.default_rng(i).permutation(len(y)) for i in SEEDS])
    rows = {}
    for name,(blob,kind,f,mode) in archives.items():
        z,m,quick = deploy.execute(blob,x)
        assert np.array_equal(z[m],refs[f][m])
        assert np.array_equal(z[~m],quick[~m])
        if kind=='parts':
            conditional,c,base = deploy.execute(blob,x,supplied)
            assert np.array_equal(c,m) and np.array_equal(conditional,z)
            assert np.array_equal(quick,base)
        else:
            p = int(kind[1:])
            assert np.array_equal(quick,refs[p])
            if mode=='guard':
                for i,net in enumerate(nets):
                    _,radius = reader.forward(codec.trim(net,p),x,p)
                    assert (np.abs(teacher[i].astype(float)-quick[i])<=radius).all()
                assert np.array_equal(z.argmax(2),teacher.argmax(2))
        row = metrics(z,teacher,y)
        row.update(audit(m,quick,refs[f],teacher,perms))
        assert row['changed']==row['misses']+int(((refs[f].argmax(2)!=teacher.argmax(2))&m).sum())
        rows[name] = row
    return dict(n=len(y)*len(nets),images=len(y),labels=y.tolist(),plain=plain,rows=rows)


def run(out):
    for group in data.GROUPS:
        info,nets,book,packets = bundles(out,group)
        d,split = data.data(group)
        assert info['ids']==split['ids']
        x,y = d['test']
        moved,keep = data.variants(x,d)
        results = dict(prices=book,seeds=SEEDS,shift_index=np.where(keep)[0].tolist())
        print(group,book['fp32']['total'],book['direct15']['total'],flush=True)
        for tag,a,l in [('ordinary',x,y),('shift',moved,y[keep])]:
            trial = evaluate(group,nets,packets,a,l,'parts' in info['gates'])
            results[tag] = trial
            print(tag,trial['n'],'direct',[(k,v['changed']) for k,v in trial['plain'].items()],
                  'routes',[(k,r['calls'],r['changed']) for k,r in trial['rows'].items()],flush=True)
        data.save(out/(group+'_score.json.gz'),results)


if __name__=='__main__':
    run(Path(sys.argv[1]))
