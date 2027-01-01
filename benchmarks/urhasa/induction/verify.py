"""Post-fit verification using the evaluator's dictionary. Never imported for fitting."""
from itertools import product
import json
import gzip
from collections import Counter
import hashlib

import numpy as np

from world import ASK,SEEDS,PANELS,code,dataset,answer_extra
from score import frozen,score,DEST
from san.hasa.urhasa.induction import induce


def verify_operations(seed,r,m):
    t,d,l,lsf = code(seed,r)
    slots = {t['U']:t['X'],t['V']:t['Y']}
    assert set(m.initial)==slots.keys()
    assert set(m.roles)==set(t.values())-{t['X'],t['Y'],t['Z']}
    assert all(z==(d[0],) for z in m.initial.values())
    checked = 0
    for (slot,symbol),options in m.rules.items():
        for f in options:
            if symbol!=slots[slot]:
                assert f.end=={0:()}
                assert f.steps=={(0,c):(0,c) for c in d}
            else:
                assert f.reverse!=lsf
                assert f.end=={0:(d[1],),1:()}
                # State 0 carries a unit. State 1 leaves the suffix intact.
                for i,digit in enumerate(d):
                    assert f.steps[0,digit]==(int(i+1<r),d[(i+1)%r])
                    assert f.steps[1,digit]==(1,digit)
            checked += len(f.steps)
    # Decode only after fitting. The chosen reference may ask for either side.
    ref = min('ABCD',key=lambda q:t[q])
    for q in 'ABCDEF':
        term = m.writer.rules[f'op_{t[q]}']
        want_flip = q in 'EF' or ((q in 'AC')!=(ref in 'AC'))
        if want_flip:
            assert term[1]==0
            assert m.edits[term[0]]=={t['X']:t['Y'],t['Y']:t['X'],t['Z']:t['Z']}
        else:
            assert term==0
    # Exhaustively check each possible categorical state and incoming column.
    def matches(a):
        if a.initial!=(l[2],) or a.pad!=d[0] or a.left==lsf:
            return False
        low_first = a.reverse!=lsf
        for (old,col),v in a.steps.items():
            values = dict(zip(m.initial,map(d.index,col)))
            x,y = values[t['U']],values[t['V']]
            if ref in 'BD':
                x,y = y,x
            if x==y or (not low_first and old!=(l[2],)):
                expected = old
            else:
                expected = (l[int(x<y)],)
            if expected!=v:
                return False
        return len(a.steps)==3*r*r
    return dict(rewrite_cells=checked,states_verified=True,
                readouts=len(m.outputs),universal_readouts=sum(matches(f) for f in m.outputs))


def audit_raw(s,r):
    raw = json.loads(gzip.decompress((DEST/f'{s}_{r}_raw.json.gz').read_bytes()))
    metrics = json.loads((DEST/f'{s}_{r}_metrics.json').read_text())
    for p in PANELS if r==2 else ('far36',):
        v = raw[p]
        y = [list(b) for a,b in dataset(s,p,r)]
        assert y==v['y'] and v['oracle']==y
        for k,row in metrics['panels'][p].items():
            if not isinstance(row,dict):
                continue
            opts = (v['confidence'],v['nll']) if k=='transformer' else ()
            calc = score(v[k],y,np.array(v['gaps']),*opts)
            assert all(row[field]==value for field,value in calc.items())
            independent = []
            for i,gap in enumerate(v['gaps']):
                if gap:
                    j = i*len(ASK)
                    independent.append(all(v[k][j+c]==y[j+c] for c in (0,1,8,9)))
            assert (sum(independent),len(independent))==(row['hits'],row['n'])
    return {str(q['n']):[int(x==y) for _,x,y in q['rows']] for q in raw['long']}


def verify():
    cert = {}
    for r,s in product((2,3),SEEDS):
        m = frozen(s,r)
        log = dict(original=verify_operations(s,r,m),stress=audit_raw(s,r))
        if r==3:
            acquisition = json.loads((DEST/f'{s}_3_rules.json').read_text())
            rec = json.loads((DEST/f'{s}_challenge.json').read_text())
            for k in ('selected','matched'):
                extra = [*acquisition['selection']['extra'],*rec['choice'][k][2:4]]
                new,status = induce(dataset(s,'train',r)+answer_extra(s,r,map(tuple,extra)))
                assert json.loads(json.dumps(new.describe()))==rec[k]['program']
                log[k] = verify_operations(s,r,new)
            # The matched control saw one block of size 18. Also audit only >18.
            strict = [z for z in rec['test'] if min(z[0].count('X'),z[0].count('Y'))>18]
            log['strict'] = {name:[sum(z[j]==z[2] for z in strict),len(strict)]
                             for j,name in enumerate(rec['order'],3)}
        final = log['selected' if r==3 else 'original']
        assert final['readouts']==final['universal_readouts']
        cert[f'{s}_{r}'] = log
        if s==SEEDS[0]:
            print(r,log)
    (DEST/'certificates.json').write_text(json.dumps(cert,indent=1)+'\n')
    files = sorted(p for p in DEST.iterdir() if p.suffix in ('.gz','.json','.npz'))
    (DEST/'SHA256SUMS').write_text(''.join(
        hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p)+'\n' for p in files))


if __name__=='__main__':
    verify()
