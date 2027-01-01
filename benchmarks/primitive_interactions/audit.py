"""Pure replay of the saved SC scores, with a second, post-fit family tariff.

No third-party dependencies. No model training. Python 3.11+.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

BANK = 'QHLFGT'
MASKS = range(64)
CODES = ('macro','mask','expr','weights')
ROOT = Path(sys.argv[1] if len(sys.argv)>1 else 'upstream')
DIGEST = Path(__file__).with_name('INPUTS')
for line in DIGEST.read_text().splitlines():
    want,name = line.split()
    if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=want:
        raise ValueError(name)


def read(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f,delimiter='\t'))


def save(name,rows):
    with open(name+'.tsv','w') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def label(m):
    return ''.join(k for i,k in enumerate(BANK) if m&(1<<i)) or 'raw'


language = read('language.tsv')
assert ''.join(d['symbol'] for d in language)==BANK
tokens = [int(d['expr']) for d in language]
assert tokens==[1+5*len(d['head'].split()) for d in language]
assert all(int(d['macro'])==4 for d in language)
widths = json.loads((ROOT/'geometry.json').read_text())['columns']
models = json.loads((ROOT/'terms.json').read_text())


def price(m,code,params):
    if code=='mask':
        return 6
    if code=='expr':
        return 1+sum(t for i,t in enumerate(tokens) if m&(1<<i))
    assert code in ('macro','weights')
    return 1+4*m.bit_count()+(params if code=='weights' else 0)


def columns(mask):
    return [(family,j) for family,width in zip((0,1,2,4,8,16,32),widths,strict=True)
            if not family or mask&family for j in range(width)]


def compact(m,model):
    # Roundtrip each global column identity. Both arguments of a gate count.
    full = columns(m)
    keep,bits = 0,72
    for op,ids,weight,threshold in model['terms']:
        assert op in ('lin','dormant','gate','pair_prod','hill2')
        assert len(ids)==(2 if op in ('gate','pair_prod') else 1)
        assert (threshold is not None)==(op=='gate')
        bits += 3+8*len(ids)+64+64*int(op=='gate')
        for j in ids:
            assert 0<=j<len(full)
            keep |= full[j][0]
    assert keep&m==keep and bits==model['bits']
    short = columns(keep)
    compressed = []
    for op,ids,w,t in model['terms']:
        mapped = [short.index(full[j]) for j in ids]
        assert [full.index(short[j]) for j in mapped]==ids
        compressed.append([op,mapped,w,t])
    return keep,dict(mask=keep,bits=bits,intercept=model['intercept'],terms=compressed)


def transform(v,sign):
    a = list(v)
    for i in range(6):
        b = 1<<i
        for m in MASKS:
            if m&b:
                a[m] += sign*a[m^b]
    return a


def interaction_summary(bits):
    w = transform(bits,-1)
    assert transform(w,1)==bits
    for m in MASKS:
        assert w[m]==sum((-1)**((m^s).bit_count())*bits[s] for s in MASKS if s&m==s)
    rows = []
    for k in range(1,7):
        a = transform([v if m.bit_count()<=k else 0 for m,v in enumerate(w)],1)
        # Partial-order proxy has no access to unseen RMSE. Break bit ties by
        # number of input families and mask. Audit the chosen mask afterward.
        candidate = min(MASKS,key=lambda m:(a[m],m.bit_count(),m))
        rows.append(dict(order=k,probes=sum(m.bit_count()<=k for m in MASKS),
                    nonzero=sum(m.bit_count()==k and w[m]!=0 for m in MASKS),
                    max_abs_difference=max(abs(w[m]) for m in MASKS if m.bit_count()==k),
                    candidate=candidate,regret=bits[candidate]-min(bits),
                    max_abs_error=max(abs(u-v) for u,v in zip(bits,a,strict=True))))
    return rows,w


def choose(table,support,code,part):
    rows = [table[m,part] for m in MASKS]
    assert len(set(r['n'] for r in rows))==1
    bits = [int(r['rice'])+price(support[i],code,int(r['params'])) for i,r in enumerate(rows)]
    tie = [(math.sqrt(float(r['sse'])/int(r['n'])),i.bit_count(),i) for i,r in enumerate(rows)]
    order = sorted(MASKS,key=tie.__getitem__)
    keys = [64*b+order.index(i) for i,b in enumerate(bits)]
    pick = min(MASKS,key=keys.__getitem__)
    assert pick==min(MASKS,key=lambda i:(bits[i],*tie[i]))
    return bits,keys,pick


def evaluate(table,support,code):
    bits,keys,m = choose(table,support,code,'screen')
    conf,_,_ = choose(table,support,code,'confirm')
    kept = m if (float(table[m,'confirm']['sse'])<float(table[0,'confirm']['sse'])
                 and conf[m]<conf[0]) else 0
    test,_,post = choose(table,support,code,'test')
    def rmse(i):
        r = table[i,'test']
        return math.sqrt(float(r['sse'])/int(r['n']))
    return dict(load=m,deploy=support[m],winner=label(m),used=label(support[m]),
                screen_raw=bits[0],screen_bits=bits[m],screen_ties=bits.count(bits[m]),
                confirm_raw=conf[0],confirm_bits=conf[m],keep=kept,
                test_raw_rmse=rmse(0),test_rmse=rmse(kept),
                test_saving=test[0]-test[kept],test_regret=test[kept]-test[post],
                test_best_bits=test[post]),bits,keys


def main():
    policies = read('policies.tsv')
    results,charges,orders,checks,claims,supports = [],[],[],[],[],[]
    compressed = {}
    for target in ('CO','NOx','NO2'):
        raw = read(target+'_scores.tsv')
        cases = sorted({(int(r['seed']),int(r['shift'])) for r in raw})
        assert len(cases)==7
        for seed,shift in cases:
            rows = [r for r in raw if (int(r['seed']),int(r['shift']))==(seed,shift) and r['mask'].isdigit()]
            d = {(int(r['mask']),r['split']):r for r in rows}
            assert len(rows)==len(d)==256
            context = dict(gas=target,seed=seed,shift=shift)
            policies_here = [r for r in policies if r['gas']==target and int(r['seed'])==seed
                             and int(r['shift'])==shift]
            options = {'load':list(MASKS)}
            ident = target+'_'+str(seed)
            if not shift:
                bank = models[ident]
                compressed[ident] = {}
                use = []
                for m in MASKS:
                    orig = bank[str(m)]
                    kept,reduced = compact(m,orig)
                    assert all(orig['bits']==int(d[m,s]['params']) for s in ('screen','confirm','test'))
                    use.append(kept)
                    compressed[ident][str(m)] = reduced
                    supports.append(dict(**context,mask=m,used=kept,loaded=label(m),retained=label(kept),
                        family_bits_saved=4*(m.bit_count()-kept.bit_count()),
                        same_as_refit=compact(kept,bank[str(kept)])[1]==reduced))
                options['frozen'] = use
            for code in (('macro',) if shift else CODES):
                for variant,support in options.items():
                    row,bits,keys = evaluate(d,support,code)
                    meta = dict(**context,code=code,variant=variant)
                    results.append(dict(**meta,**row))
                    m = row['load']
                    cid = '_'.join(map(str,meta.values()))
                    claims.append((cid,m,keys[m],keys))
                    if variant=='load':
                        for r in policies_here:
                            if r['code']!=code:
                                continue
                            path = list(map(int,r['path'].split(',')))
                            j = min(path,key=keys.__getitem__)
                            conf,_,_ = choose(d,support,code,'confirm')
                            keep = j if (conf[j]<conf[0] and float(d[j,'confirm']['sse'])<
                                         float(d[0,'confirm']['sse'])) else 0
                            assert len(set(path))==len(path)==int(r['fits'])
                            assert (j,bits[j],bits[j]-bits[m],keep)==tuple(int(r[t]) for t in
                                                                   ('proposed','screen_bits','gap','keep'))
                            checks.append(dict(**context,code=code,policy=r['policy'],fits=len(path),
                                    choice=j,global_choice=m,bits_lost=bits[j]-bits[m],exact=j==m))
                    if code=='macro':
                        curves,w = interaction_summary(bits)
                        orders.extend(dict(**meta,**v) for v in curves)
                        for j in MASKS:
                            charges.append(dict(**meta,mask=j,name=label(j),support=support[j],
                                      rice=d[j,'screen']['rice'],bits=bits[j],interaction=w[j]))
    assert len(checks)==len(policies)==480 and len(results)==84 and len(supports)==576
    for name,records in (('selections',results),('support',supports),('orders',orders),
                         ('coefficients',charges),('paths',checks)):
        save(name,records)
    Path('frozen.json').write_text(json.dumps(compressed,sort_keys=True,separators=(',',':'))+'\n')
    print(len(checks),'paths,',len(supports),'fitted models,',len(claims),'screen rankings')


if __name__=='__main__':
    main()
