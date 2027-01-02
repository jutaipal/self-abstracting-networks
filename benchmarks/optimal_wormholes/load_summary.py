"""Verification of budget ledgers, disjoint time/site splits and paired outcomes."""
from collections import Counter
from pathlib import Path
from statistics import mean,median
import json
from hashlib import sha256
import sys
from load_test import table
from load_forms import WORK
from load_train import SETTINGS

def report(out):
    dev=table(out/'development.tsv')
    test=table(out/'transfer.tsv')
    assert not {r['site'] for r in dev}&{r['site'] for r in test}
    assert max(int(r['last']) for r in dev)<min(int(r['first']) for r in test)
    for a in (dev,test):
        for r in a:
            for q in a:
                if r['site']==q['site'] and int(q['split'])>int(r['split']):
                    assert int(r['last'])+7<int(q['first'])
    words={r['sha']:r['code'] for r in table(out/'programs.tsv')}
    assert all(sha256(w.encode()).hexdigest()==k for k,w in words.items())
    records=table(out/'evaluation.tsv')
    assert len(records)==len(set((r['job'],r['B'],r['level'],r['method']) for r in records))==1944
    logs=table(out/'live_cpu.tsv')
    for r in records:
        if r['method']=='ridge':continue
        path=[int(v) for v in r['path'].split('/')]
        assert 1<=len(path)==len(set(path))<=3 and path[0]==0
        work=sum(WORK[m] for m in path)
        assert work==int(r['paid']) and work+int(r['run'])<=int(r['B'])
        if int(r['feasible']):
            d,k=int(r['source']),int(r['keep'])
            assert r['word'] in words and int(r['sse'])<=int(r['e']) and d in path and k&d==k
        else:assert not int(r['accepted']) and not int(r['success'])
    print('Development fits',64*12,'work',sum(WORK)*12,'CPU',sum(float(r['cpu']) for r in table(out/'setup_cpu.tsv')))
    print('Live fits',sum(len(r['path'].split('/')) for r in records if r['method'] not in ['ridge','oracle','exact']))
    print('Frozen predictions',len(records),'stored programs',len(words))
    for b,k in SETTINGS:
        print(b,k,'screen confirm future oracle-match | bits big median-RMSE | work cpu | additional-seed successes, shifted successes')
        def take(r):return int(r['B'])==b and r['level']==k
        for method in ('joint','exact','raw','fixed','portfolio','withdraw','random','oracle','ridge'):
            g=[r for r in records if take(r) and r['method']==method]
            h=[r for r in g if r['seed']=='13007' and r['shift']=='0']
            assert len(g)==36 and len(h)==12
            valid=[r for r in h if int(r['feasible'])]
            s=[float(r['cpu']) for r in logs if take(r) and r['method']==method and r['job'].endswith('_13007_0')]
            num=lambda a:sum(int(r[a]) for r in h)
            additional=sum(int(r['success']) for r in g if r['seed']=='14009')
            null=sum(int(r['success']) for r in g if r['shift']=='28')
            print(method,*(num(c) for c in ('feasible','accepted','success','optimal')),
                  sum(int(r['test_bits']) for r in valid if r['test_bits']),
                  sum(int(r['big']) for r in valid),round(median(float(r['test']) for r in valid),3) if valid else '-',
                  round((num('paid')+num('run'))/12,2) if method!='ridge' else '-',
                  round(median(s),4) if s else '-',additional,null)
            if method=='joint':
                print('  loaded/source/retained',*[sum(int(r[key]).bit_count() for r in valid)
                      for key in ('loaded','source','keep')],'nonexact',sum(r['exact']=='0' for r in valid),
                      'refit-identical',sum(int(r['core_same']) for r in valid))
                print('  masks',[(r['gas'],r['path'],r['source'],r['keep']) for r in valid])
    null=[r for r in records if r['shift']=='28' and r['method']=='joint']
    print('Joint shifted screen/confirmation/test across repeated settings',
          *[sum(int(r[c]) for r in null) for c in ('feasible','accepted','success')])
    print('Activity of the six optional families is reported per emitted program.')
if __name__=='__main__':report(Path(sys.argv[1]))
