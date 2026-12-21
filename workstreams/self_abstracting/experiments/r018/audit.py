"""Replay one seed and integrate all 4096 confirmation sign flips under the null."""
import argparse
import json
from pathlib import Path
import numpy as np
from run import save_tsv
from study import evaluate, CUT, K


def main(out):
    params = json.loads((out/'parameters.json').read_text())
    second = params.get('second', False)
    signs = 1.-2*((np.arange(2**K)[:,None] >> np.arange(K)) & 1)
    rows = []
    for n in params['sizes']:
        for seed in range(params['seed'],params['seed']+params['count']):
            with np.load(out/'checkpoints'/f'{seed}_{n}_null.npz') as raw:
                records = json.loads(raw['rows'].item())
                for rec in records:
                    method = rec['method']
                    score = raw[method+'_scores']
                    chosen = raw[method+'_tests'][:,0].astype(bool)
                    v = score[chosen]
                    v /= np.linalg.norm(v,axis=1)[:,None]
                    evidence = signs@(v*raw['zc'][chosen]).T
                    calls = (evidence>CUT).sum(1)
                    assert calls[0]==rec['fp']
                    rows.append(dict(n=n,seed=seed,method=method,
                        opportunities=int(chosen.sum()),patterns=len(signs),
                        any_false=int((calls>0).sum()),false=int(calls.sum())))
    save_tsv(out/'null_signs.tsv',rows)
    seed,n = params['seed'],params['sizes'][0]
    case = 'competing'
    records, arrays = evaluate(seed,n,case,second)
    with np.load(out/'checkpoints'/f'{seed}_{n}_{case}.npz') as raw:
        old = json.loads(raw['rows'].item())
        for rec in records+old:
            del rec['fit_ns']
        assert records==old
        assert set(arrays)==set(raw.files)-{'rows'}
        for name,array in arrays.items():
            np.testing.assert_array_equal(array,raw[name])
    print('Replayed',case,seed,n,len(records),'methods and',len(arrays),'arrays exactly')
    for method in sorted({r['method'] for r in rows}):
        rates = [r['any_false']/r['patterns'] for r in rows if r['method']==method]
        print(method,np.mean(rates))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    main(parser.parse_args().out)
