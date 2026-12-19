"""Paired summaries of the completed trials."""
from pathlib import Path
import csv
import numpy as np

HERE = Path(__file__).resolve().parent


def load(file):
    with (HERE / file).open() as f:
        return [{k:(v if k in ('code','mode','method','start') else float(v)) for k,v in row.items()}
                for row in csv.DictReader(f,delimiter='\t')]


def groups(rows):
    for code,scale in dict.fromkeys((r['code'],int(r['scale'])) for r in rows):
        yield code,scale,[r for r in rows if r['code']==code and r['scale']==scale]


def average(rows,field):
    return np.mean([r[field] for r in rows])


def report(file):
    for code,scale,rows in groups(load(file)):
        print(code,scale)
        base = {r['seed']:r['rule_mse'] for r in rows if r['mode']=='none'}
        keys = ('train','rule_gain','id_gain','parent','exception','rule_mse','lookup_mse','mixed_mse')
        print('method       '+' '.join(f'{k:>10}' for k in keys)+'     %chg  paired_SE wins')
        for name in dict.fromkeys(r['mode'] for r in rows):
            sub = [r for r in rows if r['mode']==name]
            delta = np.array([r['rule_mse']-base[r['seed']] for r in sub])
            assert len(sub)==len(base)==len({r['seed'] for r in sub})
            print(f'{name:12}', ' '.join(f'{average(sub,k):10.5f}' for k in keys),
                  f'{100*delta.mean()/np.mean(list(base.values())):8.1f}',
                  f'{delta.std(ddof=1)/np.sqrt(len(delta)):10.5f}',int((delta<0).sum()))


if __name__=='__main__':
    for file in ('edits.tsv','validation.tsv','diagonal.tsv'):
        print(file)
        report(file)
    for code,scale,rows in groups(load('history.tsv')):
        keys = ['train','rule_gain','id_gain','relu_abs','gate_abs','axis_cosine',
                'diag_state','read_state','read_tag','read_interaction']
        print(code,scale,'step',' '.join(keys))
        for step in sorted({r['step'] for r in rows}):
            sub = [r for r in rows if r['step']==step]
            print(int(step),' '.join(f'{average(sub,k):.4f}' for k in keys))
