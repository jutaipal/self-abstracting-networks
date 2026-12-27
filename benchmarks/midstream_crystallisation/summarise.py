"""Summarise paired worlds, one observation per seed. No pooling across steps."""
from pathlib import Path
import csv
import numpy as np
from run import ARMS, FOLLOW, STEPS

def write(w, *values):
    w.writerow([f'{v:.6g}' if isinstance(v, float) else v for v in values])

def summarise(folder, names, first, means, contrasts):
    for file in sorted(Path(folder).glob('*.tsv')):
        with file.open() as f:
            records = list(csv.DictReader(f, delimiter='\t'))
        table = {(int(r['seed']), r['arm'], int(r['step'])): r for r in records}
        seeds = range(first,first+24)
        assert len(table) == len(records) == sum(t > birth for t in STEPS
                                               for birth in names.values())*len(seeds)
        for t in STEPS:
            def values(arm, key):
                return np.array([float(table[s,arm,t][key]) for s in seeds])
            for arm in names:
                if t <= names[arm]:
                    continue
                fields = ('hit','pass','rmse','rare','other','within','large','amplitude')
                write(means,folder,file.stem,t,arm,*(values(arm,k).mean() for k in fields))
                if arm.startswith('gate'):
                    for k in fields[2:]:
                        assert np.all((values(arm,'pass') == 1) |
                                      (values(arm,k) == values('base',k)))
            if t not in (100,316,1000):
                continue
            pairs = [('pull',a) for a in ('base','start','random','svd','init','shuffled')]
            pairs += [('shake','svd'),('project','svd')]
            if folder == 'results':
                pairs += [('late','pull'),('shake_pull','pull'),('pull','fixed'),
                          ('pull','prior_start'), ('early','pull')]
            else:
                pairs += [('pull','mid'), ('gate','base'), ('gate','gate_init'),
                          ('gate','gate_wrong'),('gate','gate_svd'),('gate','pull')]
            for arm, ref in pairs:
                if t <= max(names[arm], names[ref]):
                    continue
                diff = values(arm,'rare')-values(ref,'rare')
                # Descriptive, unadjusted percentile intervals. Resample worlds.
                ix = np.random.default_rng(82137).integers(len(seeds),size=(10000,len(seeds)))
                lo, hi = np.quantile(diff[ix].mean(1),[.025,.975])
                write(contrasts, folder,file.stem,t,arm,ref,diff.mean(),lo,hi,
                      np.median(diff),sum(diff<0),sum(diff==0))

if __name__ == '__main__':
    with open('means.tsv','w') as m, open('contrasts.tsv','w') as c:
        means, contrasts = (csv.writer(x,delimiter='\t',lineterminator='\n') for x in (m,c))
        means.writerow('stage task step arm hit pass rmse rare other within large amplitude'.split())
        contrasts.writerow('stage task step arm reference delta lower upper median wins ties'.split())
        summarise('results', ARMS,72101,means,contrasts)
        summarise('follow', FOLLOW,73101,means,contrasts)
