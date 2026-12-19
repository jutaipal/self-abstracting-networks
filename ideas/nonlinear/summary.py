"""Display clean performance and paired differences for a completed experiment."""
from pathlib import Path
import csv
import sys
import numpy as np


def summary(path):
    with Path(path).open() as f:
        rows = list(csv.DictReader(f,delimiter='\t'))
    for case in dict.fromkeys(r['case'] for r in rows):
        print(case)
        results = {}
        for row in rows:
            if row['case']==case:
                by_seed = results.setdefault(row['method'],{})
                assert row['seed'] not in by_seed
                by_seed[row['seed']]=row
        keys = ['width','risk','rare_alignment','common_ratio','rare_ratio','rare_recall','null_rms']
        if 'accuracy' in rows[0]:
            keys = ['width','risk','accuracy']
        print(f"{'method':20}",' '.join(f'{key:>14}' for key in keys))
        for name,group in results.items():
            print(f'{name:20}', ' '.join(f"{np.mean([float(r[k]) for r in group.values()]):14.5f}" for k in keys))
        if 'hybrid' in results:
            for baseline in ('grow','curvature','moment'):
                diff = np.array([float(row['risk']) - float(results[baseline][seed]['risk'])
                                 for seed,row in results['hybrid'].items()])
                print('hybrid minus',baseline,'mean, SE, wins',round(diff.mean(),6),
                      round(diff.std(ddof=1)/np.sqrt(len(diff)),6),int((diff<0).sum()))
        if 'curvature' not in results:
            continue
        for name in ('moment','wide','random','prune','unsigned','analytic'):
            if name not in results:
                continue
            delta = []
            for key,r in results['curvature'].items():
                delta.append(float(r['risk'])-float(results[name][key]['risk']))
            print('curvature minus',name,'mean, SE, wins',round(np.mean(delta),6),
                  round(np.std(delta,ddof=1)/np.sqrt(len(delta)),6),sum(d<0 for d in delta))


if __name__ == '__main__':
    summary(sys.argv[1] if len(sys.argv)>1 else Path(__file__).with_name('nonlinear.tsv'))
