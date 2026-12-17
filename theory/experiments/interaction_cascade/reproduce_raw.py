"""Fresh replication of the main exponent, including joint raw-input ALS."""
import csv
from pathlib import Path
import numpy as np
from experiment import run
rows=[r for case in ('shared','private') for seed in range(68300,68310) for r in run(seed,1.3,case,raw=True)]
root=Path(__file__).parent
with (root/'raw_runs.tsv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t');w.writeheader();w.writerows(rows)
print('case\tmethod\trisk\ttriple_risk\ttail_triple\ttest_mse')
for case in ('shared','private'):
    for name in dict.fromkeys(r['method'] for r in rows):
        g=[r for r in rows if r['case']==case and r['method']==name]
        print(case,name,*[round(np.mean([r[k] for r in g]),5) for k in ('risk','triple_risk','tail_triple','test_mse')],sep='\t')
