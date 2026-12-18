import csv
from pathlib import Path
from statistics import mean
rows=[r for p in sorted(Path('.').glob('pilot_*.tsv')) for r in csv.DictReader(p.open(),delimiter='\t')]
for name in dict.fromkeys(r['method'] for r in rows):
    a=[r for r in rows if r['method']==name]
    print(name, *(k+'='+str(round((sum if k in 'total recovered rare rare_rec rare_hit rare_full null_large'.split() else mean)(float(r[k]) for r in a),5)) for k in a[0] if k not in ('seed','method')))
rows=[r for p in sorted(Path('.').glob('transfer_*.tsv')) for r in csv.DictReader(p.open(),delimiter='\t')]
for scenario in ('shared','reversed'):
    for n in ('500','2000','6000'):
        print(scenario,n)
        for name in dict.fromkeys(r['model'] for r in rows):
            a=[r for r in rows if r['scenario']==scenario and r['n']==n and r['model']==name]
            print(name, round(mean(float(r['excess']) for r in a),5),[round(float(r['excess']),3) for r in a],[r['scale'] for r in a] if name=='adaptive' else '')
