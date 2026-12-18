"""Check paired simulation outputs and summarize selected vs signed triples."""
import csv
from pathlib import Path
from statistics import mean

for file in ('v2_contrasts.tsv','v2_rare.tsv','v2_rare_clean.tsv','v2_observed.tsv'):
    with Path(__file__).with_name(file).open() as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    assert len(rows)==len({(d['seed'],d['n'],d['mode']) for d in rows})==36
    for d in rows:
        assert int(d['signed_hits'])==sum(.5<=float(d['ratio'+str(i)])<=1.5 for i in range(1,5))
        assert int(d['signed_hits'])<=int(d['triples'])<=4
        assert d['terms']=='32'
    for n in ('6000','24000'):
        for mode in sorted({r['mode'] for r in rows}):
            a=[r for r in rows if r['mode']==mode and r['n']==n]
            assert len(a)==6
            print(file,n,mode,'MSE',round(mean(float(r['excess']) for r in a),4),
                  'selected',sum(int(r['triples']) for r in a),
                  'signed',sum(int(r['signed_hits']) for r in a))
