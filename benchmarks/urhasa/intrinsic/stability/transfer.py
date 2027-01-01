"""Compare actual code rates to the observed envelope. Header lengths matter."""
import json
from pathlib import Path
for folder in ['exact','results']:
    for mode in ['raw_native','views_native','views_robust']:
        count=0
        for path in sorted(Path(folder).glob('*_0.json')):
            d=json.loads(path.read_text())
            r=d['rows'][d['plans']['1.05_'+mode]]
            # Single Rice header on the longer test string favors the test.
            width=d['n'][2]//4
            count+=r['test_bits']*width>max(r['bits'])*d['n'][-1]
        print(folder,mode,'above worst training block in bits per observation',count,'of 12')
