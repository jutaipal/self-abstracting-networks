"""Compare all common fit records after replacing the title snapshots."""
from pathlib import Path
from zipfile import ZipFile
import collections
import json
import sys


def comparison(a,b):
    results={}
    for side in ('off','on'):
        checks=collections.Counter()
        for path in sorted((b/'panels').glob('*.zip')):
            with ZipFile(a/'panels'/path.name) as z, ZipFile(path) as y:
                def rows(archive):
                    return {(r['id'],r['h']):r for r in json.loads(archive.read('scores.json'))['rows']
                            if r['arm']==side}
                x1,x2=rows(z),rows(y)
                assert x1.keys()==x2.keys()
                for k,h in sorted(x1):
                    file=f'{side}/{k}-{h:03}'
                    checks['total']+=1
                    checks['fits_same']+=z.read(file+'.json')==y.read(file+'.json')
                    checks['plans_same']+=z.read(file+'.plan')==y.read(file+'.plan')
                    checks['scores_same']+=x1[k,h]==x2[k,h]
                    assert x1[k,h]['seed']==x2[k,h]['seed']
        results[side]=dict(checks)
    assert results['off']['total']>0 and len(set(results['off'].values()))==1
    assert results['on']['plans_same']<results['on']['total']
    return results

if __name__=='__main__':
    print(json.dumps(comparison(*map(Path,sys.argv[1:])),indent=2))
