"""Check the tight-cap certificate from ArchiveCover.lean on the 64 daily fits."""
from pathlib import Path
from collections import Counter
import sys
from paired_audit import save,load

def bill(r):
    return (r['rmse'],r['model']+r['rice'],r['mask'].bit_count())

def fits(q,p):
    return all(a<=b for a,b in zip(bill(q),bill(p),strict=True))

def run(out,dest):
    report=[]
    for tag,arms in load(out).items():
        if 'oracle' not in arms:continue
        full=arms['oracle']
        assert len(full)==64
        for method,rows in [('portfolio',arms['portfolio']),('sieve',arms['sieve']),
                            ('union',arms['portfolio']+arms['sieve'])]:
            missing=[r['mask'] for r in full if not any(fits(q,r) for q in rows)]
            assert all(i not in {r['mask'] for r in rows} for i in missing)
            report.append(dict(job=tag,method=method,unique=len({r['mask'] for r in rows}),
                       covered=64-len(missing),missing=','.join(map(str,missing))))
    save(dest,report)
    for method in ('portfolio','sieve','union'):
        g=[r['covered'] for r in report if r['job'].endswith('_0') and r['method']==method]
        print(method,'all caps',g.count(64),'of',len(g),'tight cap witnesses covered',sum(g),'of',64*len(g),g)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
