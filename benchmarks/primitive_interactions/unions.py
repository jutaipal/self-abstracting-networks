"""Enumerate all decision unions. Export sufficient counts for Lean replay."""
from collections import Counter
from pathlib import Path
from hashlib import sha256
import csv

OLD = Path(__file__).resolve().parents[1]/'theory_of_almost_everything/across_physics/theory_gaps/decay/crossover/power/weak/adaptive'
SITES = ('FRME','GALL2','ISCA')
ARMS = ('baseline','raw','fixed','adaptive')
BITS = dict(common=0,unresolved=0,source=1,detector=2,both=3)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f,delimiter='\t'))


def flags(row,b):
    return sum(1<<i for i,v in enumerate(ARMS) if BITS[row[v]]&b)


def call(a,b,m):
    return int(bool(a&m))+2*int(bool(b&m))


def main():
    digests = {name:h for h,name in (line.split() for line in (OLD/'CHECKSUMS').read_text().splitlines())}
    out,results,seen = [],[],set()
    for name in ('archive','fresh','challenge'):
        if name=='challenge':
            rows = read(Path('challenge.tsv'))
        else:
            rows = []
            for site in SITES:
                f = OLD/(site+'_'+name+'.tsv')
                assert sha256(f.read_bytes()).hexdigest()==digests[f.name]
                rows.extend(read(f))
        scale = 1 if name=='challenge' else 4
        assert len(rows)==816*scale
        seeds = {r['seed'] for r in rows}
        assert len(seeds)==336*scale and seen.isdisjoint(seeds)
        seen.update(seeds)
        groups = Counter()
        for r in rows:
            a,b = flags(r,1),flags(r,2)
            level = {0.:0,.15:1,.55:2}[float(r['amp'])]
            assert call(a,b,9)==BITS[r['combined']]
            if name!='challenge':
                assert call(a,b,5)==BITS[r['fixed_union']]
            groups[level,BITS[r['truth']],a,b] += 1
        cells = sorted((*key,v) for key,v in groups.items())
        body = ',\n  '.join('⟨'+', '.join(map(str,row))+'⟩' for row in cells)
        out.append(f'def {name} : List Cell := [\n  {body}]\n')
        summary = []
        for m in range(16):
            weak = strong = wrong = null = lost = 0
            for level,t,a,b,n in cells:
                pred = call(a,b,m)
                weak += n*int(level==1 and pred==t)
                strong += n*int(level==2 and pred==t)
                wrong += n*int(bool(pred&~t))
                null += n*int(level==0 and pred!=0)
                lost += n*int(t!=0 and call(a,b,9)==t and pred!=t)
            feasible = wrong==0 and strong==240*scale
            summary.append([name,m,''.join(k for j,k in enumerate('HRFA') if m&(1<<j)) or '-',
                            weak,strong,wrong,null,lost,int(feasible)])
        results.extend(summary)
        top = max((s[3] for s in summary if s[-1]),default=None)
        print(name,len(cells),'top',top,[s[1] for s in summary if s[-1] and s[3]==top])
        for m in (5,9,12,13):
            print(summary[m])
        if name=='challenge':
            delta = [float(r['union_gain'])-float(r['gain']) for r in rows]
            print('Forecast changes',sum(v>1e-12 for v in delta),sum(v< -1e-12 for v in delta))
    header = 'import Std\nnamespace Detector\n\nstructure Cell where\n  level : Nat\n  truth : Nat\n  station : Nat\n  counter : Nat\n  copies : Nat\n\n'
    Path('Counts.lean').write_text(header+'\n'.join(out)+'\nend Detector\n')
    with open('unions.tsv','w') as f:
        w = csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow('panel mask arms weak strong false_rows false_controls lost_vs_HA eligible'.split())
        w.writerows(results)


if __name__=='__main__':
    main()
