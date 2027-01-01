"""Build anonymous-to-outcome design tables from study metadata only."""
import csv
from pathlib import Path
import sys


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path,header,rows):
    with path.open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(header.split())
        w.writerows(rows)


def hide(src,extra,out):
    out.mkdir(parents=True,exist_ok=True)
    rabi = read(src/'neutrons_train.csv')
    late = read(src/'neutrons_inputs.csv')
    sig = {r['id']:r['dHz'] for r in read(src/'neutrons_targets.csv')}
    for r in late:
        r['dHz'] = sig[r['id']]
    save(out/'lines.csv','id i j error',
         [[r[k] for k in ('id','i','j','dHz')] for r in rabi+late])
    save(out/'heights.csv','level stat syst',
         [[r[k] for k in ('level','stat','syst')] for r in read(src/'heights_targets.csv')])
    small = read(src/'clocks_train.csv')+read(src/'clocks_inputs.csv')
    e = {r['id']:r['sigma'] for r in read(src/'clocks_targets.csv')}
    base = [(r['id'],float(r['height_m'])*float(r['g']),0.,
             1e18*float(r['sigma'] if 'sigma' in r else e[r['id']])) for r in small]
    base.extend([r[k] for k in ('id','potential','survey_error','clock_error_e18')]
                for r in read(extra/'clock_sites.csv'))
    save(out/'clocks.csv','id potential survey_error clock_error_e18',base)


if __name__=='__main__':
    hide(*map(Path,sys.argv[1:]))
