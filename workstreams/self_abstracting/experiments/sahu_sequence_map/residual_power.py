"""Normal planning sensitivity from R016, using only the committed comparisons."""
from pathlib import Path
import csv
from math import sqrt, ceil
from scipy.stats import norm
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
CUT = norm.ppf(.975)


def power(z):
    return norm.sf(CUT-z) + norm.cdf(-CUT-z)


def main(out=HERE/'sahu_r017'):
    with (HERE/'sahu_r016/comparisons.tsv').open() as f:
        rows = {r['panel']: r for r in csv.DictReader(f, delimiter='\t')
                if r['reference']=='pool' and r['model']=='selected'}
    with (HERE/'sahu_r016/prediction.tsv').open() as f:
        sizes = {r['panel']:int(r['pairs']) for r in csv.DictReader(f, delimiter='\t')}
    target = brentq(lambda z:power(z)-.8,0.,10.)
    result = []
    for panel, r in rows.items():
        sd = (float(r['high'])-float(r['low']))*sqrt(sizes[panel])/(2*1.96)
        for factor in [1.,.5]:
            gain = factor*float(rows['evaluate']['gain'])
            z = gain*sqrt(sizes['reserve'])/sd
            result.append(dict(variance_source=panel, sd=sd, assumed_gain=gain,
                               power_at_2663=power(z), p_sign_reversal=norm.cdf(-z),
                               pairs_for_80pct=ceil((target*sd/gain)**2)))
    out.mkdir(exist_ok=True,parents=True)
    with (out/'planning.tsv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(result[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(result)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE/'sahu_r017')
    main(parser.parse_args().out)
