"""Sensitivity to using a locus as the unit. No new fitting, no SNV-level inference."""
from itertools import product
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent
PRIMARY = ["BCL11A","F9","GP1BA","HBB","HBG1","LDLR","PKLR-48h","SORT1"]
PATH = "benchmarks/biophys_bolton/results/human_lentimpra_3seed_cagi5_rigor_gpu_game.json"
REF = "646824921f298161c613b24a3df92fa55cf53e2e"


def audit(d):
    # Use exact integer units of 0.0001 for tests on published rounded values.
    total = sum(d)
    n = len(d)
    stats = [sum(a*s for a,s in zip(d,signs)) for signs in product((-1,1), repeat=n)]
    # A difference of two reported 4-decimal r's is uncertain by <= 1 unit.
    # Bound sensitivity of the two-sided comparison to all admissible roundings.
    return dict(n=n,mean_delta=total/n/10000,wins=sum(x>0 for x in d),
        flips=len(stats),two_sided_fraction=sum(abs(s)>=abs(total) for s in stats)/len(stats),
        conservative_rounding_bounds=[sum(abs(s)>=abs(total)+b for s in stats)/len(stats)
                                      for b in [2*n,-2*n]])


def main():
    raw = json.loads((ROOT/"correlations.json").read_text())
    if len(sys.argv)>1:
        source = json.loads(Path(sys.argv[1]).read_text())["homogeneous_3seed_ensembles"]
        assert raw=={k:{e:v["r"] for e,v in m["cagi5"]["per_element"].items()}
                     for k,m in source.items()}
    a,b = raw["3x_pure_legnet"],raw["3x_statmech_160tf"]
    delta = {k:round(10000*b[k])-round(10000*a[k]) for k in PRIMARY}
    full = audit(list(delta.values()))
    drop = {name:audit([v for k,v in delta.items() if k!=name]) for name in PRIMARY}
    out = dict(source=REF+"/"+PATH,delta_r={k:v/10000 for k,v in delta.items()},
               equal_locus=full,omit_one=drop)
    (ROOT/"locus_audit.json").write_text(json.dumps(out,indent=2)+"\n")
    print(full,drop["LDLR"])


if __name__=="__main__":
    main()
