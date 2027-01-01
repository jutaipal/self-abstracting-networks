"""Post-hoc. Reprice identical relation proposals without fitting on test data."""
import sys
from pathlib import Path
import json
import gzip
import csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from data import SEEDS,ROOT,read
from relations import candidates,affine,choose


def main():
    rows = []
    frozen = json.loads(gzip.decompress((ROOT/"models.json.gz").read_bytes()))
    for seed in SEEDS:
        fit,select = (read(seed,s,"elastic",.01) for s in ("fit","select"))
        record, = [m for m in frozen if m["seed"]==seed and m["mode"]=="elastic" and m["sigma"]==.01]
        for name,shape in (("vector","1111000000"),("scalar","1000100101")):
            # Hold the already transmitted vector rule fixed when pricing the
            # marginal cost of adding an independent scalar constraint.
            choices = candidates(fit,select,name,affine(record["vector"]))
            assert len(choices)==1025
            for fee in (0,.25,.5,1,2):
                answer = choose(choices,name,fee)
                if fee==1:
                    assert answer==record[name]
                price = min(fee*c[2]+c[3] for c in choices)
                tied = [c[1][:10] for c in choices if c[2]*fee+c[3]==price]
                rows.append(dict(seed=seed,channel=name,fee=fee,mask=answer["packet"][:10],
                    ties=len(tied),selected=int(answer["packet"][:10]==shape),
                    possible=int(shape in tied),required=int(all(t==shape for t in tied)),
                    model_bits=answer["model"],residual_bits=answer["data"]))
    w = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n",delimiter="\t")
    w.writeheader()
    w.writerows(rows)


if __name__=="__main__":
    main()
