"""One frozen nomination per arm. Save every replicate, including failures."""
from math import comb
from pathlib import Path
import csv
from population import SEEDS, data, evaluate
from proposals import plans, nominate, confirm


def run(cue):
    with Path("runs_"+cue+".csv").open("w", newline="", encoding="utf8") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow("seed n null arm truth in_pool nominee agreements pass rare_mse cat4 worst".split())
        for seed in SEEDS:
            target, u, x, y, z, check, perms, blind = data(seed, cue)
            proposals = list(plans(u, blind))
            for n in (12, 48):
                for null in (0,1):
                    yd = perms.permutation(y[:n]) if null else y[:n]
                    yc = perms.permutation(check) if null else check
                    for name, ids in proposals:
                        chosen = nominate(x[:n], yd, ids)
                        count = confirm(z, yc, chosen)
                        accept = int(count >= 22)
                        scores = evaluate(target, chosen, accept, null)
                        w.writerow([seed,n,null,name,target,int(target in ids),chosen,count,accept,*scores])


if __name__ == "__main__":
    print("Independent fair signs, exact 22+ probability", sum(comb(32,k) for k in range(22,33))/2**32)
    for case in ("aligned","absent","wrong"):
        run(case)
