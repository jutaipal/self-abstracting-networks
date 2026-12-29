"""Fresh paired comparison planned in FOLLOWUP.md. Costs are score counts."""
import csv
from math import log, sqrt
from statistics import mean, stdev
from collections import defaultdict
import numpy as np
from population import TRIPLES, data, evaluate
from proposals import shortlist, confirm


def loglik(x,y,ids):
    return 0.5*(y @ x[:,TRIPLES[ids]].prod(axis=2))


def policies(x,y,top,blind):
    # The direct reference gets no fourth moments. Charge the other
    # methods for the screen when used, regardless of any shared computation.
    raw = loglik(x,y,blind)
    d = int(blind[raw.argmax()])
    yield "direct", d, 56
    pred = blind[np.isin(blind,top)]
    small = loglik(x,y,pred)
    h = int(pred[small.argmax()])
    yield "hard", h, 4
    if small.max() - len(x)/2 > log(56/0.05):
        yield "fallback", h, 4
    else:
        # Reusing d here is equivalent to extending the scored set to 56.
        yield "fallback", d, 56
    for name,indices in (("soft",top), ("random",blind[:4])):
        i = (raw + np.isin(blind,indices)*log(13)).argmax()
        yield name, int(blind[i]), 56


def trial(cue):
    with open("follow_"+cue+".csv","w",encoding="utf8",newline="") as file:
        w = csv.writer(file,lineterminator="\n")
        w.writerow("seed n null arm truth nominee agreements pass scores rare_mse cat4 worst".split())
        for seed in range(292001,292257):
            t,u,x,y,z,yc,perms,blind = data(seed,cue)
            top = shortlist(u)
            for n in (12,48):
                for null in (0,1):
                    yd = perms.permutation(y[:n]) if null else y[:n]
                    check = perms.permutation(yc) if null else yc
                    for name,a,cost in policies(x[:n],yd,top,blind):
                        votes = confirm(z,check,a)
                        accepted = int(votes>=22)
                        w.writerow([seed,n,null,name,t,a,votes,accepted,cost,*evaluate(t,a,accepted,null)])


def summary():
    with open("followup.csv","w",encoding="utf8",newline="") as file:
        out = csv.writer(file,lineterminator="\n")
        out.writerow("cue n policy confirmed wrong null_pass avg_probes early rare_mse rare_cat avg_worst wins losses delta lo95 hi95".split())
        for cue in ("aligned","absent","wrong"):
            records = defaultdict(dict)
            with open("follow_"+cue+".csv",encoding="utf8") as f:
                for row in csv.DictReader(f):
                    records[row['n'],row['arm'],row['null']][row['seed']] = row
            def good(r):
                return int(r['pass']=='1' and r['nominee']==r['truth'])
            for n, arm, null in sorted(records):
                if null=='1':
                    continue
                sig = records[n,arm,'0']
                assert len(sig)==256 and len(records[n,arm,'1'])==256
                rows = list(sig.values())
                diff = [good(r)-good(records[n,'direct','0'][i]) for i,r in sig.items()]
                d = mean(diff)
                ci = 1.96 * stdev(diff)/sqrt(len(diff))
                hits = sum(map(good,rows))
                false = sum(int(r['pass']) for r in rows)-hits
                nullpass = sum(int(r['pass']) for r in records[n,arm,'1'].values())
                probes = mean(int(r['scores']) for r in rows)
                early = sum(r['scores']=='4' for r in rows) if arm=='fallback' else '-'
                metrics = [mean(int(r[k]) for r in rows) for k in ('rare_mse','cat4','worst')]
                out.writerow([cue,n,arm,hits,false,nullpass,f'{probes:.6f}',early,
                              *[f'{v:.6f}' for v in (metrics[0],metrics[1]/4,metrics[2])],
                              diff.count(1),diff.count(-1),*[f'{v:.6f}' for v in (d,d-ci,d+ci)]])


if __name__=='__main__':
    for condition in ('aligned','absent','wrong'):
        trial(condition)
    summary()
