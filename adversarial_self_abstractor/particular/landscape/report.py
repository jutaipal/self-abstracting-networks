"""Paired comparisons on independent worlds, each seed contributes once per contrast."""
from collections import defaultdict
from statistics import mean, stdev
from math import sqrt
import csv


def records(case):
    with open("runs_"+case+".csv",encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def summary():
    with open("results.csv","w",encoding="utf8",newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow("cue n arm seeds covered recovered wrong accepted_null rare_mse rare_cat avg_worst delta_blind12 lo95 hi95".split())
        for cue in ("aligned","absent","wrong"):
            groups = defaultdict(dict)
            for row in records(cue):
                key = (row['n'],row['arm'],row['null'])
                groups[key][int(row['seed'])] = row
            def recovered(r):
                return int(r['pass']=='1' and r['nominee']==r['truth'])
            for n, arm, null in sorted(groups):
                if null == '1':
                    continue
                trials = groups[n,arm,'0']
                assert len(trials)==256 and len(groups[n,arm,'1'])==256
                hit = sum(map(recovered,trials.values()))
                wrong = sum(int(r['pass']) for r in trials.values())-hit
                cover = sum(int(r['in_pool']) for r in trials.values())
                noise = sum(int(r['pass']) for r in groups[n,arm,'1'].values())
                diff = [recovered(r)-recovered(groups[n,'blind12','0'][s]) for s,r in trials.items()]
                d = mean(diff)
                err = 1.96*stdev(diff)/sqrt(len(diff))
                av = [mean(int(r[k]) for r in trials.values()) for k in ('rare_mse','cat4','worst')]
                out.writerow([cue,n,arm,len(trials),cover,hit,wrong,noise]+
                             [f'{v:.6f}' for v in (av[0],av[1]/4,av[2],d,d-err,d+err)])


if __name__ == '__main__':
    summary()
