import json,sys
from collections import defaultdict
def summary(path):
    groups=defaultdict(dict)
    for line in open(path):
        r=json.loads(line)
        g=groups[r['mode']]
        if r['seed'] in g:raise ValueError('duplicate seed')
        g[r['seed']]=r
    if len(groups)!=9 or len({tuple(sorted(g)) for g in groups.values()})!=1:raise ValueError('incomplete')
    print('mode\tn\tgate\toriginal\trescued\tany_extra\tany_gate')
    for m,g in groups.items():
        print(m,len(g),*(sum(r[k] for r in g.values()) for k in ('gate','original','rescued','any_extra','any_gate')),sep='\t')
if __name__=='__main__':summary(sys.argv[1])
