"""Cross-generation controls. Count recursive programs only on actual membership."""
from languages import compare
import json,random,sys
from collections import Counter
rng=random.Random(5573)
parents={int(k):v for k,v in json.load(open(sys.argv[1]))['preimages'].items()}
def encode(f):
    return sum(1<<x for x in range(32) if f(x))
def shuffle(t):
    return sum(1<<i for i in rng.sample(range(32),t.bit_count()))
banks=dict(iterate=list(parents),
  permuted=[shuffle(t) for t in parents],
  balls=[encode(lambda x:(x^c).bit_count()<=r) for c in range(32) for r in range(5)],
  cubes=[encode(lambda x:x&m==v) for m in range(1,32) for v in range(32) if v&m==v],
  parity=[encode(lambda x:(x&m).bit_count()%2) for m in range(1,32)])
cache=compare(5,dict.fromkeys(set().union(*banks.values())))
for name,ts in banks.items():
    wins=Counter()
    for t in ts:
        b=cache[t]['bits'].copy()
        if t not in parents:del b['iterate']
        w=tuple(sorted(k for k,v in b.items() if v==min(b.values())))
        wins[w]+=1
    print(name,len(ts),dict(wins))
