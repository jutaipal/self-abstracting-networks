import json,sys
from pathlib import Path
from math import sqrt
from collections import Counter
root=Path(sys.argv[1])
codes=json.load(open(sys.argv[2]))['preimages']
# Prefix 00+8, 01+32, 1+gamma(n-1)+8. Tie goes to fastest.
short=[int(c) for c in codes if all(((int(c)>>x)^(int(c)>>(x^b)))&1==0
                                 for x in range(32) for b in (1,16))]
print('short',len(short),'recursive strict wins at B=4',len(codes)-len(short))
for a,b in [(2,16),(2,32),(16,32)]:
    counts=Counter()
    for f in sorted(root.glob('*_0.json')):
        d=json.loads(f.read_text())
        def err(i):return sqrt(d[str(i)]['test']['sse'])
        for m in range(64):
            if m&(a|b):continue
            u=err(m|a)-err(m)
            v=err(m|a|b)-err(m|b)
            counts['flip']+=u*v<0
            counts['help only with partner']+=u==0 and v<0
            counts['harm only with partner']+=u==0 and v>0
            counts['total']+=1
    print(a,b,dict(counts))
