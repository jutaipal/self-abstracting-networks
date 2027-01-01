from san.hasa.urhasa.library_mdl import *
from san.hasa.urhasa.intrinsic import price
import json
from pathlib import Path
for mask in range(1,256):
    roots=[t for i,t in enumerate(VIEWS.values()) if mask>>i&1]
    for w in library_words(roots):
        assert unpack_library(w)==roots
        assert all(price(t)==price(decode(encode(t)[j])) for t in roots for j in (0,1))
print('255 libraries x 2 encodings verified. Full library',list(map(len,library_words(roots))))
for seed in [6101,7207,8311]:
    rows=[json.loads(Path(f'trial/{gas}_{seed}_0.json').read_text())['rows'][:8]
        for gas in ['CO','NO2','NOx']]
    ans=install(rows,[r[0]['rmse']*1.05 for r in rows])
    print(seed,ans[:2],[(r['id'],r['accepted']) for r in ans[2]])
