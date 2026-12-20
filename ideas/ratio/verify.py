import ratio_run as b
import torch
import numpy as np
torch.set_num_threads(1)
for rule in b.RULES:
    f,s=b.data(32001,rule,'wide',256,'cpu')
    h,t=b.data(32001,rule,'double',256,'cpu')
    torch.testing.assert_close(s,t)
    torch.testing.assert_close(f[1],h[1][:2048])
    torch.testing.assert_close(f[2],h[2])
    torch.testing.assert_close(f[0][2048:],h[0][4096:])
    x=f[0].clone()
    x[2048:]*=-3
    for m in ['direct','recursive','pca']:
        torch.testing.assert_close(b.reduce(x,f[1],m)[:2048],b.reduce(f[0],f[1],m)[:2048])
fake=[dict(seed=i,rule=r,mode=m,width=w,results={a:dict.fromkeys(b.METRICS,float(m=='wide')) for a in b.METHODS}) for i,r,m,w in b.jobs('confirm')]
assert len(fake)==2800 and not b.reports(fake[:-1],'confirm')
out=b.reports(fake,'confirm')
assert len(out['scores.tsv'].splitlines())==16801 and out['primary.tsv'].count('True')==2
print('verified')
