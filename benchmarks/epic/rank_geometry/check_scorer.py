"""Pass the upstream scorer directory as the first argument."""
import sys
import numpy as np
from rank_check import metrics
from offline import run
sys.path.insert(0,sys.argv[1])
import scorer
rng=np.random.default_rng(782)
for sign in (1,-1):
    a=rng.normal(size=24000)
    b=sign*a+.6*rng.normal(size=len(a))
    y=(rng.random(len(a))<1/(1+np.exp(2-a)))*(1+rng.poisson(np.exp(.6*b)))
    valid=np.arange(len(y))<12000
    test=~valid
    w,preds=run(y,np.round(a+b,1),a,b,valid,test)
    for name,p in preds.items():
        expected=metrics(y[test],p)
        data=scorer.PredictionsGTContainer(p,y[test],0)
        official=[scorer.SklearnPRAUC().score(data).value,
                  scorer.Spearman(use_masked_profile=True).score(data).value]
        np.testing.assert_allclose(official,expected,atol=1e-12,rtol=0)
        print(sign,w,name,*official)
