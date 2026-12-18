import numpy as np
from prune import holm_subset,bic_subset
def test_alias():
    rng=np.random.default_rng(512)
    a=rng.normal(size=400);b=rng.normal(size=400)
    F=np.column_stack([np.ones(len(a)),a,a,b,np.zeros(len(a))])
    y=5*a+3*b+rng.normal(size=len(a))
    assert holm_subset(F,y)==[0,3],holm_subset(F,y)
    k=bic_subset(F,y)
    assert 3 in k and len(set(k)&{1,2})==1 and 4 not in k,k
if __name__=='__main__':
    test_alias();print('alias/zero-column tests passed')
