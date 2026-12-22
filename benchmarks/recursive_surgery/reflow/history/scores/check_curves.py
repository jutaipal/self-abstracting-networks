import numpy as np
from curves import POS,TRUTH,measure,transitions,ap,evaluate
d=TRUTH[:,None]*np.ones((1,16))
s,t,f=measure(d)
assert s['ap']==s['sens0.5']==s['spec0.5']==1 and t.sum()==4 and not f.any()
assert np.isclose(ap(POS,np.zeros(48)),4/48)
assert measure(-d)[0]['wrong']==1
assert measure(d*0)[0]['sens0.5']==0
q=d.copy()
q[0]=0
q[1]=1
_,u,v=measure(q)
a=transitions((t,f),(u,v))
b=transitions((u,v),(t,f))
assert a['true_loss']==a['false_gain']==b['true_gain']==b['false_loss']==1
assert a['false_gain_risk']==44 and b['true_gain_risk']==1
for (a,x),(b,y) in zip(evaluate(63999,128,0,True),evaluate(63999,128,0,True)):
    for key in x: np.testing.assert_allclose(x[key],y[key])
print('AP, ties, signs, transitions and seeded replay passed')
