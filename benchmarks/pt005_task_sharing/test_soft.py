"""Check numerical gradient, hard-rank parity and calibration constraints."""
import soft_share as ss
from soft_share import np, ns
import csv

def test_gradient():
    rng=np.random.default_rng(31)
    base=rng.normal(size=(5,20,2))
    increments=rng.normal(size=(4,5,20,2))
    t=ns.targets(rng.poisson(.6,size=(5,20)))[0].astype(float)
    w=np.array([.6,.4,.5,.1])
    def value(x):
        return ss.objective(x,base,increments,t)[0]
    grad=ss.objective(w,base,increments,t)[1]
    h=1e-5
    numeric=[(value(w+h*e)-value(w-h*e))/(2*h) for e in np.eye(4)]
    np.testing.assert_allclose(grad,numeric,atol=1e-8)
    weights=ss.fit(base,increments,t)
    assert np.all((weights>=0)&(weights<=1))

def test_hard_matches():
    # Direct PT005 prediction path for each calibration rank and the test score.
    for case in ns.CASES:
        d=ns.generate(73001,case,2048,64)
        (x,y),_,(c,cy),(test,ty)=d
        model=ns.train(d,'multi',73001,96,60,8,256)
        a=model[0]
        basis=ns.function_basis(a,x)
        b,ds=ss.components(c,a,basis)
        for rank in ss.RANKS:
            expected=ns.forward(c,ns.shrink(a,rank,basis))[0]
            np.testing.assert_array_equal(ss.combine(b,ds,np.arange(4)<rank).astype('f'),expected)
        direct=ns.evaluate(d,dict.fromkeys(ns.MODELS[:3],model))
        baseline=next(r for r in direct if r['method']=='adaptive' and r['rule']=='equal')
        ct=ns.targets(cy,ns.targets(y)[1])[0].astype(float)
        chosen=ss.choose(b,ds,ct,cy)['hard']
        assert chosen.sum()==baseline['rank']
        tb,td=ss.components(test,a,basis)
        q=ns.quality(ty,ss.combine(tb,td,chosen).astype('f'),.5)
        np.testing.assert_array_equal(q.mean(0),[baseline['ap'],baseline['rho']])

def test_stored():
    with open('pt006.tsv') as f:
        records=list(csv.DictReader(f,delimiter='\t'))
    assert len(records)==2400
    for start in range(0,len(records),5):
        samples={r['method']:r for r in records[start:start+5]}
        assert len(samples)==5
        assert float(samples['soft']['cal_loss'])<=min(float(r['cal_loss']) for r in samples.values())+1e-8

if __name__=='__main__':
    test_gradient()
    test_hard_matches()
    test_stored()
    print('Passed gradient, PT005 parity, and all 480 calibration checks.')
