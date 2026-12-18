import numpy as np
from benchmark import generate,contrasts,design,ridge_path,learn_groups,source_fingerprints,fit_methods,best_ridge,evaluate
def main():
    d1=generate(68110,'mixed',replica=0);d2=generate(68110,'mixed',replica=1)
    for n in ('source_x','source_y','train_x','val_x','val_y','test_x','test_true','panel_true','true_A'):assert np.array_equal(getattr(d1,n),getattr(d2,n)),n
    assert not np.array_equal(d1.train_y,d2.train_y)
    d=len(d1.p);a,b=contrasts(d1.panel_true,d)
    assert np.isfinite(b).all()
    # Exact ridge predictions compared to direct augmented normal equations.
    rng=np.random.default_rng(2);X=rng.normal(size=(25,9));y=rng.normal(size=25)
    _,ic,w=next(ridge_path(X,y,[3.],False));Z=np.column_stack([np.ones(len(X)),X]);G=Z.T@Z;G[1:,1:]+=3*np.eye(9)
    assert np.allclose(np.r_[ic,w],np.linalg.solve(G,Z.T@y))
    # Source-only group learning no access to target labels.
    b,rel,w,s=source_fingerprints(d1);A=learn_groups(d1,6,True,b,rel,w,s)
    assert A.shape==(d,6) and np.all(np.isin(A,[0,1])) and np.max(A.sum(1))<=2
    # Exact local rewire identity used by proposal ranking.
    k=6;Z=(d1.train_x-d1.p)@A;U=d1.train_x-d1.p;j=3
    coef=rng.normal(size=design(d1.train_x,d1.p,A).shape[1]);B=A.copy();B[j]=np.eye(k)[2];delta=B[j]-A[j]
    i,l=np.triu_indices(k,0);Q=np.zeros((k,k));Q[i,l]=coef[k:];Q=(Q+Q.T)/2
    change=U[:,j]*(coef[:k]@delta+2*Z@Q@delta)+U[:,j]**2*(delta@Q@delta)
    assert np.allclose(design(d1.train_x,d1.p,B)@coef-design(d1.train_x,d1.p,A)@coef,change)
    m=best_ridge(d1,d1.train_x.mean(0),d1.true_A,discrete=True);z=evaluate(d1,m)
    assert abs(z['primitive_jaccard']-1)<1e-12 and abs(z['subspace_alignment']-1)<1e-12
    assert 0<=z['active_pair_recovered_fraction']<=1
    print('replica invariants, ridge, learned membership and exact rewrite identity passed')
if __name__=='__main__':main()
