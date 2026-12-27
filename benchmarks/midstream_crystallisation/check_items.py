from item_ladder import *


def parity():
    data,_,report=h.world(90601,False,True)
    x,mask,y,b,q=data
    z=fit(x,*np.where(mask),y[mask],b,q)[1778]
    ref=hv.refit(data)
    for inputs in (x,report[2]):
        np.testing.assert_allclose(predict(inputs,z),ref(inputs),atol=1e-10,rtol=1e-10)
    print('Original NumPy refit parity passed at 1778 on familiar and new inputs')


if __name__=='__main__':
    parity()
    print('smoke rows',len(run(91999)))
    # One independent dense update on each shape verifies the scaling in C.
    for seed in range(FIRST,FIRST+COUNT):
        sets,checks,report = design(seed)
        for (b,d),(x,i,j,y,w,q) in sets.items():
            if d>8:
                smaller = sets[b,d//2]
                for a,c in zip((i,j,y),smaller[1:4]):
                    np.testing.assert_array_equal(a[:len(c)],c)
            if seed==FIRST:
                l = w@q
                a = np.tanh(x@w).reshape(2,-1,6)
                X = x.swapaxes(-1,-2)
                def deriv(z):
                    u,v = z
                    g = np.zeros((len(u),len(v)))
                    g[i,j] = (y-(u@v.T)[i,j])*(8/(b*d))
                    return np.stack([g@v,g.T@u])
                dz = deriv(a@q)
                dw = X@((dz@q.T)*(1-a*a)).reshape(2,8,b,6)
                dq = (a.swapaxes(-1,-2)@dz).sum(0)
                dl = X@deriv((x@l).reshape(2,-1,2)).reshape(2,8,b,2)
                ref = np.concatenate([(z+rate*(g-h.RIDGE*z)).ravel()
                                      for z,g,rate in [(w,dw,h.RATE),(q,dq,h.HEAD_RATE),(l,dl,h.RATE)]])
                np.testing.assert_allclose(fit(x,i,j,y,w,q,(1,))[1],ref,atol=1e-12,rtol=1e-12)
        if seed<FIRST+COUNT//2:
            ctrl,cc,rr=design(seed,True)
            for key,data in sets.items():
                for a,c in zip(data,ctrl[key]):
                    np.testing.assert_array_equal(abs(a),abs(c))
            for a,c in zip(checks,cc):
                np.testing.assert_array_equal(abs(a),abs(c))
            for a,c in zip(report,rr):
                np.testing.assert_array_equal(a,c)
    print('Nine dense gradients, nested degree, split and paired corruption checks passed')
    for flag,file in [(False,'raw.tsv'),(True,'scramble.tsv')]:
        with (OUT/file).open() as f:
            saved = [r for r in csv.reader(f,delimiter='\t') if r[0]==str(FIRST)]
        assert saved==[list(map(str,r)) for r in run(FIRST,flag)]
        print('Replayed',file,'first seed exactly')
