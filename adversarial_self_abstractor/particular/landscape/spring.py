"""A known, unit-magnitude feature z with target 2z on rare cases.
All objectives divided by p. Only the effect of parameterisation is tested.
"""
from itertools import product
import csv
import numpy as np


def main():
    runs = []
    # Gradient descent with common step 0.02 in the rescaled loss.
    schemes = ('cold','warm','temporary','injected','analytic','refit')
    for rho, name in product((0.25,0.75,1.0,1.10,1.25),schemes):
        t = 1.0 if name=='warm' else 0.05
        start = t
        linear = name in ('injected','analytic')
        for it in range(5000):
            if name=='analytic':
                t=2/(1+rho)
                break
            if name=='refit':  # analytic LS refit with common dictionary
                t=2**(1/3)
                break
            price = rho/121 if name=='temporary' and it<2000 else rho
            if linear:
                # gradient on the supplied z compared against a closed-form check
                grad = 2*(t-2)+2*price*t
            else:
                # Single-coordinate partial derivative, all three updated at once
                grad = 2*((t**3-2)*t**2 + price*t)
            t -= 0.02*grad
        a = t if linear else t**3
        loss = (a-2)**2
        cost = loss + rho*(t*t if linear else 3*t*t)
        if linear:
            assert abs(t - 2/(1+rho))<1e-8
        elif name!='refit':
            assert abs((t**3-2)*t**2 + rho*t)<1e-7
            assert (t<1e-6) == (name=='cold' or rho==1.25)
        runs.append([rho,name,start,*(f'{v:.10g}' for v in (t,a,loss,loss/121,cost))])
    # Independent numerical test of the factorisation and AM-GM lower bound.
    rng = np.random.default_rng(292901)
    w = rng.uniform(-2,2,(10000,3))
    a = w.prod(axis=1)
    x = np.cbrt(np.abs(a))
    for rho in (0.25,0.75,1.0,1.10,1.25):
        actual = (a-2)**2 + rho*(w*w).sum(axis=1)
        mincost = 4 + x*x*((x-1)**2*(x*x+2*x+3)+3*(rho-1))
        assert np.all(actual+1e-10 >= mincost)
        assert np.allclose((x**3-2)**2 + 3*rho*x*x,mincost,rtol=0,atol=1e-10)
    with open('spring.csv','w',encoding='utf8',newline='') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow('rho policy start final amplitude rare_mse natural_mse objective_over_p'.split())
        out.writerows(runs)


if __name__=='__main__':
    main()
