"""Null control for dce7844's matrix projection estimator. Independent Gaussian inputs."""
import csv
import numpy as np
from san.hasa.experimental_direction import estimate_empirical_projection


def run(seed, p):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(64, p))
    y = rng.normal(size=64)
    xt = rng.normal(size=(1024, p))
    yt = rng.normal(size=1024)
    fit = estimate_empirical_projection(x, y[:,None], axes=('target',))
    # With one residual, the fitted direction is the projection of centred y
    # onto the centred column span up to a sign. The API only returns loadings.
    # Use minimum-norm coefficients to test that same fit on independent cases.
    xc = x - x.mean(0)
    b = np.linalg.lstsq(xc, y - y.mean(), rcond=1e-10)[0]
    r2 = fit['target']**2
    assert np.isclose(r2, np.corrcoef(xc@b, y)[0,1]**2, atol=1e-9)
    return (seed,p,r2,np.corrcoef(xt@b,yt)[0,1]**2)


if __name__ == '__main__':
    with open('null_projection.csv', 'w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['seed','width','fit_squared_correlation','fresh_squared_correlation'])
        for width in (1,8,32,80):
            rows = [run(i,width) for i in range(93001,93041)]
            writer.writerows(rows)
            scores = np.array(rows)[:,2:]
            print(width, 'mean squared correlation on fit and fresh',scores.mean(axis=0),
                  'fit squared correlation >0.99', np.sum(scores[:,0]>.99))
