"""Analytic separability ceiling for four conditional interference visibilities."""
import json
import numpy as np
from simulate import X,Y,Z,I
from tables import OUT,read,save

EDGES = ((0,1),(2,3),(0,2),(1,3))


def maximum(phi):
    c,s = abs(np.cos(phi/2)),abs(np.sin(phi/2))
    return c if c>=s else 1/(2*s)


def observable(phi):
    u = np.diag(np.exp(1j*phi*np.array([1,-1,-1,1])/4))
    return u@(np.kron(X,I)+np.kron(I,X))@u.conj().T/2


def saturating(phi):
    c,s = np.cos(phi/2),np.sin(phi/2)
    x = np.sign(c)*min(1.,abs(c)/max(abs(s),1.e-15))
    w = np.sqrt(1-x*x)
    rho = np.zeros((4,4),complex)
    for sign in (-1,1):
        a = (I+x*X+sign*w*Y)/2
        b = (I+x*X-sign*np.sign(s)*w*Z)/2
        rho += (np.kron(a,b)+np.kron(b,a))/4
    return rho


def projected(gram,phi):
    phases = np.exp(1j*phi*np.array([1,-1,-1,1])/4)
    return np.stack([np.real(gram[...,a,b]*phases[a].conjugate()*phases[b])
                     for a,b in EDGES],axis=-1)


def audit(phi,seed):
    h = observable(phi)
    bound = maximum(phi)
    rho = saturating(phi)
    np.testing.assert_allclose(rho.diagonal(),.25,atol=1e-13)
    assert np.linalg.eigvalsh(rho).min()>-1e-13
    np.testing.assert_allclose(projected(4*rho,phi),bound,atol=1e-12)
    np.testing.assert_allclose(np.trace(h@rho),bound,atol=1e-12)
    # Independent random product states.
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((2,2048,2))+1j*rng.standard_normal((2,2048,2))
    v /= np.linalg.norm(v,axis=2)[...,None]
    kets = (v[0,:,:,None]*v[1,:,None,:]).reshape(-1,4)
    product_max = np.einsum("bi,ij,bj->b",kets.conj(),h,kets).real.max()
    assert product_max<=bound+1e-12
    # Completely positive path-preserving channels, with arbitrary environments.
    e = rng.normal(size=(128,4,3))+1j*rng.normal(size=(128,4,3))
    e /= np.linalg.norm(e,axis=2)[...,None]
    gram = e@e.conj().transpose(0,2,1)
    err = abs(np.trace(gram@h,axis1=1,axis2=2).real/4-projected(gram,phi).mean(axis=-1)).max()
    assert err<1e-12
    # Dephase the source qubit completely. Probe-only fringes survive exactly.
    phase = np.exp(1j*phi*np.array([1,-1,-1,1])/4)
    ideal = np.outer(phase,phase.conj())
    classical = ideal*np.kron(np.eye(2),np.ones((2,2)))
    np.testing.assert_allclose(projected(classical,phi),[1,1,0,0],atol=1e-12)
    assert np.linalg.eigvalsh(classical.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)).min()>-1e-12
    return dict(phi=phi,seed=seed,ceiling=bound,attained=np.trace(h@rho).real,
                product_max=product_max,channel_max_error=err,one_direction_mean=.5)


def main():
    plan = json.loads((OUT/"plan.json").read_text())
    targets = [float(a["phi"]) for a in read(OUT/"experiment.tsv")]
    rows = []
    for j,phi in enumerate(targets+list(np.linspace(-2*np.pi,2*np.pi,129))):
        info = audit(phi,75001+j)
        # Conservative edge projection in the assumed diagonal noise model.
        lower = plan["vis_min"]*np.cos(plan["local_error"])*np.cos(plan["phase_error"]/2)
        delta = lower-info["ceiling"]
        rows.append(dict(**info,assumed_lower=lower,margin=delta))
    save("channels.tsv",rows)


if __name__=="__main__":
    main()
