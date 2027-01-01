"""Use SC and the urHASA writer to construct scales and nuisance-free contrasts."""
import csv
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import ai_zeros
from scipy.linalg import null_space
from scipy.optimize import linprog

from compose import bind,join,length
from san.hasa.urhasa import Language,Op,Writer,learn

D = 6.62607015e-34/(2*np.pi*1.67492750056e-27)
G = 9.804925
C = 299792458.


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(file,record):
    file.write_text(json.dumps(record,sort_keys=True,indent=2,allow_nan=False,
        default=lambda v:v.tolist())+'\n')


def scales():
    registry = dict(field={'g':(0,1,-2)},motion={'D':(0,2,-1)},clock={'c':(0,1,-1)})
    terms,record = {},{}
    for name in ('motion','clock'):
        plan = bind('field',name)
        a,b = join(plan)
        terms[name],packet = length({**registry[a],**registry[b]})
        record[name] = dict(plan=plan.to_dict(),translation=packet)
    ell = terms['motion'](D=D,g=G)
    # A survey provides potential in m^2/s^2. Unit acceleration turns the
    # clock's length scale back into a potential scale.
    c2 = terms['clock'](c=C,g=1.)
    np.testing.assert_allclose([ell,c2],[(D*D/G)**(1/3),C*C],rtol=2e-14,atol=0)
    return ell,c2,record


def contrast():
    # Find a bilinear scalar f^T M y invariant to y -> y + a + b*f
    # for every baseline f. Derive M from the nuisance probes with f a
    # basis vector or pairwise sum, then synthesise a sparse evaluation.
    I = np.eye(3,dtype=int)
    rows = [np.outer(f,np.ones(3)) for f in I]
    rows += [np.outer(f,f) for f in list(I)+[u+v for u,v in combinations(I,2)]]
    A = np.array(rows).reshape(-1,9)
    kernel = null_space(A)
    assert kernel.shape==(9,1)
    vector = kernel[:,0]/abs(kernel[:,0]).max()
    M = np.rint(vector*np.sign(vector[1])).astype(int).reshape(3,3)
    assert np.any(M) and not (A@M.ravel()).any()
    pack = lambda x:tuple(map(int,x.ravel()))
    atoms = {f'p{i}{j}{k}':(i,j,k) for i in range(3)
             for j,k in combinations(range(3),2)}
    ops = [Op(lab,0,lambda i=i,j=j,k=k:pack(np.outer(I[i],I[j]-I[k])))
           for lab,(i,j,k) in atoms.items()]
    for name,fn in (('add',np.add),('sub',np.subtract)):
        ops.append(Op(name,2,lambda a,b,fn=fn:pack(fn(a,b))))
    target = Language('contrasts',ops)
    source = Language('invariants',[Op('witness',0,lambda:pack(M))])
    w = learn(source,target,symbols=lambda n:(),max_ops=5,budget=40000,rounds=2)
    assert not w.missing
    packet = w.encode()
    expr = Writer.decode(packet,source,target,symbols=lambda n:()).write(('witness',))
    assert target.evaluate(expr)==pack(M)

    def weights(f):
        def ev(term):
            name,*args = term
            if name in atoms:
                i,j,k = atoms[name]
                return f[i]*(I[j]-I[k])
            x,y = map(ev,args)
            return x+y if name=='add' else x-y
        w = ev(expr)
        np.testing.assert_allclose(w,f@M,atol=1e-11,rtol=1e-12)
        np.testing.assert_allclose(w@np.ones(3),0,atol=1e-10)
        np.testing.assert_allclose(w@f,0,atol=1e-8)
        return w
    return weights,dict(M=M,expr=expr,packet=packet,attempts=w.history[-1].attempts)


def levels(ell,n=9):
    roots = -ai_zeros(n)[0]
    z = ell/np.cbrt(2)
    unit = G*z/(2*np.pi*D)
    return z,unit,roots


def distance(f,s,error):
    # Independent minimax check over free offset and scale using a primal LP.
    x = np.column_stack([np.ones(len(f)),(f-f.mean())/np.ptp(f)])
    bounds = [(None,None),(None,None),(0,None)]
    sol = linprog([0.,0.,1.],A_ub=np.vstack([np.c_[x,-error],np.c_[-x,-error]]),
                  b_ub=np.r_[s,-s],bounds=bounds,method='highs')
    if not sol.success:
        raise ValueError(sol.message)
    return sol.fun


def plan(folder,out):
    out.mkdir(parents=True,exist_ok=True)
    ell,c2,recipes = scales()
    weight,recipe = contrast()
    save(out/'writer.json',dict(scales=recipes,contrast=recipe))
    z,unit,roots = levels(ell)
    rows = read(folder/'lines.csv')
    assert len(rows)==9 and set(rows[0])=={'id','i','j','error'}
    i,j = np.array([(int(r['i'])-1,int(r['j'])-1) for r in rows]).T
    def freq(r):
        return unit*(r[j]-r[i])
    airy = freq(roots)
    wkb = freq((1.5*np.pi*(np.arange(1,10)-.25))**(2./3))
    equal = (j-i)*unit*(roots[2]-roots[0])/2
    models = dict(airy=airy,wkb=wkb,equal=equal)
    e = np.array([float(r['error']) for r in rows])
    ids = [r['id'] for r in rows]
    assert all(t.startswith('rabi') for t in ids[:5])
    options = []
    for t in combinations(range(5),3):
        ix = list(t)
        f = airy[ix]
        if len(set(f))<3:
            continue
        w = weight(f)
        w /= abs(w)@e[ix]
        centers = {k:w@(model[ix]-f) for k,model in models.items()}
        for k,v in centers.items():
            np.testing.assert_allclose(abs(v),distance(f,models[k][ix]-f,e[ix]),atol=1e-7)
        options.append(dict(ix=ix,weights=w,centers=centers,precision=np.sum(e[ix])))
    winners = {name:max(range(len(options)),key=lambda j:abs(options[j]['centers'][name]))
               for name in ('wkb','equal')}
    winners['precision'] = min(range(len(options)),key=lambda j:options[j]['precision'])
    report = dict(ids=ids,frequency=models,triples=options,choice=winners)
    h = read(folder/'heights.csv')
    assert set(h[0])=={'level','stat','syst'}
    scans = {}
    for ix in range(5,len(rows)):
        scans[ids[ix]] = dict(values=[float(airy[ix])]*3,error=e[ix],separation=0.)
    ks = [.5,1.,2.]
    for row in h:
        level = int(row['level'])
        sigma = np.hypot(float(row['stat']),float(row['syst']))
        vals = np.array(ks)*z*roots[level-1]*1e6
        scans['h'+str(level)] = dict(values=vals,error=sigma,separation=min(np.diff(vals))/sigma)
    report['scale'] = dict(k=ks,scans=scans,choice=max(scans,key=lambda s:scans[s]['separation']))
    clocks = read(folder/'clocks.csv')
    assert set(clocks[0])=={'id','potential','survey_error','clock_error_e18'}
    factors = [0.,.99,1.,1.01,2.]
    sites = {}
    for r in clocks:
        shift = float(r['potential'])*1e18/c2
        sigma = np.hypot(float(r['clock_error_e18']),float(r['survey_error'])*1e18/c2)
        sites[r['id']] = dict(pred=shift*np.array(factors),sigma=sigma,separation=.01*shift/sigma)
    report['clock'] = dict(sites=sites,factors=factors,
        choice=max(sites,key=lambda s:sites[s]['separation']),
        precision=min(sites,key=lambda s:sites[s]['sigma']),
        span=max(sites,key=lambda s:sites[s]['pred'][2]))
    save(out/'forecast.json',report)


if __name__=='__main__':
    plan(*map(Path,sys.argv[1:]))
