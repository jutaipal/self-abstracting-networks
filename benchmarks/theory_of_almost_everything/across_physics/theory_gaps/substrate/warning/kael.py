"""Recheck selected numerical examples at a pinned revision, excluding expensive suites."""
import ast
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
from typing import Dict,List,Tuple
import numpy as np


def numerical(folder):
    for line in Path(__file__).with_suffix('.sha256').read_text().splitlines():
        digest,f=line.split()
        assert hashlib.sha256((folder/f).read_bytes()).hexdigest()==digest,f
    results={}
    for name,functions,key in [
        ('nested_solver_depth_identifiability',
         ['generate_depth_d_universe','build_nested_features','run_synthetic_depth_elbow_test'],
         'synthetic_depth_elbow'),
        ('multilevel_generating_system_bridge',['run_unified_lattice_zero_refit_test'],
         'astra_unified_lattice_zero_refit'),
        ('prime_riemann_universe_mdl',['elias_gamma_bits','analyze_universe_mdl_landscape'],
         'universe_mdl_landscape')]:
        # Isolate only named functions and their direct helpers from pinned scripts.
        module=ast.parse((folder/('run_'+name+'.py')).read_text())
        module.body=[n for n in module.body if isinstance(n,ast.FunctionDef) and n.name in functions]
        env=dict(globals())
        exec(compile(module,name,'exec'),env)
        observed=env[functions[-1]]()
        old=json.loads((folder/(name+'_results.json')).read_text())[key]
        results[key]=dict(exact_archive_equal=observed==old,computed=observed)
    return results


def support(x):
    return [int(np.count_nonzero(x)),int(np.count_nonzero(abs(np.fft.fft(x))>1e-8))]


def check():
    # Signed integer DC and nonzero spike of fixed size. Include cancellation controls.
    sizes={}
    for n in range(3,1025):
        h=np.ones(n)
        h[0]+=4
        d=np.fft.fft(h)
        assert support(h)==[n,n] and np.allclose(d[1:],4,rtol=0,atol=1e-8)
        assert abs(d[0]-n-4)<1e-8
        if n in [3,4,16,256,1024]:
            sizes[n]=dict(dense=support(h),hybrid=2,constant=support(np.ones(n)),
                          impulse=support(h-1),cancel_position=support(h-5),
                          cancel_dc=support(n*(h-1)-4))
    # Exhaust small closed systems and an invisible-edit condition with a swap.
    states=np.arange(4)
    updates=np.array(list(itertools.product(states,repeat=4)))
    totals=dict(checked=0,closed=0,closed_invisible=0,diverging=0,other_projection_closed=0)
    for values in itertools.product(range(2),repeat=4):
        c=np.asarray(values)
        next_c=c[updates]
        collision=(c[:,None]==c[None,:])&(next_c[:,:,None]!=next_c[:,None,:])
        closed=~collision.any(axis=(1,2))
        exists=np.logical_or.reduce([(next_c==np.asarray(v)[c]).all(axis=1)
                                     for v in itertools.product(range(2),repeat=2)])
        assert np.array_equal(closed,exists)
        totals['checked']+=len(closed)
        totals['closed']+=int(closed.sum())
        totals['diverging']+=int((~closed).sum())
        # See whether a different, nonconstant projection has a deterministic update.
        alternative=np.zeros(len(updates),bool)
        for t in itertools.product(range(2),repeat=4):
            if len(set(t))==2:
                h=np.asarray(t)
                z=h[updates]
                alternative|=~((h[:,None]==h[None,:])&(z[:,:,None]!=z[:,None,:])).any(axis=(1,2))
        totals['other_projection_closed']+=int((~closed&alternative).sum())
        if c[0]==c[1]:
            totals['closed_invisible']+=int(closed.sum())
            u=updates[closed]
            a=np.zeros(len(u),int)
            b=np.ones(len(u),int)
            for _ in range(16):
                a=u[np.arange(len(u)),a]
                b=u[np.arange(len(u)),b]
                assert np.array_equal(c[a],c[b])
    dft=np.fft.fft([5,1,1,1])
    assert np.all(dft.imag==0)
    # Third template specializes a spike at index 0. Compare two equal-length
    # mode tags, two signed 5-bit values, optional 8-bit location, 32-bit fee.
    price=[]
    for copies in (1,4,5,16):
        pair=special=0
        for i in range(copies):
            dc,amp=i%7+1,i%9+2
            original=np.full(256,dc)
            original[0]+=amp
            params=format(dc,'05b')+format(amp,'05b')
            for template,stream in [(False,'00'+params+'00000000'),(True,'01'+params)]:
                restored=np.full(256,int(stream[2:7],2))
                restored[0 if template else int(stream[12:],2)]+=int(stream[7:12],2)
                assert np.array_equal(original,restored)
                if template:
                    special+=len(stream)
                else:
                    pair+=len(stream)
        price.append(dict(copies=copies,pair=pair,specialized=special+32))
    return dict(sizes=sizes,n_checked=1022,dft4=dft.real.astype(int).tolist(),
                closure=totals,illustrative_prices=price)


if __name__=='__main__':
    payload=dict(wigner=check(),siblings=numerical(Path(sys.argv[1])))
    Path(sys.argv[2]).write_text(json.dumps(payload,sort_keys=True,separators=(',',':'))+'\n')
