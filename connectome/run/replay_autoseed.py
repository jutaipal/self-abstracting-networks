"""Rescore complete saved histograms. No randomisations or changes to the original run."""
import ast,csv,ctypes as ct,json,os,subprocess,tempfile
from pathlib import Path
import numpy as np
from graph_autoseed import decode,indexed
with tempfile.TemporaryDirectory() as tmp:
    lib=Path(tmp)/'deletion.so'
    subprocess.run([os.environ.get('CC','cc'),'-std=c11','-O3','-Wall','-Wextra','-Werror',
        '-shared','-fPIC',str(Path(__file__).with_name('deletion_keys.c')),'-o',str(lib)],check=True)
    kernel=ct.CDLL(str(lib)).deletion_keys
kernel.argtypes=[ct.c_uint,ct.c_size_t,ct.c_void_p,ct.c_void_p,ct.c_void_p]
kernel.restype=ct.c_int

def records(graphs,roles):
    # Fixed role multiset per size. Relabelling a single vertex changes this
    # multiset and thus cannot produce another candidate in the same screen.
    n=len(roles)
    if not 2<=n<=8 or any(not 0<=x<=255 for x in roles):raise ValueError('role range')
    if any(len(g)!=n or any(not 0<=r<1<<n for r in g) for g in graphs.values()):
        raise ValueError('invalid rows')
    rows=np.ascontiguousarray(list(graphs.values()),dtype=np.uint8)
    col=np.ascontiguousarray(roles,dtype=np.uint8)
    out=np.empty((len(rows),n+1),np.uint64)
    if kernel(n,len(rows),rows.ctypes.data,col.ctypes.data,out.ctypes.data):
        raise ValueError('invalid graph')
    tags=[tuple(sorted(roles[:i]+roles[i+1:])) for i in range(n+1)]
    invalid=(1<<64)-1
    for p,v in zip(graphs,out.tolist()):
        if v[n]==invalid:raise ValueError('disconnected graph')
        yield p,(tags[n],v[n]),[(tags[i],x) for i,x in enumerate(v[:-1]) if x!=invalid]

def screen(parent,scores):
    if len(parent) not in (0,2):raise ValueError('pilot supports 4 and 6 node parents')
    roles=(0,)*4+(1,)*len(parent)
    def stream():
        for width in (1,2):
            graphs={p:decode(parent+p) for p,z in scores.items() if z>0 and len(p)==width}
            yield from records(graphs,roles+(2,)*width)
    return indexed(stream(),scores)

def replay(d,cache):
    par=d['parameters']
    if par['motif']!=4095:raise ValueError('clique root required')
    screens={}
    for r in d['rows']:
        parent=tuple(r['parent'])
        if len(parent)>2:continue
        if screens.setdefault(parent,r['cache'])!=r['cache']:raise ValueError('ambiguous cache')
    if not screens:raise ValueError('no eligible screens')
    for parent,folder in screens.items():
        if len(folder)!=24 or any(c not in '0123456789abcdef' for c in folder):raise ValueError('cache key')
        with (cache/folder/'scores.tsv').open() as f:
            rows={ast.literal_eval(r['path']):r for r in csv.DictReader(f,delimiter='\t')}
        scores={}
        for p,r in rows.items():
            z=float(r['excess'])*par['draws']
            if abs(z)>=2**51 or abs(z-round(z))>.25:raise ArithmeticError('inexact score')
            scores[p]=round(z)
        peaks,shoulders,ties=screen(parent,scores)
        old={tuple(r['path']) for r in d['rows'] if tuple(r['parent'])==parent and r['pass']}
        passed={p for p in peaks|set(shoulders) if float(rows[p]['adjusted_p_positive'])<=par['alpha']/par['max_tests']}
        yield dict(parent=parent,cache=folder,observed_types=len(rows),peaks=sorted(peaks),
            shoulders=sorted(shoulders.items()),ties=sorted(ties),passed=sorted(passed),
            legacy_only=sorted(old-passed),new_only=sorted(passed-old))
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('snapshot',type=Path);ap.add_argument('cache',type=Path)
    args=ap.parse_args()
    for row in replay(json.loads(args.snapshot.read_text()),args.cache):
        print(json.dumps(row),flush=True)
