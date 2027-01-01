"""Whole-map equation assembly via SAN's native hierarchical subgraph compiler."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from pathlib import Path
import gzip,json
import numpy as np
from san.hasa.polynomial_hierarchy import analyse_subgraphs, decode_hierarchy, _read_blocks
from san.hasa.polynomial_graph import _emit
from translate import balanced, port
from maps import RESULTS,decode,get_terms
from sources import load

BLOCK=24

@lru_cache(maxsize=None)
def local(values):
    original=_emit(balanced(port(i,v) for i,v in enumerate(values)), len(values))
    cat=analyse_subgraphs(original,max_definitions=3,beam_width=1,max_body_ops=8)
    winner,graph=cat.convert()
    np.testing.assert_array_equal(graph.eval_batch(np.eye(len(values))),values)
    deep=max(v.depth for v in cat.forms)
    return dict(code=winner.code,depth=winner.depth,defs=winner.definitions,calls=winner.calls,
                considered=len(cat.forms),deepest=deep,inline=cat.forms[0].bits)

def compile_map(model):
    # Hidden variables are genuine common sums of inputs. Output equations may
    # consume both these variables and any remaining direct input coordinates.
    n=len(model.ids)
    raw=model.residual.T if model.transposed else model.residual
    outputs=[[(int(i),int(col[i])) for i in np.flatnonzero(col)] for col in raw.T]
    hidden=[]
    for t,(u,v) in enumerate(get_terms(model)):
        hidden.append(u)
        for i,g in v:
            outputs[i].append((n+t,g))
    bodies=[]; index={}; uses=Counter(); audit=[]; eq=[]
    for fields in hidden+outputs:
        row=[]
        for j in range(0,len(fields),BLOCK):
            pairs=fields[j:j+BLOCK]
            weights=tuple(v for i,v in pairs)
            if weights not in index:
                entry=local(weights)
                idx=len(bodies)
                index[weights]=idx
                bodies.append(entry['code'])
                audit.append({k:v for k,v in entry.items() if k!='code'})
            idx=index[weights]
            uses[idx]+=1
            row.append([idx,[i for i,v in pairs]])
        eq.append(row)
    stats=dict(bodies=len(bodies),pieces=sum(uses.values()),hidden=len(hidden),
               max_depth=max(a['depth'] for a in audit),deepest_candidate=max(a['deepest'] for a in audit),
               inline_bits=sum(a['inline'] for a in audit),chosen_bits=sum(map(len,bodies)),
               per_use_depth=dict(sorted(Counter(audit[i]['depth'] for row in eq for i,_ in row).items())),
               per_use_defs=dict(sorted(Counter(audit[i]['defs'] for row in eq for i,_ in row).items())),
               predicted_outputs=len(outputs))
    nested=[i for i,a in enumerate(audit) if a['depth']>=2]
    if nested:
        i=nested[0]
        stats['example']=dict(body_id=i,blocks=[[[node.op,list(node.inputs),node.var_idx,
            node.coeff.to_str() if node.coeff else None]for node in b.nodes]for b in _read_blocks(bodies[i])],
            source=['f'+str(t) if t<len(hidden) else model.ids[t-len(hidden)] for t,row in enumerate(eq) if any(x==i for x,_ in row)])
    obj=dict(ids=model.ids,hidden=len(hidden),bodies=bodies,equations=eq)
    return obj,stats

def read(p):
    return json.loads(gzip.decompress(Path(p).read_bytes()))

@lru_cache(maxsize=20000)
def body(code):
    return decode_hierarchy(code)

def execute(obj,x):
    x=np.atleast_2d(x)
    n=len(obj['ids']); h=obj['hidden']
    assert x.shape[1]==n and len(obj['equations'])==n+h
    pool=np.zeros((len(x),2*n+h))
    pool[:,:n]=x
    for j,row in enumerate(obj['equations']):
        for idx,bindings in row:
            assert max(bindings)<n+(h if j>=h else 0)
            b=body(obj['bodies'][idx])
            assert len(bindings)==b.n_inputs
            pool[:,n+j]+=b.eval_batch(pool[:,bindings])
    return pool[:,n+h:]

def expand(obj):
    """Read each small linear block on a full local basis, substitute hidden sums."""
    n=len(obj['ids']);h=obj['hidden']
    coeffs=[]
    for code in obj['bodies']:
        g=body(code)
        assert {node.op for node in g.nodes} <= {'var','const','add','mul'}
        degrees=[]
        for op in g.nodes:
            if op.op=='var':ds={1}
            elif op.op=='const':
                assert op.coeff.q==1 and op.coeff.p>0
                ds={0}
            else:
                a,b=[degrees[k] for k in op.inputs]
                ds=(a|b if op.op=='add' else {i+j for i in a for j in b})
            degrees.append(ds)
        assert degrees[g.root_id]=={1}
        v=g.eval_batch(np.eye(g.n_inputs))
        np.testing.assert_array_equal(v,v.astype(np.int64))
        coeffs.append(v.astype(np.int64).tolist())
    defns=[]
    w=np.zeros((n,n),np.int64)
    for j,row in enumerate(obj['equations']):
        y=Counter()
        for i,keys in row:
            for k,v in zip(keys,coeffs[i],strict=True):
                if k<n:y[k]+=v
                else:
                    assert j>=h and k<n+h
                    for u,g in defns[k-n].items():y[u]+=g*v
        if j<h:defns.append(y)
        else:
            for i,c in y.items():w[i,j-h]=c
    return w

def run(folder,dest):
    import time
    for tag,mode in [('worm','selected'),('worm','mixed'),('gap','selected'),('fly','selected'),('all','selected')]:
        s=time.monotonic()
        name=tag+'_'+mode
        ids,w=load(folder,tag)
        obj,stats=compile_map(decode((RESULTS/(name+'.cgm')).read_bytes()))
        file=dest/(name+'.hier.json.gz')
        file.write_bytes(gzip.compress(json.dumps(obj,separators=(',',':')).encode(),mtime=0))
        obj=read(file)
        assert list(ids)==obj['ids']
        np.testing.assert_array_equal(expand(obj),w)
        rng=np.random.default_rng(270112)
        x=rng.integers(-11,12,(8,len(w)))
        np.testing.assert_array_equal(execute(obj,x),x@w)
        stats.update(bytes=file.stat().st_size,wrong_entries=0,entries=w.size,integer_probes=8)
        (dest/(name+'_hier.json')).write_text(json.dumps(stats,indent=2)+'\n')
        print(name,round(time.monotonic()-s,2),{k:v for k,v in stats.items() if k!='example'},flush=True)
        body.cache_clear()

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('dest',type=Path)
    args=p.parse_args()
    run(args.folder,args.dest)
