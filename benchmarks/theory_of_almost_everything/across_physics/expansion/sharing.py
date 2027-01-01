"""Charge reuse of the same orbital correction across observed ions."""
from collections import defaultdict
from pathlib import Path
from functools import lru_cache
import struct
import numpy as np
from extend import data,task,SEED,write,rms
from language import seal,model,inputs
from edges import decode,tree
from budget import recode
from collect import ROMAN,ATOMIC

MODES=("global","specialists","nested","local")
N=32


def specification(name):
    s,r=name.split("_")
    q=ROMAN.index(r)+1
    return q,ATOMIC[s]-q


def basis(name,x):
    q,core=specification(name)
    def phi(level):
        n,l,_=level.T
        return np.column_stack([109737.*q*q/n**2,109737.*q*np.eye(4)[np.minimum(3,l.astype(int))]/n[:,None]**3])
    return phi(x[:,:3])-phi(x[:,3:])


def partition(names,mode):
    sets=defaultdict(list)
    for name in names:
        key=0 if mode=="global" else name if mode=="local" else specification(name)[1]
        sets[key].append(name)
    return list(sets.values())


def restore(xmap,blob):
    # No observed frequencies or splits enter this decoder.
    mode=MODES[blob[0]]
    pos=1
    for names in partition(xmap,mode):
        code=blob[pos]
        pos+=1
        if code>5:
            raise ValueError("invalid count")
        w=np.frombuffer(blob,dtype="<f4",count=max(0,code-1),offset=pos)
        pos+=4*len(w)
        for name in names:
            x=xmap[name]
            base=basis(name,x)[:,:code]@np.r_[1.,w] if code else np.zeros(len(x))
            n=4+struct.unpack_from("<I",blob,pos)[0]
            yield name,base+decode("H",x,blob[pos:pos+n])
            pos+=n
    if pos!=len(blob):
        raise ValueError("trailing bytes")


def run(dest):
    tasks={d["name"]:task(d) for d in data() if "q" in d}
    xmap={k:v.x for k,v in tasks.items()}
    scale={k:t.y[t.parts(SEED)[0]].std() for k,t in tasks.items()}
    bases={k:basis(k,x) for k,x in xmap.items()}
    parents={k:tree("H",x) for k,x in xmap.items()}
    refs={d["name"]:[set(s) for s in d["refs"]] for d in data() if "q" in d}

    def fit(keys,p,excluded=None):
        matrices=[]
        targets=[]
        for name in keys:
            t=tasks[name]
            valid=np.array([not excluded or not (excluded&r) for r in refs[name]])
            if not valid.any():
                continue
            # Give each training ion equal weight in squared normalised error.
            denom=scale[name]*np.sqrt(valid.sum())
            if excluded:
                # Even the normalisation must discard all quarantined lines.
                safe=t.y[valid].std()
                if safe==0:
                    continue
                denom=safe*np.sqrt(valid.sum())
            matrices.append(bases[name][valid,1:p]/denom)
            targets.append((t.y[valid]-bases[name][valid,0])/denom)
        if not targets:
            return None
        return np.linalg.lstsq(np.vstack(matrices),np.concatenate(targets),rcond=1.e-8)[0].astype("<f4")

    @lru_cache(None)
    def best(keys,e):
        candidates=[]
        for p in range(6):
            w=fit(keys,p) if p>1 else np.empty(0,dtype="<f4")
            blob=bytearray([p])
            blob.extend(w.tobytes())
            for name in keys:
                t=tasks[name]
                y=t.y
                b=bases[name][:,:p]@np.r_[1.,w] if p else 0.
                residual=y-b
                zeros=np.zeros_like(y)
                raw=seal(model([],[]),zeros,residual,e*scale[name])
                blob.extend(recode(zeros[:,None],raw,residual,parents[name]))
            candidates.append(bytes(blob))
        return min(candidates,key=lambda b:(len(b),b))

    def archive(names,mode,e):
        parts=[best(tuple(sorted(g)),e) for g in partition(sorted(names),mode)]
        return bytes([MODES.index(mode)])+b"".join(parts)

    def verify(names,blob,e):
        coords={k:xmap[k] for k in sorted(names)}
        out=dict(restore(coords,blob))
        assert out.keys()==coords.keys()
        assert all(np.max(abs(tasks[k].y-out[k]))<=e*scale[k] for k in names)
        return out

    rows=[]
    for e in (.03,.1,.3):
        for mode in MODES:
            blob=archive(tasks,mode,e)
            recovered=verify(tasks,blob,e)
            counts=[best(tuple(sorted(g)),e)[0] for g in partition(sorted(tasks),mode)]
            rows.append(dict(e=e,mode=mode,bytes=len(blob),base_codes=str(counts),
                             param_bytes=sum(4*max(p-1,0) for p in counts),packet=blob.hex()))
            if mode=="specialists":
                saved=blob
            if mode=="nested":
                assert saved[1:]==blob[1:]
        print(e,[(r["mode"],r["bytes"]) for r in rows[-4:]],flush=True)
    write(dest/"sharing.tsv",rows)
    # A paired size ladder. The prefixes overlap and are not fresh replications.
    ladder=[]
    for seed in range(120800,120800+N):
        names=np.random.default_rng(seed).permutation(list(tasks)).tolist()
        for count in (1,2,4,8,13):
            subset=names[:count]
            obs=sum(len(tasks[k].y) for k in subset)
            amounts={}
            for mode in ("global","specialists","local"):
                packet=archive(subset,mode,.1)
                amounts[mode]=len(packet)
            ladder.append(dict(seed=seed,n=count,points=obs,names=",".join(subset),**amounts))
    write(dest/"ladder.tsv",ladder)
    # Secondary grouping falsifier, after inspecting the primary byte counts.
    # Give random groups their partition for free, as for the true core labels.
    rng=np.random.default_rng(120993)
    sizes=list(map(len,partition(sorted(tasks),"specialists")))
    shuffles=[]
    for j in range(999):
        order=rng.permutation(sorted(tasks))
        sets=np.split(order,np.cumsum(sizes)[:-1])
        cost=1+sum(len(best(tuple(sorted(g.tolist())),.1)) for g in sets)
        shuffles.append(dict(draw=j,bytes=cost,groups="|".join(",".join(g) for g in sets)))
    write(dest/"random_groups.tsv",shuffles)
    # Held-out targets never enter the fit. The full four-term model is fixed.
    transfer=[]
    for name,t in tasks.items():
        core=specification(name)[1]
        sources=set.union(*refs[name])
        for option in ("bare","global","specialists","clean_core"):
            others=[k for k in tasks if k!=name and (option=="global" or specification(k)[1]==core)]
            w=fit(others,5,sources if option=="clean_core" else None)
            if option=="bare":
                w=np.zeros(4)
            if w is None:
                transfer.append(dict(name=name,option=option,rms="",normalised="",success="",coefs=""))
                continue
            err=rms(t.y-bases[name]@np.r_[1.,w])
            transfer.append(dict(name=name,option=option,rms=err,normalised=err/scale[name],
                                 success=int(err<=.1*scale[name]),coefs=w.tobytes().hex()))
    write(dest/"transfer.tsv",transfer)


if __name__=="__main__":
    run(Path("results"))
