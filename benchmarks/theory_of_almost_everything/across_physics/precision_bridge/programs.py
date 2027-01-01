"""Post hoc bounded prefix-code search. No candidate receives the correct phase."""
import csv
import gzip
import numpy as np
from mpmath import mp
from generate import OUT, save, SEEDS

# One nibble per token. The number and order of requested outputs is given.
VOCAB = 'xz1rcsd+-*gq'
BASE = 'rcsd'
OPS = '+-*'


def expressions(X, role, shared, limit=5):
    """Enumerate all ordered trees by token count, without numeric pruning."""
    x, z = X.T
    atoms = {'1':np.ones_like(x)}
    if role != "G":
        atoms["x"] = x
    if role != "Q":
        atoms["z"] = z
    un = {"c":np.cos, "s":np.sin, "r":lambda a:np.sqrt(abs(a)), "d":np.square}
    if shared:
        q,g = shared
        atoms["g"] = decode(g, x, z)
        un["q"] = lambda t: decode(q, t, z)
    layers = {1:list(atoms.items())}
    yield layers[1]
    for size in range(2,limit+1):
        e = [(op+w, f(a)) for op,f in un.items() for w,a in layers[size-1]]
        for l in range(1,size-1):
            for u,a in layers[l]:
                for v,b in layers[size-1-l]:
                    e.extend([("+"+u+v,a+b),("-"+u+v,a-b),("*"+u+v,a*b)])
        layers[size] = e
        yield e


def decode(word, x, z, precise=False, shared=False):
    """Independent scalar or vector prefix interpreter."""
    lib = mp if precise else np
    def eat(i):
        ch = word[i]
        i += 1
        if ch in "xz1g":
            if ch == "g":
                assert shared
                return decode(shared[1], x, z, precise), i
            return {"x":x,"z":z,"1":x*0+1}[ch], i
        a,i = eat(i)
        if ch in OPS:
            b,i = eat(i)
            return {"+":a+b,"-":a-b,"*":a*b}[ch], i
        if ch=="q":
            assert shared
            return decode(shared[0], a, z, precise), i
        assert ch in BASE
        f = {"r":lambda t:lib.sqrt(abs(t)), "d":lambda t:t*t,
             "c":lib.cos, "s":lib.sin}
        return f[ch](a), i
    result,end = eat(0)
    assert end == len(word)
    return result


def encode(words):
    return "".join(format(VOCAB.index(c),"04b") for c in "".join(words))


def unpack(bits, n):
    i = 0
    words = []
    for _ in range(n):
        debt = 1
        word = ""
        while debt:
            token = VOCAB[int(bits[i:i+4],2)]
            i += 4
            word += token
            debt += (token in OPS) - (token in 'xz1g')
        words.append(word)
    assert i == len(bits)
    return words


def search():
    with gzip.open(OUT/"signals.tsv.gz","rt") as f:
        rows = list(csv.DictReader(f,delimiter="\t"))
    results, packets = [], []
    mp.dps = 80
    for seed in SEEDS:
        learned = {}
        for tag in ["Q","G","C","share"]:
            role = "C" if tag=="share" else tag
            share = (learned["Q"],learned["G"]) if tag=="share" else None
            def matrix(block):
                return np.array([[float(r[k]) for k in ("x","z","y","changed")]
                                 for r in rows if int(r["seed"])==seed and
                                 r["role"]==role and r["block"]==block])
            A = matrix("fit")
            names, values = zip(*(pair for layer in expressions(A[:,:2],role,share)
                                  for pair in layer))
            candidates = np.stack(values)
            y = A[:,2]
            rng = np.random.default_rng(seed+2000)
            groups = len(np.unique(A[:,1])) if role=="C" else 1
            perm = rng.permutation(y.reshape(-1,groups),axis=0).ravel()
            variants = [("primary",y,""),("permuted",perm,"")]
            if role=="C":
                variants.extend([("shift",A[:,3],""),("no_product",y,"*")])
            for mode, target, drop in variants:
                err = abs(candidates-target).max(axis=1)
                valid = [i for i,w in enumerate(names) if not drop or drop not in w]
                ok = [i for i in valid if err[i]<=1e-10]
                # Shared-call order preference only breaks exact cost ties.
                idx = min(ok,key=lambda i:(len(names[i]),-names[i].count("q"),names[i])) if ok else None
                name = "" if idx is None else names[idx]
                tests = {}
                if name:
                    for b in ("select","test","far"):
                        B = matrix(b)
                        t = B[:,3 if mode=="shift" else 2]
                        if mode=="permuted":
                            k = len(np.unique(B[:,1])) if role=="C" else 1
                            t = rng.permutation(t.reshape(-1,k),axis=0).ravel()
                        tests[b] = float(abs(decode(name,*B[:,:2].T,shared=share)-t).max())
                if mode=="primary":
                    assert name and max(tests.values())<=1e-10
                    learned[tag] = name
                results.append(dict(seed=seed, case=tag, mode=mode, proposals=len(valid),
                            best_max_fit=float(min(err[valid])), count=len(ok),
                            shortest_ties=sum(len(names[i])==len(name) for i in ok),
                            selected=name, bits=4*len(name) if name else "",
                            **{b:tests.get(b,"") for b in ("select","test","far")}))
        for code in ["C","share"]:
            words = [learned[k] for k in ("Q","G",code)]
            bits = encode(words)
            assert unpack(bits,3)==words
            worst = mp.mpf(0)
            for r in rows:
                if int(r["seed"])==seed and r["block"] in ("test","far"):
                    w = words["QGC".index(r["role"])]
                    defs = words[:2] if code=="share" and r["role"]=="C" else None
                    v = decode(w,mp.mpf(r["x"]),mp.mpf(r["z"]),True,defs)
                    worst = max(worst,abs(v-mp.mpf(r["y"])))
            assert worst < mp.mpf("1e-48")
            packets.append(dict(seed=seed, scheme=code, programs=" ".join(words),
                                bits=len(bits), packet=bits, decimal_max=mp.nstr(worst,12)))
    save("enumeration.tsv",results)
    save("packets.tsv",packets)


if __name__=="__main__":
    search()
