"""Fit only on development data. Score the fixed graphs outside both APIs."""
import csv
import gzip
import numpy as np
from san.hasa.math_graph_projector import UniversalMathGraphProjector
from san.visionary.semantic_composer import SemanticComposer
from generate import save, OUT, SEEDS

RULES = ("flat", "add", "amplitude", "proper", "inverse", "metric", "minus1pct", "plus1pct")
BLOCKS = ("fit", "select", "test", "far")


def data(seed):
    with gzip.open(OUT/"signals.tsv.gz", "rt") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if int(r["seed"]) == seed]
    return {b: {c: np.array([[float(r[k]) for k in ("x","z","y","changed")]
                             for r in rows if r["block"] == b and r["role"] == c])
                for c in "QGC"} for b in BLOCKS}


def xy(block, roles):
    X, y = [], []
    for c in roles:
        A = block[c]
        x = A[:, :2]
        if len(roles) > 1:
            x = np.column_stack((x, np.full(len(x), c == "G"), np.full(len(x), c == "C")))
        elif c != "C":
            x = x[:, [int(c == "G")]]
        X.append(x)
        y.append(A[:, 2])
    return np.vstack(X), np.concatenate(y)


def compositions(Q, G, X):
    x, z = X.T
    a, r = Q(x), G(z)
    return np.column_stack([a, a+r-1, a*r, Q(x*r), Q(x/r), Q(x*z),
                            Q(x*(1+.99*(r-1))), Q(x*(1+1.01*(r-1)))])


def run():
    results, fitted, choices, null, raw = [], [], [], [], []
    for seed in SEEDS:
        d = data(seed)
        train = d["fit"]
        rng = np.random.default_rng(seed+1000)

        def score(block, roles, method, yhat, changed=False):
            observed = np.concatenate([d[block][c][:, 3 if changed else 2] for c in roles])
            assert yhat.shape == observed.shape and np.isfinite(yhat).all()
            e = abs(yhat-observed)
            world = "shift" if changed else "normal"
            results.append(dict(seed=seed, block=block, roles=roles, method=method,
                                world=world, n=len(e), rmse=float(np.mean(e**2)**.5),
                                max_abs=float(e.max()), outside=int(sum(e>1e-10))))
            for j, v in enumerate(yhat):
                raw.append(dict(seed=seed, block=block, roles=roles, method=method,
                                world=world, index=j, predicted=float(v)))

        def fit(label, X, y):
            obj = UniversalMathGraphProjector(implicit_n_iters=12).fit_empirical(X, y)
            assert obj.graph.kind != "universal_bd_table"
            fitted.append(dict(seed=seed, name=label, api="H-ASA", n=len(y),
                               tier=obj.selected_tier, formula=obj.math_expression,
                               internal_bits=obj.graph.two_part_mdl_bits))
            return obj.graph.eval_batch

        def sc(label, X, y, groups, base=None):
            obj = SemanticComposer().compose_numeric(
                X, y, groups=groups, seed=seed, base_pred=base, fp_tolerance=.05)
            fitted.append(dict(seed=seed, name=label, api="SemanticComposer", n=len(y),
                               tier=str(obj.report_.base_injection_accepted) if base is not None else "raw",
                               formula=" | ".join(obj.explain_terms()), internal_bits=""))
            return lambda X, b=None: obj.predict(X, base_pred=b).mean

        # Fit the two pure laws first. Neither sees a single joint observation.
        gq, gg = [fit(c, *xy(train,c)) for c in "QG"]
        Q = lambda x: gq(x[:,None])
        G = lambda z: gg(z[:,None])
        frozen = lambda X: Q(X[:,0]*G(X[:,1]))
        enrich = lambda X: np.column_stack((X, X[:,0]*G(X[:,1])))
        for roles in ("Q", "G", "QG", "C", "QGC"):
            X, y = xy(train,roles)
            h = {"Q": gq, "G": gg}.get(roles)
            if h is None:
                h = fit(roles, X, y)
            if roles in ("C", "QGC"):
                # Keep all radii at the same phase in a common SC group.
                # Pure gravitational rows have x=0 and get distinct groups.
                groups = np.where(X[:,0] == 0, -X[:,1], X[:,0])
                simple = sc(roles, X, y, groups)
            if roles == "C":
                rich = fit("C+time", enrich(X), y)
                more = sc("C+time", enrich(X), y, groups)
                residual = sc("C+base", X, y, groups, frozen(X))
            for block in BLOCKS[1:]:
                V, _ = xy(d[block],roles)
                score(block, roles, "H-ASA", h(V))
                if roles in ("C", "QGC"):
                    score(block, roles, "SC", simple(V))
                if roles == "C":
                    score(block, roles, "H-ASA+time", rich(enrich(V)))
                    score(block, roles, "SC+time", more(enrich(V)))
                    score(block, roles, "SC+base", residual(V,frozen(V)))
                if len(roles) > 1:
                    parts = [Q(d[block]["Q"][:,0]), G(d[block]["G"][:,1])]
                    if "C" in roles:
                        parts.append(frozen(d[block]["C"][:,:2]))
                    score(block, roles, "typed", np.concatenate(parts))

        # Validation-based choice is a distinct, three-bit experiment.
        menus = {b:compositions(Q,G,d[b]["C"][:, :2]) for b in BLOCKS[1:]}
        for j, label in enumerate(RULES):
            for b in BLOCKS[1:]:
                for changed in (False, True):
                    score(b, "C", label, menus[b][:,j], changed)
        for changed in (False, True):
            col = 3 if changed else 2
            va = d["select"]["C"]
            idx = np.argmin(np.sum((menus["select"]-va[:,col,None])**2,axis=0))
            choices.append(dict(seed=seed, world="shift" if changed else "normal",
                                choice=RULES[idx], bits=3))
            for b in ("test","far"):
                score(b, "C", "selected", menus[b][:,idx], changed)

        # Group permutation of both selection and evaluation labels. No single
        # radius row is exchanged independently of the rest of its phase block.
        def shuffles(b, n=999):
            B = d[b]["C"]
            k = len(np.unique(B[:,1]))
            assert np.all(
                np.ptp(B[:,0].reshape(-1,k),axis=1) == 0)
            assert np.all(B[:,1].reshape(-1,k) == B[:k,1])
            a = B[:,2].reshape(-1,k)
            p = rng.permuted(np.broadcast_to(np.arange(len(a)), (n,len(a))),axis=1)
            return a[p].reshape(n,-1)
        labels = shuffles("select")
        ids = np.argmin(np.sum((menus["select"][None,:,:]-labels[:,:,None])**2,axis=1),axis=1)
        testerr = []
        for b in ("test","far"):
            testerr.append(np.max(abs(menus[b][:,ids].T-shuffles(b)),axis=1))
        for i,j in enumerate(ids):
            null.append(dict(seed=seed, draw=i, choice=RULES[j], test=testerr[0][i], far=testerr[1][i]))
    for name, rows in [("scores.tsv",results),("fits.tsv",fitted),("choices.tsv",choices),
                       ("null.tsv.gz",null),("predictions.tsv.gz",raw)]:
        save(name, rows)


if __name__ == "__main__":
    run()
