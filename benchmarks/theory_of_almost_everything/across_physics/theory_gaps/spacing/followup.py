"""Post-pilot falsification with the locked edge rule. See Followup.md."""
import csv
from itertools import product
from collections import defaultdict
from fractions import Fraction
import json
import numpy as np
from evaluate import panels, DATA, coefs, predict, report, errors, grouped

from pathlib import Path
OUT = Path("extra")
OUT.mkdir(exist_ok=True)
FRESH = ["Mg","Ca","Ti","Cr","Co","Ni"]


def catalogue(atom):
    # Some further spectra contain duplicate categorical keys. Exclude
    # EVERY ambiguous edge without looking at which value would fit.
    rows = defaultdict(list)
    with open(DATA/f"{atom}I_lines.csv",newline="") as f:
        for row in csv.DictReader(f):
            def get(k):
                return row.get(k,"").strip('=" ')
            wl = get("obs_wl_vac(nm)")
            a,b = [tuple(get(k+"_"+s) for k in ["conf","term","J"]) for s in "ik"]
            if all(a+b) and a!=b and wl:
                rows[a,b].append((wl,get("unc_obs_wl"),get("line_ref")))
    return {k:v[0] for k,v in rows.items() if len(v)==1},sum(len(v)>1 for v in rows.values())


def overlaps(w,u):
    if not len(w):
        return [0,0,0]
    low = 1.e7/(w+u)
    high = 1.e7/(w-u)
    assert (w>u).all() and (u>0).all()
    positive,negative = np.maximum(coefs,0),np.minimum(coefs,0)
    return ((low@positive.T+high@negative.T<=0) &
            (high@positive.T+low@negative.T>=0)).sum(axis=0).tolist()


def measure(atom):
    edges,duplicates = catalogue(atom)
    ps = panels(edges)
    ids = {v:j for j,v in enumerate(sorted({v for key in edges for v in key}))}
    log = []
    refs = []
    for panel in ps:
        refs.append({edges[k][2] for k in panel})
        for a,b in panel:
            log.append([str(ids[a]),str(ids[b]),*edges[a,b]])
    (OUT/f"{atom}.tsv").write_text("i\tk\tobserved_nm\tunc_nm\treference\n"+
                               "".join("\t".join(row)+"\n" for row in log))
    w = np.array([float(s[2]) for s in log]).reshape(-1,4)
    u = np.array([float(s[3]) if s[3] else np.nan for s in log]).reshape(-1,4)
    x = np.rint(1.e13/w).astype(np.int64)
    if atom in ["Fe","H"]:
        original = [json.loads(line)[3] for line in Path(f"out/{atom}_edges.jsonl").read_text().splitlines()]
        assert np.array_equal(x,original)
    # Pairing is blind to held-out values and measurement uncertainties.
    ix = np.argsort(x[:,:3]@predict[0],kind="stable")[:2*(len(x)//2)]
    alt = ix.reshape(-1,2)[:,::-1].ravel()
    wrong = x[ix].copy()
    wrong[:,3] = x[alt,3]
    assert np.array_equal(np.sort(wrong.ravel()),np.sort(x[ix].ravel()))
    def paired(z):
        return errors(z)[:,0].reshape(-1,2).sum(axis=1)
    valid = np.isfinite(u).all(axis=1)
    w2,u2 = w[ix].copy(),u[ix].copy()
    w2[:,3],u2[:,3] = w[alt,3],u[alt,3]
    ok = valid[ix]&np.isfinite(u2).all(axis=1)
    residual = errors(x)
    counts = [int(np.sum(np.all(residual[:,k,None] <
                residual[:,[(k+1)%3,(k+2)%3]],axis=1))) for k in range(3)]
    return dict(edges=len(edges),ambiguous_keys=duplicates,primary=report(x),
                group=grouped(residual,refs),wins=counts,tabulated=int(valid.sum()),
                cover=overlaps(w[valid],u[valid]),paired_tabulated=int(ok.sum()),
                paired_cover=overlaps(w[ix][ok],u[ix][ok]),
                swapped_cover=overlaps(w2[ok],u2[ok]),pairs=len(ix)//2,
                pair_wins=int((paired(x[ix])<paired(wrong)).sum()),swapped=report(wrong))


def main():
    stats = {a:measure(a) for a in ["H","Fe"]+FRESH}
    rates = [[Fraction(n,max(1,stats[a]["primary"]["n"])) for n in stats[a]["wins"]] for a in FRESH]
    score = sum(r[0] for r in rates)
    totals = [sum(w) for w in product(*rates)]
    stats["element_rotation"] = dict(species=FRESH,at_least=sum(t>=score for t in totals),
                                     alternatives=len(totals),mean=float(score/len(FRESH)))
    # Numerical accuracy control. A nonlinear transform preserves much
    # of the paired order but generally violates the additive prediction.
    rng = np.random.default_rng(733223)
    a,b,c,d = rng.integers(0,1001,size=(4,4096))
    x = np.column_stack((c-a,d-a,c-b,d-b))+4000
    y = np.rint(x**2/4000).astype(np.int64)
    stats["same_scale_squared"] = {name:dict(exact=int((errors(v)[:,0]==0).sum()),
           median_absolute_error=float(np.median(errors(v)[:,0])),
           wins=int((errors(v)[:,0]<errors(v)[:,1:].min(axis=1)).sum()))
           for name,v in [("linear",x),("nonlinear",y)]}
    (OUT/"summary.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")
    for a,v in stats.items():
        print(a, (v["wins"],v["primary"]["n"],v["cover"],v["tabulated"],v["swapped_cover"],
                  v["pair_wins"],v["pairs"]) if "wins" in v else v)


if __name__ == "__main__":
    main()
