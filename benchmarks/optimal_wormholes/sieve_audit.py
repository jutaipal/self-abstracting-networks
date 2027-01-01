"""Independent checks on prediction tables, scheduling, charges and proof inventory."""
import csv
from pathlib import Path
from math import sqrt
import re
import sys
import numpy as np
import pandas as pd
from sieve_search import raw_rows,price,CODES,POLICIES
from sieve_wave import read,ENDPOINTS,SEEDS
from check_entry import save


def scores(out,name):
    return pd.read_csv(out/(name+".tsv"),sep="\t",float_precision="round_trip",keep_default_na=False)


def audit(path,out):
    src="\n".join(Path(p+".lean").read_text() for p in ("PeelingPrice","SieveOption"))
    assert not re.search(r"\b(sorry|admit|unsafe|axiom|native_decide)\b",src)
    expected=re.findall(r"^theorem (\w+)",src,re.M)
    audited=re.findall(r"'Wormhole.Sieve.(\w+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])",
                       (out/"axioms.txt").read_text())
    assert [m for m,_ in audited]==expected
    assert {k.strip() for _,l in audited for k in l.split(",") if k.strip()}<={"propext","Classical.choice","Quot.sound"}
    print(len(expected),"Lean theorems audited")
    data,day,part,dates,y=read(path,out)
    for a,b in (("fit","screen"),("screen","confirm"),("confirm","test")):
        assert day[part==b].min()-day[part==a].max()>7
    prior=scores(out,"peeling")
    grid=scores(out,"grid")
    assert len(grid)==40*len(prior)==5760
    false=0
    for r in grid.itertuples(index=False):
        v=prior.iloc[r.row-1]
        charge=r.quoteMs*r.bitsPer100ms
        actual=r.budgetMs>=r.quoteMs and v.prior*100>v.full*100+charge
        assert actual==r.take and not (r.take and r.stop)
        false+=int(r.stop and r.quoteMs<=r.budgetMs)
    print("Cost and budget replay",len(grid),"pruned within budget",false,
          "pruned beyond budget",int((grid.budgetMs<grid.quoteMs).sum()))
    policies=scores(out,"policies")
    direct=scores(out,"direct")
    activity=0
    for g,s,h,d in raw_rows(out):
        for code in (("macro",) if h else CODES):
            sub=policies[(policies.gas==g)&(policies.seed==s)&(policies["shift"]==h)&(policies.code==code)]
            assert set(sub.policy)==set(POLICIES)
            def key(m,t="screen"):
                v=d[m,t]
                return (v.rice+price(m,code,v.params),v.sse,m.bit_count(),m)
            floor=min(key(m)[0] for m in range(64))
            for row in sub.itertuples(index=False):
                route=[int(i) for i in row.path.split(",")]
                assert len(set(route))==len(route)==row.fits
                assert min(route,key=key)==row.proposed
                assert key(row.proposed)[0]==floor+row.gap
                i,j=key(row.proposed,"confirm"),key(0,"confirm")
                assert row.keep==(row.proposed if i[0]<j[0] and i[1]<j[1] else 0)
                assert row.test_bits==key(row.keep,"test")[0]
                activity+=1
        if s!=SEEDS[0] or h: continue
        pred=scores(out,g+"_pred")
        assert np.array_equal(pred.day,dates)
        unit=ENDPOINTS[g][1]
        ref=y[:,list(ENDPOINTS).index(g)]
        a=(part=="test")&np.isfinite(ref)
        q=np.rint(ref[a]/unit).astype(int)
        for m in list(range(64))+["affine","trees","ridge"]:
            p=pred[str(m)].to_numpy()[a]
            v=d[m,"test"]
            assert abs(np.sum((ref[a]-p)**2)-v.sse)<1.e-7
            integer=np.rint(p/unit).astype(int)
            signed=[2*i if i>=0 else -2*i-1 for i in (q-integer).tolist()]
            codes=[4+sum(1+k+z//(2**k) for z in signed) for k in range(16)]
            assert v.rice==min(codes) and v.k==codes.index(min(codes))
    print("Checked",activity,"routes and 201 primary predictions vectors")
    print("No full geometry, exact screen winner",sum(direct.best==direct.oracle),"of",len(direct))
    ctrl=policies.query("policy=='exhaustive' and shift>0")
    print("Shifted controls, promotions",int((ctrl.keep!=0).sum()),"of",len(ctrl))
    panel=policies.query("code=='macro' and shift==0")
    results=[]
    for p in POLICIES:
        w=panel[panel.policy==p]
        e=panel[panel.policy=="exhaustive"]
        results.append(dict(policy=p,matched_length=int((w.gap==0).sum()),
            matched_subset=int((w.proposed.to_numpy()==e.proposed.to_numpy()).sum()),
            fits=int(w.fits.sum()),gap_bits=int(w.gap.sum()),n_accepted=int((w.keep!=0).sum()),
            test_gain=int(w.delta.sum())))
    save(out/"comparison.tsv",results)
    for code in CODES:
        w=policies[(policies.code==code)&(policies["shift"]==0)&(policies.policy=="exhaustive")]
        print(code,"ordered optimal subsets",list(w.proposed),"kept",list(w.keep))
    print("Passed")


if __name__=="__main__":
    audit(Path(sys.argv[1]),Path(sys.argv[2]))
