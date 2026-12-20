"""Audit and summarise the frozen 60-seed Linux sweep. No model selection."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fog_cases import settings, evaluate
from fog_model import MODES
from fog_report import METRICS, masking

SHA = "cf89afc66ab978eb9bca5d2ae6d196b057331b965ca521af941cea3d5bda469c"
PANEL = settings(True)
SEEDS = range(3001, 3061)
# Use the same resampled seed IDs for all methods and conditions.
WEIGHTS = np.random.default_rng(9061).multinomial(60, np.full(60, 1/60), 10000) / 60


def audit(path, replay):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected archive")
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Bad archive CRC")
        config = json.loads(archive.read("config.json"))
        def read(name):
            # 'null' is a case label, only empty fields are missing.
            return pd.read_csv(archive.open(name+".tsv"), sep="\t", keep_default_na=False,
                               na_values=[""], float_precision="round_trip")
        raw, means, pairs, mask = map(read, ["raw", "means", "paired", "masking"])
    for name, sha in config["sources"].items():
        if hashlib.sha256((HERE.parent/name).read_bytes()).hexdigest() != sha:
            raise ValueError("Source mismatch in "+name)
    assert config["cases"] == [asdict(p) for p in PANEL]
    assert config["methods"] == list(MODES)
    assert (config["first"], config["seeds"], config["steps"]) == (3001, 60, 8)
    index = ["case", "seed", "mode"]
    expected = pd.MultiIndex.from_product([[p.case for p in PANEL], SEEDS, MODES], names=index)
    assert raw.set_index(index).index.equals(expected)
    assert (raw.n == raw.case.map({p.case:p.n for p in PANEL})).all()
    for k in METRICS:
        missing = (raw.case == "null") & k.endswith("_skill")
        assert raw[k].isna().equals(missing)
        assert np.isfinite(raw.loc[~missing, k]).all()
    check = raw.groupby(["case", "mode"])[METRICS].mean()
    assert (means.nseeds == 60).all() and len(means) == len(check)
    np.testing.assert_allclose(means.set_index(["case","mode"]).sort_index()[METRICS],
                               check, rtol=1e-10, atol=1e-12)
    blocks = {(c,m):g for (c,m),g in raw.groupby(["case","mode"])}
    for row in pairs.to_dict("records"):
        assert row["nseeds"] == 60
        wins = {}
        for k in ("r2","excess","hidden_skill","intervention_skill","null_mse"):
            a,b = [blocks[row["case"],row[key]][k].to_numpy() for key in ("method","comparator")]
            d = a-b
            if np.isnan(d).all():
                assert np.isnan(row[k+"_delta"])
                continue
            wins[k] = d<0 if k in ("excess","null_mse") else d>0
            np.testing.assert_allclose([d.mean(),d.std(ddof=1)/np.sqrt(60),wins[k].sum()],
                [row[k+s] for s in ("_delta","_se","_wins")], rtol=1e-10,atol=1e-12)
        if "intervention_skill" in wins:
            assert (wins["excess"] & wins["intervention_skill"]).sum() == row["joint_wins"]
    pd.testing.assert_frame_equal(mask, pd.DataFrame(masking(raw.to_dict("records"), config)),
                                  check_dtype=False, rtol=1e-10, atol=1e-12)
    if replay:
        for case in ("primary","hard120"):
            rows = list(evaluate(3001, next(p for p in PANEL if p.case == case)))
            ref = raw[(raw.seed == 3001) & (raw.case == case)]
            cols = [k for k in METRICS if k != "seconds"] + ["ridge"]
            np.testing.assert_allclose(pd.DataFrame(rows)[cols], ref[cols], rtol=1e-6, atol=1e-9)
    # The three unknown live satellites and 42 decoys have equal per-column weight.
    live = raw.case != "null"
    raw.loc[live,"decoy_cost"] = 14 * raw.loc[live,"null_mse"]/raw.loc[live,"weak_power"]
    raw["net"] = raw.hidden_skill - raw.decoy_cost
    np.testing.assert_allclose(raw.loc[live,"net"], 1-(raw.loc[live,"hidden_mse"]+
        14*raw.loc[live,"null_mse"])/raw.loc[live,"weak_power"],atol=1e-10)
    print("Verified", len(raw), "records and all report tables. Replay", replay)
    return raw, mask


def interval(x):
    lo,hi = np.quantile(WEIGHTS @ x, [.025,.975])
    return dict(mean=x.mean(), low=lo, high=hi, positive=(x>0).sum())


def save(rows, name):
    pd.DataFrame(rows).to_csv(HERE/(name+".tsv"),sep="\t",index=False,float_format="%.10g")


def summarise(raw,mask):
    panel = [p for p in PANEL if p.case not in ("permuted","null","accurate","separated")]
    assert len(panel) == 72
    blocks = {key:g.set_index("seed").loc[list(SEEDS)] for key,g in raw.groupby(["case","mode"])}
    cols = ["excess","r2","hidden_skill","intervention_skill","null_mse","decoy_cost","net"]
    stats = []
    for p in PANEL:
        if p.case not in ("primary","rare","hard4","hard120","permuted","null","accurate","separated") and not (
                p.ratio == 120 and p.rho == .97 and p.tau == 1.65):
            continue
        for m in ("all_joint","all_gate","expand_gate","soft","soft_gate","oracle"):
            for ref in ("", "all_joint", "all_gate", "expand_gate","soft"):
                if ref and m!="soft_gate" and not (m=="all_gate" and ref=="all_joint"):
                    continue
                for k in cols:
                    x = blocks[p.case,m][k].to_numpy()
                    if np.isnan(x).all():
                        continue
                    if ref:
                        x = x - blocks[p.case,ref][k].to_numpy()
                    stats.append(dict(case=p.case,mode=m,minus=ref,metric=k,**interval(x)))
    save(stats,"intervals")
    g = raw.groupby(["case","mode"])[cols].mean()
    m = g.loc[[p.case for p in panel]]
    def grid(k):
        return m[k].unstack()
    e,r,s,h,t = map(grid,["excess","r2","intervention_skill","hidden_skill","net"])
    scores = []
    for method in MODES:
        b = mask[mask["mode"]==method]
        scores.append(dict(mode=method,positive_overall=(s[method]>0).sum(),
            positive_net=(t[method]>0).sum(),less_masking_vs_joint=(
            int((b.intervention_skill_contrast>0).sum()) if len(b) and method!="all_joint" else None)))
    save(scores,"coverage")
    pairs = [("all_gate","all_joint"), ("soft_gate","all_joint"), ("soft_gate","all_gate"),
             ("all_gate","soft_gate"), ("soft_gate","soft"), ("soft_gate","expand_gate"),
             ("soft","expand"), ("expand","matched"), ("expand_gate","matched_gate")]
    comparisons = []
    for a,b in pairs:
        for n,tau in [(0,0)]+[(n,tau) for n in (256,1024,4096) for tau in (1.,1.65)]:
            ix = [p.case for p in panel if not n or (p.n,p.tau)==(n,tau)]
            better = (e.loc[ix,a]<e.loc[ix,b])
            skill = (s.loc[ix,a]>s.loc[ix,b])
            r2 = (r.loc[ix,a]>r.loc[ix,b])
            comparisons.append(dict(method=a,comparator=b,n=n or "all",tau=tau or "all",cases=len(ix),
                lower_clean=better.sum(),higher_r2=r2.sum(),better_overall=skill.sum(),
                better_hidden=(h.loc[ix,a]>h.loc[ix,b]).sum(),better_net=(t.loc[ix,a]>t.loc[ix,b]).sum(),
                clean_and_overall=(better & skill).sum(),r2_and_overall=(r2 & skill).sum()))
    save(comparisons,"comparisons")
    per_case = []
    for p in panel:
        for mode in MODES:
            x = blocks[p.case,mode].net.to_numpy()
            per_case.append(dict(case=p.case,n=p.n,tau=p.tau,rho=p.rho,ratio=p.ratio,
                                 mode=mode,**interval(x)))
    save(per_case,"net")
    assert all(p.n==256 for p in panel if t.loc[p.case,"soft_gate"]<=0)


if __name__=="__main__":
    path = Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"fog_results.zip"
    summarise(*audit(path,"--replay" in sys.argv[2:]))
