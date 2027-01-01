"""Secondary test of the cost of choosing short models. No modification of routes."""
import csv
import gzip
from collections import defaultdict
from pathlib import Path
import re
import numpy as np
from codec_physics import decode, rms
from measurements import CORE, TARGET, data, split, state
from message import unpack

DEST = Path("results")


def load(stem):
    with gzip.open(DEST / (stem+".tsv.gz"),"rt") as src:
        return [v for v in csv.DictReader(src,delimiter="\t") if v["regime"]=="primary"]


def save(stem, rows):
    with (DEST / (stem+".tsv")).open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def intervals(s, ids):
    """Count only unique observed wavelengths with a numerical reported uncertainty."""
    raw=defaultdict(list)
    number=r"\d+(?:\.\d+)?"
    with Path("raw",s+".tsv").open(encoding="latin1") as fp:
        for row in csv.DictReader(fp,delimiter="\t"):
            w,u=row["obs_wl_vac(nm)"],row.get("unc_obs_wl","")
            if not re.fullmatch(number,w) or float(w)<=0:
                continue
            key=tuple(state(row,k,CORE[s]) for k in "ik")
            band=None
            if re.fullmatch(number,u) and 0<float(u)<float(w):
                band=(1.e7/(float(w)+float(u)),1.e7/(float(w)-float(u)))
            raw[key].append(band)
    return [raw[k][0] if len(raw[k])==1 else None for k in ids]


def report():
    decisions=load("predictive")
    candidates=load("packets")
    records=[]
    for s in TARGET:
        v,a,y,g,_,scale,ids,_=data(s)
        tr,va,te=split(g,90311)
        known=np.all((a==0)|np.any(a[tr]!=0,axis=0),axis=1)
        bands=intervals(s,ids)
        lines=[p for p in candidates if p["species"]==s]
        def key(p):
            return float(p["validation"]),int(p["bits"]),p["program"]
        for row in decisions:
            if row["policy"]!="hasa" or row["species"]!=s:
                continue
            e=int(row["e"])
            choices=[("locked",row)]
            if e==100:
                family=[q for q in lines if q["family"]==row["family"]]
                choices.extend([("min_same_route",min(family,key=key)),
                                ("min_all",min(lines,key=key))])
            for policy,item in choices:
                packet=bytes.fromhex(item["program"])
                pred=decode(packet,v,a,scale)
                residual=pred-y
                validation=rms(residual[va])
                test=rms(residual[te])
                if policy=="locked":
                    assert abs(test-float(row["test_rmse"]))<1.e-8
                    assert abs(validation-float(row["val_rmse"]))<1.e-8
                else:
                    assert abs(validation-float(item["validation"]))<1.e-8
                if policy=="min_same_route":
                    assert (validation<=e)==bool(int(row["val_ok"]))
                hits=[bands[i][0]<=pred[i]<=bands[i][1] for i in np.flatnonzero(te)
                      if bands[i] is not None]
                def sub(mask):
                    return rms(residual[te&mask]) if (te&mask).any() else ""
                records.append(dict(species=s,e=e,policy=policy,family=item["family"],
                    size=len(packet),validation=validation,rmse=test,n_val=va.sum(),n_test=te.sum(),
                    val_ok=int(validation<=e),success=int(max(validation,test)<=e),
                    within_e=int(np.sum(abs(residual[te])<=e)),worst=max(abs(residual[te])),
                    intervals=len(hits),within_interval=sum(hits),both_known=(known&te).sum(),
                    known_rmse=sub(known),novel_rmse=sub(~known),packet=packet.hex()))
    save("diagnostic",records)
    totals=[]
    for e,policy in sorted(set((r["e"],r["policy"]) for r in records)):
        rows=[r for r in records if (r["e"],r["policy"])==(e,policy)]
        assert len(rows)==6
        def pooled(col,n):
            return np.sqrt(sum(r[n]*r[col]**2 for r in rows)/sum(r[n] for r in rows))
        summary=dict(e=e,policy=policy,val_rms=pooled("validation","n_val"),test_rms=pooled("rmse","n_test"))
        for col in ("size","val_ok","success","n_test","within_e","intervals","within_interval"):
            summary[col]=sum(r[col] for r in rows)
        totals.append(summary)
    save("summary",totals)
    fits=[]
    for pooled in (True,False):
        residuals=[]
        used=0
        for s,v,a,p,b in unpack(DEST,pooled=pooled):
            vv,aa,y,*_=data(s)
            np.testing.assert_array_equal(v,vv)
            np.testing.assert_array_equal(a,aa)
            fits.append(dict(scope="pooled" if pooled else "each",species=s,size=len(b),
                lines=len(p),rmse=rms(p-y),within_100=np.sum(abs(p-y)<=100)))
            residuals.extend(p-y)
            used+=len(b)
            if not pooled:
                assert rms(p-y)<=100
        assert used==(177 if pooled else 216) and rms(np.array(residuals))<=100
    save("decoded",fits)


if __name__=="__main__":
    report()
