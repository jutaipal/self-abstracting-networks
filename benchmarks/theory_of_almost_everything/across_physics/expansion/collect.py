"""Extract only observed doublets and selected columns of two published WD tables."""
import csv
import re
import json
import subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np
from measurements import state

ROMAN="I II III IV V VI VII VIII IX X".split()
ATOMIC={s:z for z,s in enumerate(
    "n H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V".split())}
CORES={0:"",2:"1s2.",10:"2p6.",18:"3p6."}
WD=("Eclipsing","ProperMotion")


def ion(path):
    symbol,num=path.stem.split("_")
    q=ROMAN.index(num)+1
    core=CORES[ATOMIC[symbol]-q]
    status=dict(name=path.stem,core=core,q=q)
    lines=defaultdict(list)
    refs=defaultdict(set)
    raw=path.read_text(encoding="latin1")
    if "No lines are available in ASD" in raw:
        return dict(status,excluded="no observed lines returned")
    rows=csv.DictReader(raw.splitlines(),delimiter="\t")
    assert "obs_wl_vac(nm)" in rows.fieldnames
    assert not any("ritz" in k.lower() or k in ("Ei","Ek") for k in rows.fieldnames)
    for r in rows:
        a,b=[state(r,k,core) for k in "ik"]
        t=r["obs_wl_vac(nm)"]
        if a and b and a!=b and re.fullmatch(r"\d+(?:\.\d+)?",t) and float(t)>0:
            lines[a,b].append(float(t))
            refs[a,b].update(re.findall("L[0-9]+",r["line_ref"]))
    ids=sorted(lines)
    # Union fine-structure siblings and identical printed wavelengths.
    parent=list(range(len(ids)))
    seen={}
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for i,(a,b) in enumerate(ids):
        for key in [(a[:2],b[:2]),*lines[a,b]]:
            parent[root(i)]=root(seen.setdefault(key,i))
    groups=[root(i) for i in range(len(ids))]
    if len(set(groups))<5:
        return dict(status,excluded="fewer than five groups",n=len(ids),groups=len(set(groups)))
    return dict(status,x=[list(a+b) for a,b in ids],group=groups,
                y=[float(np.median(1e7/np.array(lines[k]))) for k in ids],
                wavelengths_nm=[lines[k] for k in ids],refs=[sorted(refs[k]) for k in ids])


def pdf(name):
    return subprocess.check_output(["pdftotext","-layout","raw/"+name+".pdf","-"]).decode()


def stars():
    p=pdf("parsons").split("Table 2. White dwarf mass-radius measurements obtained from eclipsing binaries.")[1]
    rows=[]
    for line in p.split("Ref\n",1)[1].splitlines():
        v=line.split()
        if not v:
            if rows: break
            continue
        if "±" not in v: continue
        j=v.index("±")
        tag=" ".join(v[:j-3])
        assert v[j+3]==v[j+6]=="±"
        rows.append([tag,float(v[j-1]),float(v[j+5]),float(v[j+2]),float(v[j+4]),float(v[j+7]),int(v[-1])])
    assert len(rows)==26 and rows[0][0]=="CSS 080502"
    yield dict(name=WD[0],x=[[r[2],r[1]] for r in rows],y=[r[3] for r in rows],
               group=[r[0][:9] if r[0].startswith("CSS 41177") else r[0] for r in rows],
               ids=[r[0] for r in rows],sd=[r[4] for r in rows],radius_sd=[r[5] for r in rows],
               source=[r[6] for r in rows])
    tab=pdf("cpm").split("Table G.1: Photometric parameters of the studied white dwarfs.")[1].split("Notes.")[0]
    # The H-alpha+beta shift is measured from line velocities. Do not read M or theory ratios.
    rows=[]
    for line in tab.splitlines():
        v=line.split()
        if "±" not in v: continue
        j=v.index("±")
        tag=" ".join(v[:j-1])
        if tag in ("1426−5716a","WD 1544−377"): continue
        assert v[j+10]=="±",(tag,v)
        rows.append([tag,float(v[j-1]),float(v[j+2]),float(v[j+9]),float(v[j+11])])
    assert len(rows)==50 and rows[0][-2:]==[28.1,2.1]
    yield dict(name=WD[1],x=[[r[2],r[1]] for r in rows],y=[r[3] for r in rows],
               group=[r[0] for r in rows],ids=[r[0] for r in rows],sd=[r[4] for r in rows])


if __name__=="__main__":
    import gzip
    with Path("sources.tsv").open() as fp:
        names=[d["file"] for d in csv.DictReader(fp,delimiter="\t") if d["file"].endswith(".tsv")]
    data=[ion(Path("raw")/name) for name in names]+list(stars())
    for d in data:
        print(d["name"],d.get("excluded",len(d.get("y",[]))),len(set(d.get("group",[]))))
    raw=(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n").encode()
    with open("sample.json.gz","wb") as fp, gzip.GzipFile(filename="",mode="wb",fileobj=fp,mtime=0) as f:
        f.write(raw)
