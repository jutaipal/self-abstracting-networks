"""Recheck the archived Linux experiment and replay the most relevant controls."""
import io, hashlib, json, sys, zipfile, csv
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"credit"))
from search import SEARCH, ARMS
from run import manifest
from experiment import evaluate

def audit(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest=="e0f61fa331211e9c8b24b78074f3cde6640a2a1fa8179ce39ef9f663e73cc013"
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        cfg = json.loads(z.read("config.json"))
        local = manifest(SEARCH,5101,60,ARMS)
        for key in ("first","count","modes","cases","sources"):
            assert local[key]==cfg[key],key
        def table(name):
            return list(csv.DictReader(io.StringIO(z.read(name+".tsv").decode()),delimiter="\t"))
        raw,means = table("raw"),table("means")
    index = {(r["case"],r["mode"],int(r["seed"])):r for r in raw}
    assert len(index)==len(raw)==49140
    assert len({(r["case"],r["mode"]) for r in means})==len(means)==819
    for r in means:
        group = [index[r["case"],r["mode"],s] for s in range(5101,5161)]
        for k,val in r.items():
            if k in ("case","mode","seeds","positive_net"): continue
            if val=="": assert all(e[k]=="" for e in group)
            else: assert np.isclose(np.mean([float(e[k]) for e in group]),float(val),atol=1e-14,rtol=1e-12)
    print(digest, len(raw),"unique fits. Inputs, source hashes and numeric means match.")
    modes = ("warm","warm_once","warm_fixed","warm_train","soft_gate","all_gate")
    for r in means:
        if r["mode"] in modes and r["case"] in ("primary","rare","edge","hard120","permuted_edge","rare_512_120_0.97","rare_2048_120_0.97"):
            print(r["case"],r["mode"],*(f"{float(r[k]):.6g}" for k in ("excess","hidden","net","null_mse","r2","seconds")))
    for p in SEARCH:
        if p.case not in ("edge","hard120"):continue
        for r in evaluate(5101,p,modes):
            saved=index[p.case,r["mode"],5101]
            for k,v in r.items():
                if k not in ("case","mode","seconds"):
                    np.testing.assert_allclose(v,float(saved[k]),rtol=1e-6,atol=1e-9,err_msg=str((p.case,r['mode'],k)))
    print("12 fits reproduced on seed 5101 excluding runtime.")
if __name__=="__main__":
    audit(Path(sys.argv[1]))
