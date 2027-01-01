"""The measurement decoder never gets the class label or mechanical gain."""
import csv
import gzip
import json
from evidence import encode,recover
from instrument import EPS
from simulate import OUT,digitize,save


def main():
    plans = json.loads((OUT/"design.json").read_text())
    widths = {k:next(j for j in range(4,8) if 2*(EPS+2**-j)<plans[v]["gap"])
              for k,v in [("designed","complete"),("short","depth2")]}
    rows = []
    # Decode first, compare with the world indices only afterwards.
    with gzip.open(OUT/"observations.tsv.gz","rt") as f:
        for t in csv.DictReader(f,delimiter="\t"):
            policy = t["policy"]
            if policy not in widths or t["mode"]!="real":
                continue
            width = widths[policy]
            bits = encode([t["program1"],t["program2"]],width,
                          digitize([float(t["y1"]),float(t["y2"])],width))
            result = recover(bits)
            assert result==(int(t["world"]),)
            rows.append(dict(policy=policy,seed=t["seed"],draw=t["draw"],width=width,
                            transcript=bits,length=len(bits),decoded=result[0]))
    assert len(rows)==2048
    save("certificates.tsv",rows)
    # Public record order, no truth indices in this handoff.
    handoff = [r["transcript"] for r in rows if r["policy"]=="designed" and
               r["seed"]=="75201" and r["draw"]=="0"]
    assert len(handoff)==4
    (OUT/"blind.json").write_text(json.dumps(handoff[::-1],indent=1)+"\n")
    print("All certificates verified:",len(rows),widths)


if __name__=="__main__":
    main()
