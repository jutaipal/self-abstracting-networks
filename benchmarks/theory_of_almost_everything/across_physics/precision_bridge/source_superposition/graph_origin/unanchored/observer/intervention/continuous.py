"""Follow-up on the failed finite classifier. Score pressures instead of labels."""
import csv
import gzip
import numpy as np
from bench import OUT,NORMALS,TRAIN,TEST,save
from receiver import features


def main():
    sensors = [(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1)]
    given = [NORMALS.index(t) for t in sensors]
    assert set(given)<=set(TRAIN) and set(given).isdisjoint(TEST)
    destination = features([NORMALS[i] for i in TEST])
    source = features(sensors)
    rng = np.random.default_rng(75950)
    result = []
    with gzip.open(OUT/"flux.tsv.gz","rt") as f:
        for record in csv.DictReader(f,delimiter="\t"):
            if record["mode"]!="continuous":
                continue
            q = np.array([float(record[f"p{i}"]) for i in given])
            for noise in (0.,.01):
                x = q+rng.uniform(-noise,noise,len(q))
                predictions = {"scalar":x[:3].mean(),"directional":destination@np.linalg.solve(source,x)}
                target = np.array([float(record[f"p{i}"]) for i in TEST])
                for method,y in predictions.items():
                    err = abs(y-target)
                    result.append(dict(seed=record["seed"],case=record["case"],noise=noise,method=method,
                        rms=np.sqrt(np.mean(err**2)),maximum=err.max(),**{f"input{i}":a for i,a in enumerate(x)}))
    save("continuous.tsv",result)
    assert len(result)==256
    for noise in (0.,.01):
        for method in ("scalar","directional"):
            part = [r for r in result if r["noise"]==noise and r["method"]==method]
            print(noise,method,"mean rms",np.mean([r["rms"] for r in part]),"max",max(r["maximum"] for r in part))


if __name__=="__main__":
    main()
