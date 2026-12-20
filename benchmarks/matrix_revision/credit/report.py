"""Summarise complete paired blocks, preserving the original per-seed metrics."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import zipfile
import numpy as np


def tsv(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, list(rows[0]), delimiter="\t",lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def report(folder,partial=False):
    config = json.loads((folder/"config.json").read_text())
    modes = config["modes"]
    raw,means,pairs = [],[],[]
    for case in config["cases"]:
        name = case["case"]
        group = []
        for seed in range(config["first"],config["first"]+config["count"]):
            path = folder/"cells"/f"{name}_{seed}.json"
            if partial and not path.exists():
                continue
            records = json.loads(path.read_text())
            if ([r["mode"] for r in records]!=modes or any(r["seed"]!=seed or
                    r["case"]!=name or r["n"]!=case["n"] for r in records)):
                raise ValueError(f"Misaligned {path}")
            group.append(records)
            raw.extend(records)
        if not group:
            continue
        values = {}
        fields = [k for k in group[0][0] if k not in ("case","seed","mode","n")]
        for mode,rows in zip(modes,zip(*group)):
            info = dict(case=name,mode=mode,seeds=len(rows))
            z = {}
            for k in fields:
                column = [r[k] for r in rows]
                if case["null"] and k in ("known","hidden","overall","net"):
                    assert all(v is None for v in column)
                    info[k] = None
                    continue
                x = np.asarray(column,float)
                if not np.isfinite(x).all():
                    raise ValueError((name,mode,k))
                z[k] = x
                info[k] = x.mean()
            info["positive_net"] = int((z["net"]>0).sum()) if "net" in z else None
            means.append(info)
            values[mode] = z
        for a in modes:
            for b in modes:
                if a==b:
                    continue
                record = dict(case=name,mode=a,minus=b,seeds=len(group))
                for k in ("excess","r2","net","hidden","overall","null_mse"):
                    d = values[a][k]-values[b][k] if k in values[a] else None
                    record[k+"_delta"] = d.mean() if d is not None else None
                    record[k+"_se"] = d.std(ddof=1)/np.sqrt(len(d)) if d is not None and len(d)>1 else None
                record["both_wins"] = int(np.sum((values[a]["excess"]<values[b]["excess"])&
                    (values[a]["net"]>values[b]["net"]))) if "net" in values[a] else None
                pairs.append(record)
    if not raw:
        raise ValueError("No complete cells")
    name = "credit_partial" if partial else "credit_results"
    dest = folder/(name+".zip")
    tmp = folder/(name+f".{os.getpid()}.tmp")
    def fmt(z):
        return "NA" if z is None else f"{z:.6g}"
    lines = ["case  method  seeds  clean_MSE  R2  net  hidden  overall  net_positive"]
    for r in means:
        lines.append("  ".join([r["case"],r["mode"],str(r["seeds"])]+
                      [fmt(r[k]) for k in ("excess","r2","net","hidden","overall","positive_net")]))
    summary = "\n".join(lines)+"\n"
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as archive:
        archive.write(folder/"config.json","config.json")
        for key,rows in (("raw",raw),("means",means),("pairs",pairs)):
            archive.writestr(key+".tsv",tsv(rows))
        archive.writestr("summary.txt",summary)
    tmp.replace(dest)
    (folder/(name+".txt")).write_text(summary)
    print(summary, len(raw), "fits saved to",dest.resolve())


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--partial",action="store_true")
    args = parser.parse_args()
    report(args.folder,args.partial)
