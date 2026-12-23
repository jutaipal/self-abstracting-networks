"""Build summaries and an archive. Only aggregate paired, completed cells."""
import argparse
import csv
import json
from pathlib import Path
import zipfile
import numpy as np

METRICS = ["r2","excess","hidden_skill","known_skill","intervention_skill","recovered",
           "null_mse","hidden_mse","weak_power","live_response","seconds"]


def table(path,rows):
    with path.open("w",newline="") as f:
        w = csv.DictWriter(f,rows[0].keys(),delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def masking(raw,config):
    """Within-seed difference in deterioration when the strength ratio increases."""
    cells = {(r["case"],r["seed"],r["mode"]):r for r in raw}
    groups = {}
    for p in config["cases"]:
        if not (p["null"] or p["permute"] or p["error"]==0.):
            groups.setdefault((p["n"],p["rho"],p["tau"]),{})[p["ratio"]] = p["case"]
    out = []
    for (n,rho,tau),cases in groups.items():
        if 4 not in cases or 120 not in cases:
            continue
        for arm in ("all_joint","all_gate","matched","soft","soft_gate","oracle"):
            keys = ("excess","hidden_skill","intervention_skill")
            pairs = []
            for seed in range(config["first"],config["first"]+config["seeds"]):
                records = [cells.get((cases[r],seed,m)) for m in (arm,"all_joint") for r in (4,120)]
                if any(r is None for r in records):
                    continue
                pairs.append([[r[k] for k in keys] for r in records])
            if not pairs:
                continue
            values = np.asarray(pairs)
            change = values[:,1]-values[:,0]
            contrast = change-(values[:,3]-values[:,2])
            row = dict(n=n,rho=rho,tau=tau,mode=arm,seeds=len(pairs))
            for j,k in enumerate(keys):
                row[k+"_low"] = values[:,0,j].mean()
                row[k+"_high"] = values[:,1,j].mean()
                row[k+"_contrast"] = contrast[:,j].mean()
                row[k+"_contrast_se"] = contrast[:,j].std(ddof=1)/np.sqrt(len(pairs)) if len(pairs)>1 else None
            row["positive_high"] = int((values[:,1,2]>0).sum())
            row["median_high"] = np.median(values[:,1,2])
            out.append(row)
    return out


def report(folder, partial=False):
    config = json.loads((folder/"config.json").read_text())
    raw,means,paired = [],[],[]
    lines = ["case  method  nseeds  R2  clean_MSE  hidden_skill  known_skill  all_skill  null_MSE"]
    show = {"primary","high","rare","hard4","hard120","null","permuted"}
    def fmt(x):
        return "NA" if x is None else f"{x:.7g}"
    for params in config["cases"]:
        c = params["case"]
        group = []
        for s in range(config["first"],config["first"]+config["seeds"]):
            file = folder/"cells"/f"{c}_{s}.json"
            if not file.exists() and partial:
                continue
            cells = json.loads(file.read_text())
            if [r["mode"] for r in cells]!=config["methods"] or any(
                    r["case"]!=c or r["seed"]!=s or r["n"]!=params["n"] for r in cells):
                raise ValueError(f"Misaligned records in {file}")
            raw.extend(cells)
            group.append(cells)
        if not group:
            continue
        by_method = {}
        for method,rows in zip(config["methods"],zip(*group)):
            values = {k:np.array([r[k] for r in rows],float) for k in METRICS
                      if all(r[k] is not None for r in rows)}
            by_method[method] = values
            row = dict(case=c,mode=method,nseeds=len(rows))
            row.update({k:values[k].mean() if k in values else None for k in METRICS})
            means.append(row)
            if c in show and method in ("all_joint","all_gate","matched","known_gate","soft","soft_gate","oracle"):
                lines.append("  ".join([c,method,str(len(rows))]+[fmt(row[k]) for k in
                            ("r2","excess","hidden_skill","known_skill","intervention_skill","null_mse")]))
        for primary,other in ([("soft_gate",m) for m in config["methods"] if m!="soft_gate"]
                              +[("all_gate","all_joint"),("expand","matched"),("expand_gate","matched_gate")]):
            a,b = by_method[primary],by_method[other]
            d = {k:a[k]-b[k] for k in a}
            row = dict(case=c,method=primary,comparator=other,nseeds=len(group))
            for k in ("excess","r2","hidden_skill","intervention_skill","null_mse"):
                z = d.get(k)
                row[k+"_delta"] = z.mean() if z is not None else None
                row[k+"_se"] = z.std(ddof=1)/np.sqrt(len(z)) if z is not None and len(z)>1 else None
                row[k+"_wins"] = int(np.sum(z<0 if k in ("excess","null_mse") else z>0)) if z is not None else None
            row["joint_wins"] = int(np.sum((d["excess"]<0)&(d["intervention_skill"]>0))) if "intervention_skill" in d else None
            paired.append(row)
    if not raw:
        raise ValueError("No completed cells")
    dest = folder/("partial" if partial else "report")
    dest.mkdir(exist_ok=True)
    table(dest/"raw.tsv",raw)
    table(dest/"means.tsv",means)
    table(dest/"paired.tsv",paired)
    text = "\n".join(lines)+"\n"
    (dest/"summary.txt").write_text(text)
    print(text)
    effects = masking(raw,config)
    if effects:
        table(dest/"masking.tsv",effects)
    target = folder/("fog_partial.zip" if partial else "fog_results.zip")
    with zipfile.ZipFile(target.with_suffix(".tmp"),"w",compression=zipfile.ZIP_DEFLATED) as z:
        for item in [folder/"config.json",dest/"raw.tsv",dest/"means.tsv",dest/"paired.tsv",dest/"summary.txt"]:
            z.write(item,item.name)
        if effects:
            z.write(dest/"masking.tsv","masking.tsv")
    target.with_suffix(".tmp").replace(target)
    print(len(raw),"model records saved in",target.resolve())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--partial",action="store_true")
    args = p.parse_args()
    report(args.folder,args.partial)
