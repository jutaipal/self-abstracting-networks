"""Freeze actual byte streams and all controls without viewing test scores."""
from pathlib import Path
import sys
from time import perf_counter
import zipfile

from san.hasa import (encode_recipient,decode_recipient,fit_recipient_gains,
                      encode_residual,decode_residual)
from san.hasa.residual_transfer import rounded
from benchmarks.residual_transfer.study import compare
from .prepare import PREVIOUS, PANELS, DONORS, get_models, models, read, sha, store


def transfer_gains():
    teachers = []
    for offset in (0,1000):
        group = get_models(PREVIOUS,offset)
        teachers.extend(group[s+offset] for s in DONORS)
    return fit_recipient_gains(teachers)


def candidate(m,p,target,local=False,exact=False,**args):
    if local:
        data,bill = encode_residual(m,p,exact=exact)
        decoded = decode_residual(data)
    else:
        data,bill = encode_recipient(m,p,exact=exact,**args)
        decoded = decode_recipient(data)
    compare(decoded,target)
    bill["sha"] = sha(data)
    return data,bill


def freeze(out,panel,gains):
    recipients = models(out,panel)
    targets = read(out/"targets.json.gz")
    records,ready = {},{}
    for k,m in recipients.items():
        record = records[k] = {}
        with zipfile.ZipFile(out/f"{k}.zip","w") as z:
            for tag in ("primary","coarse","fine","exact"):
                p = targets[str(k)]["primary" if tag=="exact" else tag][-1]["precision"]
                target = m if tag=="exact" else rounded(m,p)
                r = record[tag] = {}
                options = dict(local=dict(local=True),online={})
                if tag=="primary":
                    ready[k] = (m,p,target)
                    options.update(incoming=dict(sides=1),outgoing=dict(sides=2),
                                   donors=dict(gains=gains),fitted=dict(gains=fit_recipient_gains([m],p)))
                for name,args in options.items():
                    blob,info = candidate(m,p,target,exact=(tag=="exact"),**args)
                    r[name] = info
                    if name=="online":
                        z.writestr(zipfile.ZipInfo(tag+".rct"),blob)
                if panel in ("original","repeat"):
                    prev = read(PREVIOUS/("bills0.json.gz" if panel=="original" else "bills1000.json.gz"))
                    if tag!="fine" and prev[str(k)]["local"][tag]["sha"]!=r["local"]["sha"]:
                        raise ArithmeticError("changed local code")
        print(panel,k,record["primary"]["local"]["bytes"]-record["primary"]["online"]["bytes"],
              flush=True)
    store(out/(panel+"_bills.json.gz"),records)
    return ready


def nulls(out,panel,ready):
    # Same recipe length, order and original target. Recompute the predictor from scratch.
    draws = {}
    start = perf_counter()
    for seed in range(1,199):
        rows = draws[seed] = {}
        for k,(m,p,target) in ready.items():
            blob,bill = candidate(m,p,target,shuffle=seed)
            rows[k] = dict(bytes=len(blob),layers=[r["bytes"] for r in bill["layers"]],
                           sha=bill["sha"])
        if seed%50==0 or seed==198:
            store(out/(panel+"_nulls.json.gz"),draws)
            print(panel,seed,round(perf_counter()-start,2),flush=True)


def run(out):
    gains = transfer_gains()
    store(out/"gains.json",dict(donor=list(gains)))
    ready = {panel:freeze(out,panel,gains) for panel in PANELS}
    for panel in PANELS:
        nulls(out,panel,ready[panel])


if __name__=="__main__":
    run(Path(sys.argv[1]))
