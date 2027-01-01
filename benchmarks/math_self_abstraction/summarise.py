"""Aggregate over fresh banks only. Distinguish measured times from code lengths."""
import json
from pathlib import Path
import sys
import numpy as np
from run import SEEDS


def report(path):
    def read(key):
        return json.loads((path/(str(key)+".json")).read_text())

    def mean(values):
        return round(float(np.mean(list(values))), 5)

    def med(values):
        return round(float(np.median(values if np.isscalar(values) else list(values))), 5)

    rows = [read(i) for i in SEEDS]
    null = [read(str(i)+"_null") for i in SEEDS]
    route, comp, transfer = map(read, ["routing", "compositions", "transfer"])
    t = [s for s in read("timing")["timings"] if not s["null"]]
    totals = {}
    novel = sum(s["n_novel"] for s in rows)
    n = sum(s["n"] for s in rows)
    for key in rows[0]["arms"]:
        r = [s["arms"][key] for s in rows]
        d = dict(bits=mean(a["total"]/512 for a in r), header=mean(a["setup"] for a in r),
                 known_payload=sum(a["known"] for a in r)/(n-novel),
                 novel_payload=sum(a["novel"] for a in r)/novel)
        if key in t[0]["search_ms"]:
            d.update(optimal=sum(a["minimum"] for a in r),
                     confirm_optimal=sum(s["confirm"][key]["minimum"] for s in rows),
                     worst=max(a["worst"] for a in r),
                     search_ms=med(med(a["search_ms"][key]) for a in t),
                     encode_ms=med(med(a["end_to_end_ms"][key]) for a in t))
        totals[key] = d
    out = dict(n=n, novel=novel, arms=totals,
               recovered={k:sum(int(np.sum(s["learn"][k]["recovered"])) for s in rows)
                          for k in rows[0]["learn"]},
               null_bits={k:mean(a["arms"][k]["total"]/512 for a in null)
                          for k in ["flat_both", "mine_both"]},
               routing={k:mean(r[k]["total"]/512 for r in route) for k in ["routed", "separate"]},
               strict_cross=sum(r["strict_cross"] for r in route),
               calls=sum(r["calls"] for r in route),
               single_source_penalty=[(e["mixed"]["total"]-e["native"]["total"])/e["n"]
                                      for s in rows for e in s["one_source"].values()],
               time_ms={k:med(med(a[k]) for a in t) for k in
                        ["predict_raw_ms","predict_rebuilt_ms","decode_ms","teacher_ms"]},
               train_ms=med(a["train_ms"]["both_nn"] for a in t),
               mining_ms={k:med(a["mining_ms"][k] for a in t) for k in rows[0]["learn"]},
               peak_rss_kib=read("timing")["peak_rss_kib"])
    for label in ("within", "between"):
        p = [r[label] for r in comp]
        costs = {k:mean(row[k]/512 for row in p) for k in p[0]
                 if k not in ("origins","strict_cross","calls","routed","separate")}
        for key in ("routed", "separate"):
            costs[key] = mean(row[key]["total"]/512 for row in p)
        costs["best_translation_in_hindsight"] = mean(min(d["translate_power"],
                                                          d["translate_falling"])/512 for d in p)
        out[label] = dict(bits=costs, strict_cross=sum(r["strict_cross"] for r in p),
                          calls=sum(r["calls"] for r in p),
                          transfer={k:dict(optimal=sum(d[label][k]["minimum"] for d in transfer),
                                           bits=mean(d[label][k]["total"]/512 for d in transfer),
                                           worst=max(d[label][k]["worst"] for d in transfer))
                                    for k in transfer[0][label]})
    ft = read("forms_timing")[1:]
    out["forms"] = {k:med(med(i[k]) for i in ft) for k in ft[0] if k!="seed"}
    return out


if __name__=="__main__":
    path = Path(sys.argv[1])
    (path/"summary.json").write_text(json.dumps(report(path), indent=2)+"\n")
