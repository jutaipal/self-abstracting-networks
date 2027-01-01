"""Verify archived sweeps and compute summary without any model selection."""
from pathlib import Path
from statistics import mean
import json
import struct
import sys
import zlib

from benchmarks.recipient_transfer.prepare import PANELS, sha, read
from san.hasa import edge_program
from .controls import DRAWS
from .study import SCHEDULE, NCONF, SEED


def aggregate(rows,controls,decoder):
    n = len(rows)
    table = []
    for i,pair in enumerate(SCHEDULE):
        steps = [r["steps"][i] for r in rows]
        props = [s["gate"]["provenance"] for s in steps]
        for s,p in zip(steps,props):
            if ((p["graph_weight"],p["math_weight"]) != pair or
                    s["bytes"]*8 != p["graph_bits"]+p["math_bits"]+p["shared_bits"] or
                    p["weighted_score"] != pair[0]*p["graph_bits"]+pair[1]*p["math_bits"]+p["shared_bits"]):
                raise ArithmeticError("price or length changed")
        cell = [r["replay"][str((0,1,2,3,0,3,0)[i])] for r in rows]
        entry = dict(weights=pair, bytes=mean(s["bytes"] for s in steps),
                     min_bytes=min(s["bytes"] for s in steps), max_bytes=max(s["bytes"] for s in steps),
                     graph_bits=mean(p["graph_bits"] for p in props),
                     math_bits=mean(p["math_bits"] for p in props),
                     graph_share=mean(t["graph_cells"]/(t["math_cells"]+t["graph_cells"]) for t in cell),
                     mixed=sum(min(t["graph_cells"],t["math_cells"])>0 for t in cell),
                     accepted=sum(s["gate"]["accepted"] for s in steps),
                     max_probe_error=max(s["gate"]["confirm_mae"] for s in steps))
        for split in ("ordinary","left"):
            group = [t[split] for t in cell]
            result = entry[split] = dict(decisions=sum(t["n"] for t in group),
                 flips=sum(len(t["changed"]) for t in group),
                 max_vs_float64=max(t["max_vs_float64"] for t in group),
                 max_vs_float32=max(t["max_vs_float32"] for t in group),
                 worst_nll_delta=max(t["direct"]["nll"] - t["dense"]["nll"] for t in group))
            for method in ("direct","dense"):
                result[method] = {key:mean(t[method][key] for t in group) for key in (
                    "accuracy","nll","worst_recall","ece","q99_nll","confident_errors")}
        table.append(entry)
    graph = table[3]["bytes"]
    costs = dict(archive=mean(r["archive_bytes"] for r in rows),
                 literal_with_reader=sum(r["steps"][0]["bytes"] for r in rows)+decoder,
                 graph_with_reader=sum(r["steps"][3]["bytes"] for r in rows)+decoder,
                 baseline_batch=sum(r["archive_bytes"] for r in rows))
    nulls = {}
    for tag in ("hidden","pixels_hidden"):
        draw_means = [mean(controls[str(row["seed"])][str(i)][tag]["bytes"] for row in rows)
                      for i in DRAWS]
        p = (1+sum(x<=graph for x in draw_means))/(1+len(draw_means))
        nulls[tag] = dict(mean=mean(draw_means), delta=mean(draw_means)-graph,
                          p_lower=p, adjusted=min(2*p,1.), means=draw_means)
    hierarchy = {k:mean(sum(l[k] for l in r["inventory"]) for r in rows)
                 for k in ("nodes","fixed_nodes","nonzero_calls","depth3_calls",
                           "root_slots","groups","unfactored_signed_edges")}
    hierarchy["same_partition_saving_bytes"] = 2*(hierarchy["fixed_nodes"]-hierarchy["nodes"])
    return dict(n=n, steps=table, costs=costs, order=nulls, hierarchy=hierarchy,
                accepted_short=sum(r["short"]["gate"]["accepted"] for r in rows))


def run(out):
    decoder = Path(edge_program.__file__).read_bytes()
    zipped = zlib.compress(decoder,9)
    payload = struct.pack("<I",len(zipped))+zipped
    (out/"reader.bin").write_bytes(payload)
    if zlib.decompress(payload[4:]) != decoder:
        raise ArithmeticError("reader source disagreement")
    cases = {p:[read(out/f"{seed}.json.gz") for seed in seeds] for p,seeds in PANELS.items()}
    controls = {}
    for p in cases:
        controls.update(read(out/f"{p}_controls.json.gz"))
    for i in range(4):
        h = cases["original"][0]["steps"][i]["gate"]["provenance"]["sha256"]
        if sha((out/f"stage{i}.bin").read_bytes()) != h:
            raise ArithmeticError("standalone example disagreement")
    trained = [r for k,v in cases.items() if k!="random_labels" for r in v]
    groups = {k:aggregate(v,controls,len(payload)) for k,v in cases.items()}
    groups["trained"] = aggregate(trained,controls,len(payload))
    summary = dict(groups=groups, reader_sha=sha(payload), reader_bytes=len(payload),
                   draws=DRAWS, teacher_seed=SEED, confirm=NCONF, short=256, screen=256)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+"\n")
    for name,g in groups.items():
        print(name,g["n"],[(round(s["bytes"],2),round(s["graph_share"],4),
                             s["accepted"],s["ordinary"]["flips"],s["left"]["flips"]) for s in g["steps"][:4]])
    print(groups["trained"]["costs"],groups["trained"]["hierarchy"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
