"""Independent checks for the disagreement tests."""
from collections import defaultdict
import csv
import gzip
import json
import math
from generate import OUT


def rows(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(OUT/path,"rt") as f:
        yield from csv.DictReader(f,delimiter="\t")


def check():
    api = json.loads((OUT/"conflict_api.json").read_text())
    assert [api[k]["n_frames_required"] for k in
            ("formula_only","declared","bad_midpoint","control_supplied")]==[1,2,2,1]
    assert api["SC_equal"]==api["SC_opposite"] and not api["SC_opposite"]["conflicts"]
    assert api["SC_metadata"]["conflicts"]==["granularity"]
    for i in "01":
        assert api["echo_only"+i]["final_ambiguity_size"]==2
        assert api["phase_scan"+i]["remaining_candidates"]==[[int(i)]]
    null = list(rows("gate_null.tsv.gz"))
    assert len(null)==2997 and all(float(r["max_error"])>1e-10 for r in null)
    print("Checked conflict declarations, two simulated rivals and 2997 paired gate flips.")
    for r in rows("conflict.tsv"):
        if r["case"].startswith("hidden"):
            assert float(r["worst"])>=.5-1e-13
        if r["api"]=="H-ASA" and r["case"]=="observed_raw":
            assert float(r["worst"])<1e-10
    key = lambda r: tuple(r[k] for k in ("seed","arm","test","api"))
    errors = defaultdict(list)
    for r in rows("intervention_raw.tsv.gz"):
        ref = (1-math.cos(float(r["phi"])*float(r["b"])))/2
        assert abs(ref-float(r["actual"]))<1e-13
        errors[key(r)].append(float(r["predicted"])-ref)
    total = sum(map(len,errors.values()))
    for r in rows("intervention.tsv"):
        e = errors.pop(key(r))
        assert len(e)==int(r["n"])
        assert abs(max(map(abs,e))-float(r["worst"]))<1e-13
        assert abs(math.sqrt(sum(v*v for v in e)/len(e))-float(r["rmse"]))<1e-13
    assert not errors
    print("Rescored",total,"held-out predictions using the analytic partial-echo law.")


if __name__=="__main__":
    check()
