"""Reoptimize the retained empirical candidates for three different receivers."""
import gzip
import json
import os
import importlib.util
from pathlib import Path
import numpy as np
from receive import IDS, WIDTH, MODES, archive, bundle, emit, translate
import wire
from observations import get, Task, SEED

ROOT = Path(__file__).resolve().parents[3]
TM = ROOT / "total_mdl"
OUT = Path(__file__).resolve().parent / "out"


def targets():
    os.environ["TAE_SNAPSHOT"] = str(ROOT/"results")
    ts = list(get())
    with gzip.open(ROOT/"expansion/sample.json.gz") as stream:
        for d in json.load(stream):
            if "excluded" not in d:
                ts.append(Task(d["name"],d["x"],d["y"],d["group"]))
    assert len(ts) == 42
    ans = {}
    for i, t in enumerate(ts):
        if not wire.applies(t.name,"joint"):
            continue
        assert np.array_equal(dict(wire.inputs(wire.DESIGN))[t.name], t.x)
        tr = t.parts(SEED)[0]
        mean = t.y[tr].mean()
        signs = np.random.default_rng(114011+i).choice([-1,1], size=t.group.max()+1)
        ans[t.name] = (t.y,mean+signs[t.group]*(t.y-mean))
    return ans


def planner(mode):
    # Isolated instance per receiver. Install the price function BEFORE
    # dominance pruning. The original module and source files stay unchanged.
    spec = importlib.util.spec_from_file_location("pricing_"+mode, TM/"select_mdl.py")
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    core.OUT = TM/"results"
    assert core.IDS == IDS
    core.program_bytes = lambda p, ids, wide: emit(mode, p)
    return core


def main():
    OUT.mkdir(exist_ok=True)
    truth = targets()
    assert sum(len(a) for a,b in truth.values()) == 7621
    source = bundle([ROOT/"language.py",ROOT/"edges.py",ROOT.parent/"measurements.py",
                     ROOT/"expansion/collect.py",TM/"wire.py",Path(__file__).with_name("receive.py")])
    summary = dict(source_bytes=len(source),design_bytes=len(wire.DESIGN),terms=len(IDS),
                   bits_per_id=WIDTH, rows=[])
    records = {}
    for mode in MODES:
        core = planner(mode)
        for null in (0,1):
            rows = [r for r in core.get_menu(null) if r["e"] == .1 and wire.applies(r["name"],"joint")]
            assert len(rows) == 29 and set(truth) == {r["name"] for r in rows}
            m = core.Menu(rows,"joint","hasaPacked+")
            best = m.solve()
            other = m.solve(sign=-1)
            assert best[0] == other[0]
            for k in sorted(set([0,1,2,3,len({p for p,c in best[1].values()})])):
                sol = m.solve(force=k)
                if sol is None:
                    continue
                raw, metrics, assignments = m.pack(sol)
                coded = bytes([MODES.index(mode)])+raw
                if mode == "table" and not null and k == 3:
                    assert raw == (TM/"results/packed.bin").read_bytes()
                decoded = archive(coded)
                assert set(decoded) == set(truth)
                err = max(float(np.max(abs(decoded[r["name"]]-truth[r["name"]][null]))/r["sd"]) for r in rows)
                assert err <= .1
                key = f"{mode}.{null}.{k}"
                records[key] = coded.hex()
                summary["rows"].append(dict(key=key,mode=mode,null=null,k=k,
                    optimum=sol[0] == best[0], max_sd=err, before_selector=len(raw),
                    message=len(coded), with_source=len(source)+len(coded),
                    programs=sorted({p for p,c in sol[1].values()}),
                    active=[a["task"] for a in assignments if a["id"]]))
            print(mode,null,"minimum",best[0],"plus one selector byte")
    (OUT/"measured.json").write_text(json.dumps(summary, indent=1)+"\n")
    (OUT/"archives.json").write_text(json.dumps(records)+"\n")


if __name__ == "__main__":
    main()
