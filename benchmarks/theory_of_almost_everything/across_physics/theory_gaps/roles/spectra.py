"""Apply the frozen experiments to observed vacuum wavelengths only.

No numerical level value or Ritz wavelength enters the analysis. The
selector sees edge existence and categorical names, never wavelengths,
their order in the file, uncertainties or provenance.
"""
from collections import defaultdict, Counter
from itertools import combinations
from fractions import Fraction
from pathlib import Path
from math import floor, ceil
import csv
import json
import os

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ["DATA_DIR"])
OUT = Path("spectra")
FRESH = ["He","C","N","O","Ne","Na","Ar","K"]
OLD = ["H","Fe","Mg","Ca","Ti","Cr","Co","Ni"]
TEMPLATES = {"triangle":("triangle","02"),"chain":("missing_shortcuts","03"),
             "diamond":("unknown_site_offset","23")}
SCALE = 10**6
GAPS = [10000,100000,1000000,10000000]


def load(atom):
    rows = defaultdict(list)
    with (DATA/(atom+"I_lines.csv")).open(newline="") as f:
        for r in csv.DictReader(f):
            def get(key):
                return r.get(key,"").strip('=" ')
            a,b = [tuple(get(col+"_"+side) for col in ("conf","term","J")) for side in "ik"]
            w = get("obs_wl_vac(nm)")
            if w and all(a+b) and a!=b:
                rows[a,b].append((w,get("unc_obs_wl"),get("line_ref")))
    return {k:v[0] for k,v in rows.items() if len(v)==1},sum(len(v)>1 for v in rows.values())


def adjacency(edgekeys):
    out = defaultdict(set)
    for a,b in edgekeys:
        out[a].add(b)
    return dict(out)


def rectangle_extensions(edgekeys):
    # Same categorical packing as the earlier experiment. Count a connector
    # in either direction on either side without using its value.
    links = adjacency(edgekeys)
    used = set()
    result = []
    for a,b in combinations(sorted(links),2):
        if a in used or b in used:
            continue
        available = sorted((links[a]&links[b])-used-{a,b})
        if len(available)<2:
            continue
        c,d = available[:2]
        result.append(sum((x,y) in edgekeys or (y,x) in edgekeys for x,y in [(a,b),(c,d)]))
        used.update((a,b,c,d))
    return result


def candidates(out,kind):
    for a in sorted(out):
        for b in sorted(out[a]):
            follow = out.get(b,set())
            if kind=="triangle":
                for c in sorted(follow & out[a]):
                    yield a,b,c
            elif kind=="chain":
                for c in sorted(follow-out[a]-{a}):
                    for z in sorted((out.get(c,set()) & out[a])-follow-{b}):
                        yield a,b,c,z
            else:
                assert kind=="diamond"
                for c in sorted(v for v in out[a] if b<v):
                    for z in sorted((follow & out.get(c,set()))-{a}):
                        yield a,b,c,z


def pack(edgekeys,kind):
    used,chosen = set(),[]
    for nodes in candidates(adjacency(edgekeys),kind):
        assert len(nodes)==len(set(nodes))
        if used.isdisjoint(nodes):
            used.update(nodes)
            chosen.append(nodes)
    return chosen


def layout(spec,kind):
    key,target = TEMPLATES[kind]
    word, = spec[key]["minimum"]["words"]
    code = {op[1:]:(1 if op[0]=="+" else -1) for op in word}
    # All rows have coefficient ±1. Solve for the masked line last.
    s = code.pop(target)
    return [(e,-sign*s) for e,sign in code.items()]+[(target,-1)]


def interval(obs,k):
    w,u,_ = obs
    if not u:
        return None
    w,r = Fraction(w),k*Fraction(u)
    assert w>r>0
    return floor(10**7*SCALE/(w+r)),ceil(10**7*SCALE/(w-r))


def classify(a,b,g):
    shared = a<=0<=b
    separated = a<=-g or b>=g
    return "both" if shared and separated else "shared_only" if shared else (
        "different_only" if separated else "neither")


def measure(panel):
    data = panel["observations"]
    signs = panel["signs"]
    # Errors in inverse cm, recorded as integral millionths.
    points = [round(10**7*SCALE/Fraction(w)) for w,_,_ in data]
    prediction = sum(t*x for t,x in zip(signs[:-1],points[:-1]))
    panel.update(predict=prediction,target=points[-1],error=prediction-points[-1])
    if not all(item[1] for item in data):
        return
    envelopes = {}
    for k in (1,2,4):
        bounds = [interval(v,k) for v in data]
        lo = sum(l if s==1 else -h for s,(l,h) in zip(signs,bounds))
        hi = sum(h if s==1 else -l for s,(l,h) in zip(signs,bounds))
        assert lo<=panel["error"]<=hi
        doubled = 2*sum(max(z-l,h-z) for z,(l,h) in zip(points,bounds))
        envelopes[k] = [lo,hi,doubled]
    panel["bands"] = envelopes


def groups(panels):
    roots = []
    for panel in panels:
        r = set(obs[2] or "missing" for obs in panel["observations"])
        for j in reversed(range(len(roots))):
            if roots[j]&r:
                r |= roots.pop(j)
        roots.append(r)
    return len(roots)


def median(vals):
    import statistics
    return statistics.median(vals)/SCALE if vals else None


def summary(panels):
    intervals = [p for p in panels if "bands" in p]
    wins = []
    for atom in FRESH+OLD:
        chosen = sorted((p for p in panels if p["atom"]==atom),key=lambda p:p["predict"])
        for x,y in zip(chosen[::2],chosen[1::2]):
            wins.append([abs(x["error"])+abs(y["error"]),abs(x["predict"]-y["target"])+
                         abs(y["predict"]-x["target"])])
    rates = {}
    for k in (1,2,4):
        bounded = [p["bands"][k] for p in intervals]
        rows = {}
        for g in GAPS:
            labels = [classify(l,h,g) for l,h,b in bounded]
            rows[str(g)] = dict(Counter(labels))
            rows[str(g)]["resolved_design"] = sum(g>b for l,h,b in bounded)
        rates[k] = dict(compatible=sum(l<=0<=h for l,h,b in bounded),gaps=rows,
                        median_strict_threshold=median([b for l,h,b in bounded]))
    return dict(n=len(panels),complete=len(intervals),source_components=groups(panels),
                median_error=median([abs(p["error"]) for p in panels]),
                no_duplicate=sum(not p["blended"] for p in panels),
                pairs=len(wins),pair_wins=sum(a<b for a,b in wins),
                pair_ties=sum(a==b for a,b in wins),
                paired_mae=[sum(v[j] for v in wins)/(len(wins)*2*SCALE) for j in [0,1]] if wins else [],
                sensitivity=rates)


def main():
    assert __debug__
    OUT.mkdir(exist_ok=True)
    spec = json.loads(Path("design.json").read_text())
    all_data = []
    chart = {}
    for atom in FRESH+OLD:
        edges,excluded = load(atom)
        inventory = sorted({vertex for edge in edges for vertex in edge})
        names = {v:j for j,v in enumerate(inventory)}
        repeats = Counter(Fraction(w) for w,_,_ in edges.values())
        ext = rectangle_extensions(set(edges))
        chart[atom] = dict(spectrum="fresh" if atom in FRESH else "previous",
                           classified=len(edges),duplicate_keys=excluded,
                           rectangles=len(ext),connectors=ext)
        raw = []
        for kind in TEMPLATES:
            coeffs = layout(spec,kind)
            sets = pack(set(edges),kind)
            # Check that changing input order cannot select another panel.
            assert sets==pack(list(reversed(edges)),kind)
            for nodes in sets:
                values = [edges[nodes[int(e[0])],nodes[int(e[1])]] for e,_ in coeffs]
                panel = dict(atom=atom,kind=kind,vertices=[names[v] for v in nodes],
                             order=[e for e,_ in coeffs],signs=[s for _,s in coeffs],
                             observations=values,blended=any(repeats[Fraction(w)]>1 for w,_,_ in values))
                measure(panel)
                raw.append(panel)
            chart[atom][kind] = summary([p for p in raw if p["kind"]==kind])
        # Split files by template. Vertex keys can be regenerated from
        # the categorical columns and are independent of all measurements.
        for kind in TEMPLATES:
            chosen = [r for r in raw if r["kind"]==kind]
            if chosen:
                (OUT/f"{atom}_{kind}.jsonl").write_text("".join(
                    json.dumps(p,separators=(",",":"))+"\n" for p in chosen))
        all_data.extend(raw)
        print(atom,len(ext),sum(v>0 for v in ext),[(chart[atom][k]["n"],chart[atom][k]["complete"])
                                                 for k in TEMPLATES])
    for key,atoms in [("fresh",FRESH),("previous",OLD)]:
        report = {}
        for kind in TEMPLATES:
            q = [p for p in all_data if p["atom"] in atoms and p["kind"]==kind]
            report[kind] = summary(q)
            report[kind]["unique_wavelengths"] = summary([p for p in q if not p["blended"]])
        (OUT/(key+".json")).write_text(json.dumps(report,indent=1,allow_nan=False)+"\n")
        (OUT/(key+"_elements.json")).write_text(json.dumps({a:chart[a] for a in atoms},
                                                            separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    main()
