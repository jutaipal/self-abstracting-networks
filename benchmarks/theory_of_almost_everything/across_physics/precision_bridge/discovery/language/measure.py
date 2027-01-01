"""Run blinded proposals. The search module can access neither truth nor test."""
from pathlib import Path
import json
import csv
import io
import gzip
import numpy as np
from san.hasa.revision import RevisionSession,SearchLanguage,Gate
from terrain import EPS,RADIUS

OUT = Path("out")
OUT.mkdir(exist_ok=True)


def save(name,items):
    f = io.StringIO()
    w = csv.DictWriter(f,fieldnames=list(items[0]),delimiter="\t",lineterminator="\n")
    w.writeheader()
    w.writerows(items)
    b = f.getvalue().encode()
    (OUT/name).write_bytes(gzip.compress(b,mtime=0) if name.endswith(".gz") else b)


def execute(model,box,first,initial,oracle,language,mode,seed,noise=False,
            precision=False,followups=6):
    session = RevisionSession(model,box,language=language,seed=seed,budget=512,
                           mode="learned" if mode=="random" else mode,random_design=mode=="random")
    first_pred = model.predict_all([first])[0]
    original = np.flatnonzero(abs(first_pred-initial)<=RADIUS)
    assert len(original)<=1
    old = int(original[0]) if len(original) else None
    session.record(first,initial,RADIUS)
    rng = np.random.default_rng(seed+900000)
    e = EPS if precision else RADIUS
    events = []
    falsified = old is None
    for step in range(1,followups+1):
        proposal = session.propose(e)
        if proposal is None:
            break
        point = proposal.settings
        before = len(session.pool)
        prior = None if old is None else float(model.predict_all([point])[0,old])
        # No outcome used for choosing this setting.
        val = float(oracle(point)[0])
        measurement = val+float(rng.uniform(-.025,.025)) if noise else val
        falsified |= prior is not None and abs(prior-measurement)>e
        status = session.record(point,measurement,e)
        events.append(dict(step=step,kind=proposal.kind,candidates=before,score=proposal.score,
                           settings=point,prior=prior,signal=val,reading=measurement,
                           radius=e,remaining=len(session.pool),status=status))
    return session,old,falsified,events


def describe(session):
    if session.solution is None:
        return ""
    s = session.solution
    return f"{s.rival}/{s.gate.op}/{s.gate.k}/{s.gate.depth}"


def fit_dictionary():
    from terrain import fresh,truth
    # Calibration is disjoint by seed. Vary both family and actor count.
    # No half-strength deformation, no original study responses.
    training, records = [],[]
    for seed in range(74501,74509):
        for j,family in enumerate(["phase","square"]):
            k = 1+(seed+j)%2
            model,box,first,ids = fresh(seed,family,k)
            op = "identity" if k==1 else ("product" if seed%3 else "minimum")
            location = "before" if seed%2 else "after"
            kind = "fold" if seed==74508 else "curved"
            coef = [-.75,-.25,.25,.75][(seed+j)%4]
            oracle = truth(family,ids,op,location,kind,coef)
            initial = float(oracle(first)[0])
            s,_,_,events = execute(model,box,first,initial,oracle,SearchLanguage(),
                                  "flat",seed*10+j,precision=True)
            # Only singletons that passed a new challenge enter the trace.
            if s.solution:
                training.append(s.solution.gate)
            records.append(dict(seed=seed,case=family,actual=kind,coefficient=coef,
                                initial=initial,first=first,choice=describe(s),status=s.status,
                                events=events))
    learned = SearchLanguage.abstract(training)
    bits = learned.encode(training)
    assert learned.decode(bits,len(training))==(learned,tuple(training))
    data = dict(records=records,macro=learned.macro,examples=len(training),
                bits=bits,plain_bits=SearchLanguage().encode(training),
                encoded_costs={str(o):len(SearchLanguage(o).encode(training))
                               for o in [None,"square","cube","fold","wave"]})
    (OUT/"dictionary.json").write_text(json.dumps(data,indent=1,allow_nan=False)+"\n")
    print("Learned",learned,"from",len(training),"solved programs",
          len(data["plain_bits"]),"to",len(bits),"bits.")


def frozen():
    data = json.loads((OUT/"dictionary.json").read_text())
    return SearchLanguage.decode(data["bits"],data["examples"])[0]


if __name__=="__main__":
    fit_dictionary()
