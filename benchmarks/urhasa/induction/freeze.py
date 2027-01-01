"""No test split in this phase. Archive all inferred cells and null outcomes."""
from pathlib import Path
import json
import time
import resource

from world import SEEDS, dataset, answer_extra, digest
from san.hasa.urhasa.induction import induce, suggest, rectangle

DEST = Path('results')


def freeze(seed,r):
    fits,records = {},{}
    def fit(name,pairs):
        start = time.perf_counter()
        model,status = induce(pairs)
        fits[name] = model
        records[name] = dict(n=len(pairs),hash=digest(pairs),status=status,
                             program=model.describe() if model else None,
                             seconds=time.perf_counter()-start)
    train = dataset(seed,'train',r)
    fit('observed',train)
    fit('null',dataset(seed,'train',r,'null'))
    fit('comparison_only',dataset(seed,'train',r,'only'))
    assert dataset(seed,'train',r,'counter')==train
    # Remove all extensions, retaining the original full crossing at fixed length.
    roles,_ = rectangle(sorted(train))
    fixed = [(x,y) for x,y in train if len([t for t in x if t not in roles])==20]
    fit('fixed',fixed)
    if r==3:
        queries = suggest(train)
        extra = sorted({(q['token'],)*n for q in queries for n in (q['n']-1,q['n'])})
        records['selection'] = dict(queries=queries,extra=extra)
        fit('acquired',train+answer_extra(seed,r,extra))
        # New layouts with the same number of response rows, original count range.
        filler, = {t for x,y in train for t in x}-roles-{q['token'] for q in queries}
        control = [(filler,)+(q['token'],)*n for q in queries for n in (7,8)]
        fit('matched',train+answer_extra(seed,r,control))
    records['rss_kib'] = resource.getrusage(0).ru_maxrss
    return fits,records


if __name__=='__main__':
    for r in (2,3):
        for s in SEEDS:
            models,report = freeze(s,r)
            (DEST/f'{s}_{r}_rules.json').write_text(json.dumps(report,indent=1)+'\n')
            print(s,r,[(k,v['status']) for k,v in report.items()
                       if isinstance(v,dict) and 'status' in v])
            if s==SEEDS[0] and r==3:
                print(report['selection'])
