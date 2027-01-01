"""Run the adaptive policy against only the numerical sensor, then audit it."""
import json
from itertools import combinations
import numpy as np
from fit import save
from .learn import OUT,decode,response_table
from .simulator import banks,rules,scalar
from .policy import Session,refresh,canonical
import data


def execute(study,record,table,goal,read):
    run=Session(study,record,table,goal)
    while (question:=run.ask()) is not None:
        run.observe(read(*question))
    g,poss=run.result()
    return g,poss,run.trace


def run(study,rec,table,s,abc):
    names=sorted(rec['tests'])
    requests=[rec['tests'][name] for name in names]
    licensed=data.legal(rules(s),3)
    from evaluate import tup
    assert all(tup(test['term']) in licensed for test in requests)
    worlds=study['worlds']
    rng=np.random.default_rng([s,713])
    perm=rng.permutation(len(worlds))
    results=[]
    # Audit all conditions AFTER exercising the sequential interface.
    for ix,w in enumerate(worlds):
        group=tuple(w['group'])
        state=w['state']
        row={}
        for goal in ('label','id'):
            for failure in (0,1,2):
                def ask(test,i):
                    return scalar(abc,test,group,state,i,failure)
                g,options,trace=execute(study,rec,table,goal,ask)
                if goal=='id':
                    assert options==(tuple(w['bits']),)
                assert g==group and len(trace)==study[goal]['exact']['counts'][ix]
                if failure==0:
                    row[goal]=trace
                else:
                    assert [a[0] for a in trace]==[a[0] for a in row[goal]]
        # No need for state labels. Recover them after an arbitrary fresh reset.
        guessed=execute(study,rec,table,'label',lambda t,i:scalar(abc,t,group,state,i))[0]
        assignments=[]
        for other in worlds:
            if tuple(other['group'])!=group:
                continue
            inferred,reset=refresh(guessed,rec['tests'],table,
                   lambda j,t:scalar(abc,t,group,other['state']))
            assert len(reset)==len(set(guessed)) and inferred==tuple(other['bits'])
            assignments.append(dict(id=other['id'],observations=reset,inferred=inferred))
        row.update(found=guessed,resets=assignments)
        rows=[]
        for test in requests:
            values=[scalar(abc,test,group,state,i) for i in [None,*range(len(names))]]
            rows.append([decode(test,z,table) for z in values])
        # Entire-table comparison uses no model for how the switches act.
        assert canonical(map(tuple,rows))==group
        bits=[v[0] for v in rows]
        assert [rows[j][0 if i is None else i+1] for j,i in study['actions']]==w['row']
        shadow=worlds[perm[ix]]
        shuffled=execute(study,rec,table,'label',
            lambda t,i:scalar(abc,t,shadow['group'],shadow['state'],i))[0]
        broken=execute(study,rec,table,'label',
            lambda t,i:scalar(abc,t,group,state,i,broken=True))[0]
        row.update(profiles=rows,permutation=int(perm[ix]),baseline_equal=canonical(bits)==group,
                   alternatives=len({z['label'] for z in worlds if z['bits']==bits}),
                   shuffled=shuffled==group,broken=broken==group)
        results.append(row)
    return results


def main():
    frozen=json.loads((OUT/'frozen.json').read_text())
    policies=json.loads((OUT/'policies.json').read_text())
    table=response_table()
    assert json.loads(json.dumps(table))==frozen['gate']
    records={}
    for s,abc in banks():
        rec=frozen['fits'][str(s)]
        study=policies[str(len(rec['tests']))]
        records[str(s)]=run(study,rec,table,s,abc)
    values=[item for rows in records.values() for item in rows]
    summary={k:float(np.mean([z[k] for z in values])) for k in ('baseline_equal','shuffled','broken')}
    summary.update(cases=len(values),passive_unique=sum(z['alternatives']==1 for z in values),
                   refreshes=sum(len(z['resets']) for z in values))
    print(summary)
    # Compact records preserve each actual path and one copy of each reset.
    for s,rows in records.items():
        unique={}
        for row in rows:
            tests=row.pop('resets')
            for v in tests:
                assert unique.setdefault(v['id'],v)==v
            row['resets']=[v['id'] for v in tests]
        records[s]=dict(trials=rows,resets=[unique[i] for i in range(len(unique))])
    save(OUT/'discovery.json',dict(records=records,summary=summary))


if __name__=='__main__':
    main()
