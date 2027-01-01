"""Independent, equally likely operands with zero identity-specific history."""
from itertools import combinations
import json
import numpy as np

from sources import plan
from terrain import trials,coefficients,experiments,witnesses,oracle,nested_truth
from numeric import direct_test
from compare import average
from run import OUT,choices,lookup,label,stats,reduce,dump,compile_check,MODES
from tables import Partition
from san.hasa.red_plenty import fit_kantorovich_continuous_mixer

FLAT = np.ones(6)/6


def fresh():
    pool = [(a,b) for a,b in combinations(range(-10,11),2)
            if a*b!=0 and a!=-b and max(abs(a),abs(b))>7]
    rng = np.random.default_rng(84400)
    rng.shuffle(pool)
    for s in range(84401,84413):
        q = np.array([pool.pop() for _ in range(6)])
        for row in q:
            rng.shuffle(row)
        yield s,np.column_stack((q,np.ones(6,dtype=int)))*rng.choice([-1,1],(6,1))


def fit(records):
    # Match the original calibration objective. Integrate all target
    # assignments exactly with no information about the test operands.
    data = {k:[] for k in MODES}
    for s,abc in list(fresh())[:4]:
        co = coefficients(abc,trials())
        for name,space,rep,idx,x,part in choices(s,records[str(s)],FLAT):
            ids = lookup(space,co)
            assert min(ids)>=0
            joint = np.bincount(ids,minlength=len(space.coeff))/len(ids)
            mass = np.bincount(part.groups,weights=joint)[part.groups]
            scale = np.sqrt(mass*len(joint))
            target = joint/np.maximum(mass,1.e-30)
            data[name].append((scale*part.flat,scale*part.pop,scale*target,
                               np.full(len(joint),s)))
    result = {}
    for mode,parts in data.items():
        a,b,y,g = map(np.concatenate,zip(*parts))
        result[mode] = fit_kantorovich_continuous_mixer(a,b,y,groups=g)
    return result


def canon(abc):
    t = coefficients(abc,trials())
    return set(map(tuple,t*t[:,13:14]))


def execute():
    previously = set().union(*(canon(abc) for s,abc,p in plan()))
    records = {}
    for s,abc in fresh():
        current = canon(abc)
        assert not current & previously
        previously.update(current)
        records[str(s)] = direct_test(s,abc,FLAT)
    mixers = fit(records)
    dump(OUT/'strict_frozen.json',dict(banks=records,mixers={k:v.to_dict() for k,v in mixers.items()}))
    print({k:v.alpha_star for k,v in mixers.items()},flush=True)
    results,totals = {},[]
    for s,abc in list(fresh())[4:]:
        bank = records[str(s)]
        t = trials()
        co = coefficients(abc,t)
        raw = dict(source=abc,targets=co,pools=experiments(s),witnesses=witnesses(s),
                   choices=np.zeros((len(MODES),8),int),answers=np.zeros((len(MODES),8,len(t)),int))
        rows = {k:[] for k in MODES}
        w = np.ones(len(t))/len(t)
        for mode,space,rep,idx,x,part in choices(s,bank,FLAT,mixers):
            if mode=='random':
                base = space
            if mode in ('random','wide') and rep==0:
                raw[mode+'_coeff'] = space.coeff
                raw[mode+'_mass'] = space.mass
            y = label(abc,x,mode)
            ids = lookup(space,co)
            assert min(ids)>=0 and np.array_equal(part.values[ids],y)
            raw['choices'][MODES.index(mode),rep] = idx
            raw['answers'][MODES.index(mode),rep] = y
            rec = {m:reduce(stats(part,y,ids,m),w) for m in part.weights}
            if mode=='random':
                assert np.isclose(rec['off']['exact'],bank['exact'][rep])
            if mode in ('random','active'):
                rec['shift_one'] = reduce(stats(part,y+1,np.full(len(t),-1),'on'),w)
            rows[mode].append(rec)
        check = compile_check(bank,base,abc,s)
        dump(OUT/f'strict_{s}.json',dict(rows=rows,**check))
        np.savez_compressed(OUT/f'strict_{s}.npz',**raw)
        results[str(s)] = {k:average(v) for k,v in rows.items()}
        totals.append(check['validated'])
        print(s,totals[-1],results[str(s)]['random']['on']['exact'],flush=True)
    dump(OUT/'strict.json',dict(banks=results,validated=totals,mean=average(list(results.values()))))


if __name__=='__main__':
    execute()
