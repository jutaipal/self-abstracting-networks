"""Fresh, disjoint task episodes for two post hoc falsification tests."""
import json
from dataclasses import asdict
import numpy as np
from terrain import SEEDS,D,splits,truth
from transfer import CAL,TEST,Q,ALL,memory,ids,logits,mix,assess
from san.hasa.red_plenty import apply_kantorovich_mixer
from fit import OUT


def prepare(seed):
    rng = np.random.default_rng([seed,801])
    allowed = np.ones(1<<D,dtype=bool)
    for x,y in splits(seed,'masked',True).values():
        allowed[ids(x)] = False
    with np.load(OUT/f'transfer_{seed}.npz') as z:
        allowed[z['ids']] = False
    n = CAL+TEST
    codes = rng.choice(np.flatnonzero(allowed),size=(n,40+Q),replace=False)
    assert allowed[codes].all() and len(np.unique(codes))==codes.size
    x = (2*((codes[:,:,None]>>np.arange(D))&1)-1).astype(np.int8)
    library,_ = memory(seed)
    labels = truth(seed)[:2]
    assigned = np.r_[rng.permutation(np.arange(CAL)%2),rng.permutation(np.arange(TEST)%2)]
    roles = np.array([library.index(labels[j]) for j in assigned])
    support_sign = rng.choice([-1,1],n)
    col = np.array(ALL)
    all_votes = x[:,:,col[:,0]]*x[:,:,col[:,1]]
    lib = all_votes[:,:,[ALL.index(k) for k in library]]
    designated = np.take_along_axis(lib,roles[:,None,None],axis=2)
    relevant = designated[:,:,0]*support_sign[:,None]
    other = rng.choice([ALL.index(p) for p in ALL if p not in library],n)
    unmatched = all_votes[np.arange(n),:,other]*support_sign[:,None]
    raw = dict(ids=codes,roles=roles,other=other,relevant=relevant,unmatched=unmatched,
               coin=rng.random((n,40)),mixed=rng.random(n))
    return all_votes,lib,designated,raw


def active(lib,raw,error):
    v = lib[CAL:]
    noisy = raw['relevant'][CAL:,:40]*np.where(raw['coin'][CAL:]<error,-1,1)
    truth = raw['relevant'][CAL:,40:]>0
    # The first response fits one sign per hypothesis. Only inputs and
    # this first response are available for selecting the second index.
    oriented = v[:,8:40,:]*(noisy[:,0,None]*v[:,0,:])[:,None,:]
    different = oriented[:,:,0]!=oriented[:,:,1]
    selected = np.where(different.any(1),8+different.argmax(1),1)
    report = {}
    for label,ix in [('random',np.ones(TEST,dtype=int)),('active',selected)]:
        j = np.arange(TEST)
        candidate = np.concatenate([v[:,:1],v[j,ix][:,None],v[:,2:8],v[:,40:]],axis=1)
        responses = np.stack([noisy[:,0],noisy[j,ix]],axis=1)
        values,counts = logits(candidate,responses)
        prob = 1/(1+np.exp(-values))
        report[label] = dict(**assess(prob,truth),unique=float(np.mean(counts==1)))
        raw[f'probe_{error}_{label}'] = prob
    raw[f'choice_{error}'] = selected
    return report


def unsafe_prior(all_votes,designated,raw,k):
    votes = np.concatenate([all_votes[:,:8,:],all_votes[:,40:,:]],axis=1)
    given = np.concatenate([designated[:,:8,:],designated[:,40:,:]],axis=1)
    streams = {}
    for reliability in (0.,.5,1.):
        # Exactly half relevant in each partition at the intermediate level.
        rank = np.r_[raw['mixed'][:CAL].argsort().argsort()/CAL,
                     raw['mixed'][CAL:].argsort().argsort()/TEST]
        rel = rank<reliability
        y = np.where(rel[:,None],raw['relevant'],raw['unmatched'])
        streams[reliability] = (logits(votes,y[:,:k])[0],logits(given,y[:,:k])[0],y[:,40:]>0)
    out = {}
    for reliability,(z,p,t) in streams.items():
        fitted = mix(z,p,t,raw['roles'])
        tests = {}
        for level,(a,b,actual) in streams.items():
            m = apply_kantorovich_mixer(fitted,a[CAL:],b[CAL:]).reshape(TEST,Q)
            tests[str(level)] = dict(mixed=assess(m,actual[CAL:]),
                prior=assess(1/(1+np.exp(-b[CAL:])),actual[CAL:]),
                cold=assess(1/(1+np.exp(-a[CAL:])),actual[CAL:]))
            raw[f'mix_{k}_{reliability}_{level}'] = m.astype(np.float32)
        out[str(reliability)] = dict(fit=asdict(fitted),test=tests)
    return out


def run(seed):
    votes,lib,d,raw = prepare(seed)
    record = dict(seed=seed,second={str(e):active(lib,raw,e) for e in (0.,.15)},
                  reliability={str(k):unsafe_prior(votes,d,raw,k) for k in (1,8)})
    np.savez_compressed(OUT/f'probe_{seed}.npz',**raw)
    return record


if __name__=='__main__':
    rec = [run(s) for s in SEEDS]
    (OUT/'probe.json').write_text(json.dumps(rec,indent=1,allow_nan=False)+'\n')
    for error in ('0.0','0.15'):
        for mode in ('random','active'):
            print(error,mode,{m:np.mean([r['second'][error][mode][m] for r in rec])
                              for m in ('acc','unique','nll','failed')})
    for k in ('1','8'):
        for rel in ('0.0','0.5','1.0'):
            rows = [r['reliability'][k][rel] for r in rec]
            print(k,rel,round(np.mean([v['fit']['alpha_star'] for v in rows]),3),
                  np.mean([[v['test'][rel][m]['acc'] for m in ('mixed','prior','cold')]
                           for v in rows],axis=0), 'wrong on test',np.mean([v['test']['0.0']['mixed']['acc'] for v in rows]))
