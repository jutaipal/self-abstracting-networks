"""Learn from anonymous transitions, initial words and paid integer observations."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from san.hasa.urhasa import Language, Op, Writer, learn
from san.hasa.red_plenty import (fit_kantorovich_continuous_mixer,
                                 apply_kantorovich_continuous_mixer)
from sharing.learn import decode,response_table
from exceptions.design import read as previous
from fit import save

OUT=Path(__file__).parent/'results'
BASE=tuple(range(0,20,5))


def read(k):
    return json.loads((OUT/(k+'.json')).read_text())


def commands(panel):
    """Compile every token into a shortest executable program, no physical labels."""
    ids=range(len(panel['transitions'][0]))
    targets=Language.finite('display',ids,[
        Op('s'+str(i),0,lambda i=i:i) for i in ids])
    buttons=Language.finite('buttons',ids,[Op('home',0,lambda:panel['home'])]+[
        Op('p'+str(i),1,lambda k,row=row:row[k]) for i,row in enumerate(panel['transitions'])])
    w=learn(targets,buttons,max_ops=16,budget=4096,rounds=0)
    w0=Writer.decode(w.encode(),targets,buttons)
    words={}
    for i in ids:
        name='s'+str(i)
        if name in w0.missing:
            continue
        term=w0.write((name,))
        assert buttons.evaluate(term)==i
        word=[]
        while term[0]!='home':
            word.append(int(term[0][1:]))
            term=term[1]
        words[i]=word[::-1]
    assert not w.missing and not w.history[-1].exhausted
    return dict(words=[words[i] for i in ids],code=w.encode(),attempts=w.history[-1].attempts)


def reader(fit):
    gate=response_table()
    @lru_cache(None)
    def sensor(q,z):
        return int(decode(fit['tests']['u'+str(q//5)],int(z),gate))
    return sensor


def histories(sensor,raw,codes):
    # At home, infer the pre-error table by nearest legal code. Demand uniqueness.
    ids=np.full((20,2,2),-1,int)
    base=[]
    for i,row in enumerate(raw):
        y=sum(sensor(q,z)<<q for q,z in enumerate(row))
        match=[x for x in codes if (x^y).bit_count()<=1]
        assert len(match)==1
        x=match[0]
        base.append(x)
        for q in range(20):
            if x==y or (x^y)>>q&1:
                ids[q,(x>>q)&1,(y>>q)&1]=i
    assert (ids>=0).all()
    return sorted(set(base)),ids


def contrasts(codes):
    # No link names or grouping descriptions. Keep all two-edit differences.
    return sorted({tuple(j for j in range(20) if (x^y)>>j&1)
                   for x in codes for y in codes if (x^y).bit_count()==2})


def ranking(pilot,length):
    # Leave an entire baseline sensor out. All measurements of that sensor
    # are excluded from each feature used to predict it.
    same=length[:,None]==length
    def length_rate(a):
        return (same@a.sum(0)+.5)/(same.sum(1)*len(a)+1)
    primary=[]
    secondary=[]
    for i in range(len(pilot)):
        a=np.delete(pilot,i,axis=0)
        primary.append(length_rate(a))
        secondary.append(a.mean(0))
    mix=fit_kantorovich_continuous_mixer(np.array(primary),np.array(secondary),pilot,
        groups=np.repeat(np.arange(len(pilot)),len(length)))
    off=length_rate(pilot)
    empirical=pilot.mean(0)
    on=apply_kantorovich_continuous_mixer(mix,off,empirical)
    return dict(off=off,on=on,pooled=empirical),mix.to_dict()


def search(sensor,ids,raw,words,deltas,seed):
    states=sorted((s for s,w in enumerate(words) if w),key=lambda s:(len(words[s]),words[s]))
    length=np.array([len(words[s]) for s in states])
    def ask(s,q,x,y):
        return sensor(q,raw[s,ids[q,x,y],q])
    # A candidate must restore the ordinary bit in all four combinations.
    # Stop at the first counterexample. Do not use test labels for stopping.
    cases=[(1,1),(0,0),(1,0),(0,1)]
    pilot=np.array([[all([ask(s,q,x,y)==x for x,y in cases]) for s in states]
                    for q in BASE],float)
    scores,mix=ranking(pilot,length)
    def policy(mode,rng=None):
        cost=0
        found=[]
        logs=[]
        for questions in deltas:
            q=questions[0]
            if mode=='random':
                order=rng.permutation(len(states))
            elif mode=='single':
                order=np.where(length==1)[0]
            elif mode=='short':
                order=range(len(states))
            else:
                if mode=='related':
                    a,b=divmod(q,5)
                    score=pilot[[a,b-1]].mean(0)
                else:
                    score=scores[mode]
                order=np.argsort(-score,kind='stable')
            pick=None
            trials=[]
            for j in order:
                s=states[j]
                for n,(x,y) in enumerate(cases,1):
                    cost+=1
                    if ask(s,q,x,y)!=x:
                        break
                else:
                    pick=[s,q]
                trials.append([s,n])
                if pick is not None:
                    break
            found.append(pick)
            logs.append(trials)
        overhead=pilot.size*len(cases) if mode in (*scores,'related') else 0
        return dict(picks=found,trials=logs,search=cost,pilot=overhead,total=overhead+cost)
    rec={m:policy(m) for m in ('off','on','short','single','pooled','related')}
    rng=np.random.default_rng([int(seed),87300])
    rec['random']=[policy('random',rng)['search'] for _ in range(64)]
    return dict(mixer=mix,models={k:v.tolist() for k,v in scores.items()},
                states=states,pilot=pilot.tolist(),runs=rec)


def audit(sensor,ids,raw,words):
    # Separate complete calibration for the unrestricted menu and lower bound.
    # Columns are indexed by (ordinary, apparent) in 00 01 10 11 order.
    return np.array([[[sensor(q,raw[s,r,q]) for r in ids[q].ravel()]
                      for q in range(20)] for s in range(len(words))],np.int8)


def run():
    codes=previous('model')['tables']
    sensor=reader(read('fits')['87101']['fit'])
    panels=read('interfaces')
    deltas=contrasts(codes)
    writers={s:commands(p) for s,p in panels.items()}
    save(OUT/'programs.json',writers)
    results={}
    effects={}
    with np.load(OUT/'calibration.npz') as raw:
        for key in sorted(k for k in raw if not k.startswith('home')):
            seed,task,fold=key.split('_')
            roots,ids=histories(sensor,raw['home'+fold],codes)
            words=writers[seed]['words']
            result=search(sensor,ids,raw[key],words,deltas,seed)
            result['roots']=roots
            result['ids']=ids.tolist()
            results[key]=result
            if fold=='0':
                print(key,result['mixer']['alpha_star'],
                      {m:r['total'] for m,r in result['runs'].items() if m!='random'},
                      'random',np.mean(result['runs']['random']),flush=True)
        save(OUT/'search.json',dict(deltas=deltas,devices=results))
        for key,r in results.items():
            seed=key.split('_')[0]
            effects[key]=audit(sensor,np.array(r['ids']),raw[key],writers[seed]['words'])
    np.savez_compressed(OUT/'effects.npz',**effects)


if __name__=='__main__':
    run()
