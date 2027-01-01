"""Independent outcomes from complex amplitudes and particle momenta."""
import json
import numpy as np
from bench import OUT,EPS,BAND,N,NORMALS,TEST,rows,save,dump
from particles import CASES,sample,flux
from san.hasa.urhasa.experiment import ExperimentalUrHASA as Search,Probe


def identify(pred,y,eps):
    probe = Probe((),0,pred,pred)
    return Search.compatible(range(len(pred)),[probe],[y],radius=eps)


def response(left,right,word,world):
    active = True
    for cmd in word:
        if cmd=="W":
            left = left*np.exp(.2j)
        elif cmd=="C" and world!="ignore" and active:
            left,right = left.conjugate(),right.conjugate()
            active = world=="repeat"
    return (left*right.conjugate()).real


def visible(p,x,a,b,word,world):
    active = True
    for cmd in word:
        if cmd=="W":
            p,x = x,a*x+b*p
        elif cmd=="C" and world!="ignore" and active:
            p = a*x+b*p
            active = world=="repeat"
    return x


def pulses(plan):
    frozen = plan["word"]
    a,b = plan["a"],plan["b"]
    results,triples = [],{}
    for seed in range(75701,75709):
        rng = np.random.default_rng(seed)
        l,r = np.exp(1j*rng.uniform(-np.pi,np.pi,(2,1024)))
        past = (l*r.conjugate()).real
        l = l*np.exp(.2j)
        now = (l*r.conjugate()).real
        noise0,noise1 = rng.uniform(-.01,.01,(2,1024))
        for policy,word in (("designed",frozen),("random","".join(rng.choice(list("WCS"),len(frozen)))),
                            ("one_pulse","WWCWSWW"),("sham",frozen.replace("C","S"))):
            calibration = np.loadtxt(OUT/"passive.tsv",skiprows=1)
            labels = plan["cases"]
            pred = np.array([np.mean((visible(*calibration.T,a,b,word,w)-calibration[:,1])**2)
                             for w in labels])
            if policy=="designed":
                np.testing.assert_allclose(pred,plan["predicted"],atol=1e-12,rtol=0)
            for idx,world in enumerate(labels):
                after = response(l,r,word,world)
                fitted = visible(past,now,a,b,word,world)
                measured = np.mean(((after+noise1)-(now+noise0))**2)
                survivors = identify(pred,measured,BAND)
                err = np.max(abs(fitted-after))
                assert err<1e-12
                results.append(dict(seed=seed,policy=policy,word=word,world=world,measurement=measured,
                     predicted=pred[idx],survivors="".join(map(str,survivors)),error=err,
                     correct=int(survivors==(idx,)),wrong=int(len(survivors)==1 and idx not in survivors)))
                if policy=="designed":
                    for i,y in enumerate(after):
                        triple = triples.setdefault((seed,i),dict(seed=seed,i=i,past=past[i],
                            now=now[i],e0=noise0[i],e1=noise1[i]))
                        triple[world] = y
    save("pulse_trials.tsv",results)
    save("pulse_readings.tsv.gz",list(triples.values()))
    return summarize(results)


def summarize(results):
    summary = {}
    for policy in dict.fromkeys(r["policy"] for r in results):
        group = [r for r in results if r["policy"]==policy]
        summary[policy] = dict(n=len(group),correct=sum(r["correct"] for r in group),
                         wrong=sum(r["wrong"] for r in group),
                         ambiguous=sum(len(r["survivors"])>1 for r in group),
                         incompatible=sum(not r["survivors"] for r in group),
                         max_error=float(max(r["error"] for r in group)))
    return summary


def gases(plan):
    rng_null = np.random.default_rng(75830)
    predicted = np.array([[float(row[f"case{i}"]) for i in range(8)] for row in rows("predictions.tsv")])
    j = plan["sensor"]
    axis = NORMALS.index((1,0,0))
    results,signals = [],[]
    for seed in range(75801,75809):
        rng = np.random.default_rng(seed)
        noises = rng.uniform(-EPS,EPS,32)
        random_sensors = rng.choice(TEST,len(noises))
        for i,s in enumerate(CASES):
            v = sample(rng,s)
            # Compare finite exact gas to independent Gaussian draws from
            # a continuously rotated distribution with the same population tensor.
            c = v.T@v/N
            lam,rot = np.linalg.eigh(c)
            continuous = (rng.normal(size=(N,3))*np.sqrt(lam))@rot.T
            # The out-of-family control has zero cross terms.
            for mode,u in (("exact",v),("continuous",continuous),("outside",sample(rng,np.zeros(3)))):
                if mode=="outside" and i:
                    continue
                q = flux(u,NORMALS)
                truth = i if mode!="outside" else -1
                signals.append(dict(seed=seed,mode=mode,case=truth,
                               **{f"p{k}":y for k,y in enumerate(q)}))
                if mode=="exact":
                    assert np.max(abs(predicted[:,i]-q))<1e-11
                policies = (("designed",j),("axis",axis),("random",None)) if mode=="exact" else ((mode,j),)
                for policy,sensor in policies:
                    for draw,noise in enumerate(noises):
                        k = int(random_sensors[draw]) if sensor is None else sensor
                        y = q[k]+noise
                        ids = identify(predicted[k],y,EPS)
                        results.append(dict(seed=seed,draw=draw,world=truth,policy=policy,sensor=k,
                            reading=y,noise=noise,pressure=q[k],survivors="".join(map(str,ids)),
                            correct=int(ids==(truth,)),wrong=int(len(ids)==1 and truth not in ids),
                            error=abs(q[k]-(predicted[k,i] if truth>=0 else 1.))))
    save("gas_readings.tsv.gz",results)
    save("flux.tsv.gz",signals)
    # Preserve all paired draws within a preparation, permute eight labels per seed.
    counts = np.zeros((8,8,8),int)
    for r in results:
        if r["policy"]=="designed" and len(r["survivors"])==1:
            counts[r["seed"]-75801,r["world"],int(r["survivors"])] += 1
    null = []
    for i in range(999):
        perm = rng_null.permuted(np.tile(np.arange(8),(8,1)),axis=1)
        hits = counts[np.arange(8)[:,None],np.arange(8),perm].sum()
        null.append(dict(draw=i,hits=hits,permutation="".join(map(str,perm.ravel()))))
    save("gas_null.tsv",null)
    return summarize(results)


if __name__=="__main__":
    import csv
    import gzip
    with gzip.open("../triples.tsv.gz","rt") as f:
        save("passive.tsv",[dict(previous=r["previous"],present=r["present"])
             for r in csv.DictReader(f,delimiter="\t") if float(r["noise"])==0 and
             r["mode"]=="relative" and r["seed"]=="75600"])
    plan = json.loads((OUT/"plan.json").read_text())
    report = dict(pulse=pulses(plan["phase"]),gas=gases(plan["gas"]))
    print(report)
    dump("score.json",report)
