"""Post hoc factorial comparison and controlled refits of deployed families."""
from pathlib import Path
import sys
import numpy as np
from san.hasa.urhasa.library_mdl import unpack_library
from san.hasa.urhasa.compiled_layer import predict_mean
from paired_run import upstream,Layer1,hourly,loss,rice,digest,ENDPOINTS
from paired_search import FAMILIES,pick,X,ROOT
from paired_audit import table,load,save,wtl

def active(word):
    # Decode the gamma-delimited dictionary of the compiled binary64 predictor.
    n=word.index('1')
    size=int(word[n:2*n+1],2)
    roots=set(unpack_library(word[2*n+1:2*n+1+size]))
    assert roots<={X,*[t for family in FAMILIES for t in family]}
    return sum(1<<i for i,family in enumerate(FAMILIES) if roots.intersection(family))

def run(path,out,dest):
    x,parts,f,day=upstream.load(path)
    bank=Layer1(x,parts[0])
    words={r['key']:r['bits'] for r in table(out/'programs.tsv')}
    rows=[]
    for job,arms in load(out).items():
        track,gas,seed,roll=job.split('_')
        if int(roll):continue
        y=f[gas+'(GT)'].to_numpy(float)
        ix=[m&np.isfinite(y)&(y!=-200) for m in parts]
        sc,te=ix[2],ix[4]
        u=ENDPOINTS[gas][1]
        for arm in ('portfolio','sieve'):
            z=arms[arm]
            for rule in ('mdl','small'):
                r=z[pick(z,rule)]
                if track=='daily':
                    live=r['live']
                    ref=arms['oracle'][live]
                    equal=ref['digest']==r['digest']
                    test=ref['test']
                    solver=int(seed)
                    checks=0
                else:
                    word=words[r['program']]
                    live=active(word)
                    # A new bank has no search cache. The compact program must stand alone.
                    clean=Layer1(x.copy(),parts[0])
                    pred=predict_mean(clean,word)
                    for k,key in ((te,'test'),(sc,'rmse')):
                        np.testing.assert_allclose(loss(y[k],pred[k]),r[key],atol=1e-10,rtol=1e-12)
                    assert rice(y[te],pred[te],u)==r['trice']
                    solver=int(seed)+r['slot']
                    p,compiled=hourly(bank,live,y,ix,day,solver)
                    prediction=p.predictor_fn(bank.evaluate(ROOT[live]))
                    np.testing.assert_allclose(predict_mean(bank,compiled),prediction,atol=1e-10,rtol=1e-12)
                    test=loss(y[te],prediction[te])
                    equal=digest(prediction[te])==r['digest']
                    checks=p.n_candidates_searched
                assert live&r['mask']==live
                rows.append(dict(track=track,gas=gas,seed=seed,arm=arm,rule=rule,
                       solver=solver,mask=r['mask'],live=live,model=r['model'],
                       screen=r['rmse'],test=r['test'],test_bits=r['trice']+r['model'],
                       full_match=int(r['digest']==arms['portfolio'][7]['digest']),
                       refit=test,identical=int(equal),new_candidates=checks,
                       screen_ok=int(r['rmse']<=min(1.05*z[0]['rmse'],1.01*arms['portfolio'][7]['rmse']))))
    save(dest,rows)
    for track in ('daily','hourly'):
        def group(arm,rule):
            return [r for r in rows if r['track']==track and r['arm']==arm and r['rule']==rule]
        for arm in ('portfolio','sieve'):
            for rule in ('mdl','small'):
                g=group(arm,rule)
                assert len(g)==9
                print(track,arm,rule,'loaded',sum(r['mask'].bit_count() for r in g),
                     'live',sum(r['live'].bit_count() for r in g),
                     'full digest matches',sum(r['full_match'] for r in g),
                     'relearned',sum(r['identical'] for r in g),
                     'vs same rule portfolio',wtl(g,group('portfolio',rule)),
                     'vs same search MDL',wtl(g,group(arm,'mdl')),
                     'vs portfolio MDL',wtl(g,group('portfolio','mdl')),
                     'both bounds',sum(r['screen_ok'] for r in g))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
