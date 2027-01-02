"""Fixed panels on integer sensors. Neither predictor takes the hidden origin."""
from collections import Counter
import numpy as np
from fit import save
from .identify import read,pulse_space,OUT,earlier
from .instrument import replay,decode,pack


def classify(panel,predicted,measured):
    selected=[i for i in range(4) if panel['read']>>i&1]
    m=panel['pulse']
    def summaries(bits):
        a=bits[:,m,selected]
        value=a@(1<<np.array(selected))
        count=np.sum(a,axis=1)
        out={'vector':value,'count':count}
        for name,v in [('bit',value),('count_bit',count)]:
            if panel[name] is not None:
                # Unconstrained, isolated patterns receive the same default
                # for observed and expected signals. Never skip such rows.
                out[name]=np.array([panel[name].get(str(z),0) for z in v])
        return out
    left,right=summaries(predicted),summaries(measured)
    return {k:left[k]!=right[k] for k in left}


def run():
    panels=read('panels')['records']
    main=next(r for r in panels if r['pulse']==7 and r['read']==11)
    single=next(r for r in panels if r['count_bit'] is not None)
    ordinary=earlier('model')['tables']
    predictions=pulse_space(ordinary)
    checks={}
    with np.load(OUT/'integers.npz') as t:
        codes=t['codes']
        assert codes.tolist()==ordinary
        x,y=t['challenges'].T
        changed=x!=y
        for seed,fit in read('fits').items():
            if seed=='88101':
                continue
            bits=decode(fit,t[seed+'_raw'])
            np.testing.assert_array_equal(bits,predictions)
            first=None
            for limit in (1,2,4):
                rows=replay(codes,x,y,limit)
                actual=bits[rows,np.arange(16)]
                home=pack(actual)
                assert np.array_equal(home,y)
                if first is None:
                    first=home
                assert np.array_equal(first,home)
                expected=predictions[np.searchsorted(codes,home)]
                scores=[]
                for rec in panels:
                    result=classify(rec,expected,actual)
                    scores.append({k:[int(f[changed].sum()),int(f[~changed].sum())]
                                   for k,f in result.items()})
                key=str(limit)
                summary=dict(scores=scores)
                for name,proposal in [('main',main),('single',single)]:
                    summary[name]={k:np.flatnonzero(v).tolist()
                                   for k,v in classify(proposal,expected,actual).items()}
                # In the union of admissible extensions, a detection requires
                # disagreement. No disagreement is still ambiguous if there is
                # an alternative with the same apparent state in the library.
                alternatives=np.array([any((z^int(a)).bit_count()==2 for z in ordinary)
                                       for a in home])
                mismatch=classify(main,expected,actual)['count']
                summary['safe']=dict(detected=int(mismatch.sum()),
                    abstain=int((~mismatch&alternatives).sum()),
                    clean=int((~mismatch&~alternatives).sum()))
                if key in checks:
                    assert checks[key]==summary
                else:
                    checks[key]=summary
                    print('persistence through width',key,'safe',summary['safe'],
                          'best detection by width',[max(v['count'][0]
                          for r,v in zip(panels,scores) if r['inputs']==n) for n in (2,3,4)])
    save(OUT/'live.json',checks)


if __name__=='__main__':
    run()
