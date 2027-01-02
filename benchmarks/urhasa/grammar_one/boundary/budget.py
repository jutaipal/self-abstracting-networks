"""One simultaneous command, with and without a group-held-out prior."""
import numpy as np
from fit import save
from exceptions.design import sample,prior
from .identify import OUT,earlier,read,pulse_space,origins
from .instrument import decode,pack,replay


def panel_values(cube,panels):
    # Count is computed from separate receiver outputs, never free.
    return np.array([cube[:,p['pulse'],[q for q in range(4) if p['read']>>q&1]].sum(1)
                     for p in panels])


def decide(codes,panels,weights):
    predicted=panel_values(pulse_space(codes),panels)
    a,b=zip(*[(codes.index(x),codes.index(y)) for y in codes for x in origins(codes,y)[1:]])
    a,b=np.array(a),np.array(b)
    covered=predicted[:,a]!=predicted[:,b]
    # Tie-break by fewer measured ports, then fewer simultaneous inputs.
    ordered=sorted(range(len(panels)),key=lambda k:(panels[k]['outputs'],panels[k]['inputs'],k))
    result={}
    for w in (2,3,4):
        for r in (1,2,3,4):
            menu=[j for j in ordered if panels[j]['inputs']<=w and panels[j]['outputs']<=r]
            for mode,p in [('off',np.ones(len(a))),('on',weights[a])]:
                gain=covered[menu]*p
                best=menu[int(gain.sum(1).round(14).argmax())]
                score=gain@np.eye(len(codes))[b]
                adaptive=[menu[j] if score[:,i].max()>0 else -1
                          for i,j in enumerate(score.round(14).argmax(0))]
                result[f'{w}_{r}_{mode}']=dict(fixed=[best]*len(codes),adaptive=adaptive)
    return predicted,result


def run():
    codes=earlier('model')['tables']
    panels=read('panels')['records']
    weights,model=prior(sample(),np.array(codes)[:,None]>>np.arange(20)&1)
    np.testing.assert_allclose(weights,earlier('deletions')['weights'],rtol=1e-13,atol=0)
    prediction,policies=decide(codes,panels,weights)
    save(OUT/'budget_plans.json',dict(codes=codes,policies=policies,prior=model))
    result={}
    with np.load(OUT/'integers.npz') as t:
        x,y=t['challenges'].T
        different=x!=y
        w=weights[np.searchsorted(codes,x[different])]
        for bank,r in read('fits').items():
            if bank=='88101':
                continue
            bits=decode(r,t[bank+'_raw'])
            for limit in (1,2,4):
                rows=replay(t['codes'],x,y,limit)
                actual=bits[rows,np.arange(16)]
                apparent=np.searchsorted(codes,pack(actual))
                observed=panel_values(actual,panels)
                outcomes={}
                for key,arms in policies.items():
                    for strategy,policy in arms.items():
                        action=np.array(policy)[apparent]
                        flag=(action>=0)&(observed[action,np.arange(len(x))]!=prediction[action,apparent])
                        assert not flag[~different].any()
                        a=flag[different]
                        costs=np.array([p['outputs'] for p in panels]+[0])[action]
                        outcomes[key+'_'+strategy]=dict(hits=int(a.sum()),false=int(flag[~different].sum()),
                            miss=int((~a).sum()),weighted=float(np.average(a,weights=w)),
                            inverse=float(np.average(a,weights=1/w)),readings=int(costs.sum()),
                            triggers=np.flatnonzero(flag).tolist())
                if limit in result:
                    assert result[limit]==outcomes
                else:
                    result[limit]=outcomes
    print(model)
    for k,v in result[1].items():
        print(k,v['hits'],round(v['weighted'],5),round(v['inverse'],5),v['readings'])
    save(OUT/'budget_check.json',result)


if __name__=='__main__':
    run()
