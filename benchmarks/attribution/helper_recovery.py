"""Historical peeler test (test_audit_fix3) on new independent seeds and controls."""
import argparse, json
from pathlib import Path
from copy import deepcopy
from collections import Counter
import numpy as np
from scipy.stats import binomtest
from san.hasa.topology import ReversibleTopologicalPeeler

def trial(seed):
    rng=np.random.default_rng(seed)
    X=[rng.normal(size=(n,16)) for n in [240,160,160]]
    Y=[2*a[:,0]*a[:,1]+1.8*a[:,2]+rng.normal(scale=.3,size=len(a)) for a in X]
    null=[rng.permutation(y) for y in Y]
    p=ReversibleTopologicalPeeler(alpha=.05,audit_each_topology=False,gate='holm').fit(X[0])
    r=dict(seed=seed,initially_dormant=[int(x) for x in p.dormant_indices_])
    for label,y,pairs,j in [('independent',Y,True,2),('singletons',Y,False,2),
                            ('shuffled',null,True,2),('invalid_reuse',null,True,1)]:
        rep=deepcopy(p).recover_from_dormant(X[0],y[0],X[1],y[1],X[j],y[j],
                       retention_budget_B=8,confirm_alpha=.05,include_complementary_pairs=pairs)
        r[label]=dict(nominations=rep.n_candidates_proposed_to_confirm,
                      accepted=[[s.kind,list(map(int,s.indices))] for s in rep.recovered])
    return r

def summary(rows):
    counts=Counter()
    for r in rows:
        counts['all_three_dormant']+=int(set([0,1,2])<=set(r['initially_dormant']))
        for a in ['independent','singletons','shuffled','invalid_reuse']:
            u=r[a]['accepted']
            x=['dormant_pair_prod',[0,1]] in u
            y=['dormant_linear',[2]] in u
            counts[a+'_any']+=int(bool(u))
            counts[a+'_both']+=int(x and y)
            counts[a+'_pair']+=int(x)
            counts[a+'_single']+=int(y)
            counts[a+'_extra']+=int(len(u)>int(x)+int(y))
        delta=int(bool(r['invalid_reuse']['accepted']))-int(bool(r['shuffled']['accepted']))
        counts['reuse_only']+=int(delta==1)
        counts['independent_only']+=int(delta==-1)
    a,b=counts['reuse_only'],counts['independent_only']
    return dict(counts=dict(counts),replicates=len(rows),two_sided_p=binomtest(a,a+b).pvalue if a+b else 1,
                noise_interval=list(binomtest(counts['shuffled_any'],len(rows)).proportion_ci()))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--save',action='store_true')
    args=parser.parse_args()
    data=[trial(s) for s in range(912000,912200)]
    assert trial(912000)==data[0]
    out={'rows':data,'summary':summary(data)}
    print(out['summary'])
    path=Path(__file__).with_suffix('.json')
    if args.save:
        path.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')
    else:
        assert out==json.loads(path.read_text())
