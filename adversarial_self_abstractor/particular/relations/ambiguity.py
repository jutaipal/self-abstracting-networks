"""Exact finite enumeration over abstract offset candidates. No sampling."""
import csv
from itertools import product
import numpy as np

Q = 4
SLOTS = 4


def evaluate(k, true_weights, working_weights, out):
    # One independent uniform residue for every slot and candidate under Q0.
    candidates = np.array(list(product(range(k),repeat=SLOTS)))
    for w in (true_weights,working_weights):
        assert len(w)==k and sum(w)==1 and min(w)>0
    data = np.indices([Q]*(SLOTS*k),dtype=np.int16).reshape(SLOTS,k,-1)
    values = data[np.arange(SLOTS)[:,None],candidates.T,:]
    matches = ((values[0]+values[3]-values[1]-values[2]) % Q)==0
    del values
    n = matches.shape[1]
    assert np.all(matches.sum(axis=1)==n//Q)
    pair_counts = matches.astype(np.int32) @ matches.T.astype(np.int32)
    assert np.all(pair_counts[~np.eye(len(candidates),dtype=bool)]==n//Q**2)

    def contributions(weights):
        return Q*np.prod(np.array(weights)[candidates],axis=1)[:,None]*matches

    joint = contributions(true_weights)
    true = joint.sum(axis=0)
    assert true.mean()==1
    working = contributions(working_weights)
    model = working.sum(axis=0)
    chi2 = np.mean((true-1)**2)
    assert chi2 == (Q-1)*np.dot(true_weights,true_weights)**SLOTS
    support = true>0
    kl = np.mean(true[support]*np.log2(true[support])) * support.mean()
    assert kl<=np.log2(1+chi2)+1e-12
    gain = np.sum(true[support]*np.log2(model[support]))/n
    assert gain<=kl+1e-12
    # A decoder returning a max-posterior path. On false supports a choice is immaterial.
    chosen = working.argmax(axis=0)
    correct_id = joint[chosen,np.arange(n)].mean()
    accuracy_limit = .5+.25*np.mean(abs(true-1))
    methods = {'one': matches[int(np.argmax(np.prod(np.array(working_weights)[candidates],axis=1)))],
               'any': matches.any(axis=0), 'mixture': model>1}
    for name,positive in methods.items():
        fpr = positive.mean()
        tpr = (positive*true).mean()
        acc = .5*(1+tpr-fpr)
        assert acc<=accuracy_limit
        if name=='mixture' and true_weights==working_weights:
            assert acc==accuracy_limit
        out.writerow([k,true_weights[0],working_weights[0],name,n,round(fpr,9),
                      round(tpr,9),round(acc,9),round(accuracy_limit,9),
                      round(chi2,9),round(kl,9),round(gain,9) if name=='mixture' else '',
                      round(correct_id,9) if name=='mixture' else ''])


if __name__ == '__main__':
    with open('ambiguity.csv','w',newline='') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow('K true_first assumed_first decision space fpr tpr accuracy optimum chi2 kl_bits forecast_gain_bits path_success'.split())
        for truth, assumption in [([1],[1]),([.5,.5],[.5,.5]),([.75,.25],[.75,.25]),
                                  ([.75,.25],[.5,.5]),([.75,.25],[.25,.75])]:
            evaluate(len(truth),truth,assumption,out)
