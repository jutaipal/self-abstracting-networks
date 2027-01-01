"""Verify raw responses in the two transfer cohorts and every stress intervention."""
from unittest import TestSuite,TextTestRunner
from unittest.mock import patch
from collections import Counter
from itertools import product
import numpy as np
from . import tests
from .one_probe import ask,observe
from .freeze import OUT
from evaluate import tup
import data


def verify():
    # The optional parent-specific stress comparison has its own provenance.
    # Scope only the downstream numerical replay to completed transfer cohorts.
    tests_to_run=[tests.Audit(n) for n in sorted(dir(tests.Audit))
                  if n.startswith('test_') and n!='test_direct_sensor_and_predictions']
    if not TextTestRunner(verbosity=2).run(TestSuite(tests_to_run)).wasSuccessful():
        raise SystemExit(1)
    cohorts=list(tests.groups())
    with patch.object(tests,'groups',return_value=iter(cohorts[:2])):
        tests.Audit('test_direct_sensor_and_predictions').debug()
    verified=Counter()
    for name,items in cohorts:
        guard=tests.load(name+'_guard')['worlds']
        for i,(s,abc) in enumerate(items):
            for w,rules in enumerate(data.laws(s)):
                d=guard[2*i+w]
                x,y,_,_ = data.past(s,w,abc)
                q=d['request']
                t=tup(q['term'])
                held=data.legal(rules,3)
                self_test={r[0] for r in held if all(type(c) is tuple for c in r[1:])}
                assert t in held and t[0] in self_test
                point=np.array([q['input']])
                value=int(data.evaluate(abc,t,point)[0])
                silent={0,*[int(data.evaluate(abc,a,point)[0]) for a in t[1:]]}
                assert q['free']==value and set(q['blocked'])==silent and value not in silent
                req=dict(q,other_parents=sorted(self_test-{t[0]}))
                assert observe(req,value)['parent_model']=='unresolved'
                for z in silent:
                    assert observe(req,z)['parent_model']=='dependent'
                # Exhaust the hidden permission bits for all eligible parents.
                for assignment in product((False,True),repeat=len(self_test)):
                    table=dict(zip(sorted(self_test),assignment))
                    answer=value if table[t[0]] else 0
                    action=observe(req,answer)
                    assert (action['global_model']=='free')==table[t[0]]
                    if action['parent_model']=='dependent':
                        assert not all(assignment)
                    verified['parent_cases']+=1
                if i==0 and w==0:
                    fit=ask(data.fit_inputs(s,abc),s,x,y,data.pools(s,w)[0])
                    assert fit['term']==t and fit['input']==q['input']
                    assert fit['other_parents']==req['other_parents']
                    verified['raw_to_request']+=1
                verified['questions']+=1
    print(dict(verified),'plus direct transfer checks on primary and replica')


if __name__=='__main__':
    verify()
