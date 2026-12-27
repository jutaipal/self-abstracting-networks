"""Reproduce prior baselines and exercise both rollback paths independently."""
from unittest.mock import patch
import numpy as np
import rollback as r
import plumber_replicate as prior
from rollback_summary import read


def forced(sign):
    def choose(y,old,new,w):
        x = np.full(len(old),sign,dtype=float)
        return x,x
    with patch.object(r,'decide',choose):
        rows,log = r.run((82101,'weak'))
    assert log and all(int(x[8])==int(sign>0) for x in log)
    lookup = {(row[1],row[2],row[3]):row[4:] for row in rows}
    for (t,m,p),v in lookup.items():
        if p in ('plain','weighted'):
            expected = (t,'none','none') if sign>0 else (t,m,'always')
            assert v==lookup[expected]


def replay(kind):
    rows,events = r.run((82101,kind),poison=True)
    for name,data in ((kind,rows),(kind+'_events',events)):
        expected = [list(row.values()) for row in read(name) if row['seed']=='82101']
        assert expected and expected==data,name
    if kind in ('weak','signal','null'):
        other = prior.run((82101,kind),poison=True)
        ref = {(str(t),a):vals for _,_,t,a,*vals in other}
        for _,t,m,p,*values in rows:
            if p in ('none','always') and t in ('316','1000'):
                key = 'prior' if p=='none' else 'prior_'+m
                np.testing.assert_allclose(np.array(values[:3],float),np.array(ref[t,key][:3],float),
                                           atol=1e-6,rtol=0)
                assert int(values[-1])==ref[t,key][-1]
    print('OK',kind)


if __name__=='__main__':
    forced(1)
    forced(-1)
    for k in r.KINDS:
        replay(k)
    print('Forced restore, forced keep, masked replay and previous baseline checks passed')
