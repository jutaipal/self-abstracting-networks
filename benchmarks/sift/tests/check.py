"""Offline checks for resource guardrails, the injector, codec and corpus."""
import json
from pathlib import Path
import sys
from unittest.mock import patch
import zipfile

BASE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BASE),str(BASE.parents[1])]
from inputs import sha,load
from learn import exercise
from evaluate import pack,unroll
from watch import health,M


def check(root):
    control=exercise()
    assert control['planted']['accepted'] and not control['permuted']['accepted']
    row=dict(values=[5,7,-4,3,8,11,13,4,4,12],missing=[8],scale=100)
    m=dict(lags=[1,2],pairs=[[0,1]],coef=[.3,-.07,.05],intercept=1.25)
    assert unroll(pack(row,m,2))==row
    with patch('watch.memory',return_value=(8000*M,200*M)):
        assert health(BASE,BASE)[1]=='pressure'
    with patch('watch.size',return_value=400*M):
        assert health(BASE,BASE)[1]=='quota'
    with patch('watch.shutil.disk_usage') as usage:
        usage.return_value.free=512*M
        assert health(BASE,BASE)[1]=='pressure'
    with zipfile.ZipFile(root) as z:
        assert z.testzip() is None
        j=lambda name:json.loads(z.read(name))
        s=j('seal.json')
        assert sha(z.read('evidence.json'))==s['evidence']
        assert sha(z.read('seal.json'))==j('scores.json')['seal']
        for f,h in s['priors'].items():
            assert sha(z.read('prior/'+f))==h
        keys=set()
        for key,h in s['fits'].items():
            assert sha(z.read(key+'.json'))==h
            m=j(key+'.json')
            plan=j(key+'.plan')
            assert m['plan_hash']==sha(z.read(key+'.plan'))
            assert plan['id'] not in plan['origins']
            if key.startswith('off/'):
                assert plan['hints']==[]
                peer=j('on/'+key[4:]+'.plan')
                assert all(plan[k]==peer[k] for k in plan if k!='hints')
            keys.add((plan['id'],plan['h'],key.split('/')[0]))
        rows=j('scores.json')['rows']
        assert len(rows)==len(keys)
        assert keys=={(r['id'],r['h'],r['arm']) for r in rows}
        print('Checked',len(rows),'fits. Archive, control, plan parity, masks and guardrails passed.')


if __name__=='__main__':
    check(Path(sys.argv[1]) if len(sys.argv)>1 else BASE/'pilot'/'review.zip')
