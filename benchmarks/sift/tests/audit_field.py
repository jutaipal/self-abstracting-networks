"""Audit a SIFT three-way packet without a network or key. Optional cache for blinding test."""
import argparse
import json
import tempfile
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

BASE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BASE),str(BASE.parents[1])]
from check import check
from cycle import plans
from field import leaderboard
from inputs import dump,load,save,sha


def paired(rows):
    # Each source gets one vote. Report ties separately, including zero-weight blends.
    groups=sorted({r['id'] for r in rows})
    result={}
    for name in ('ordinary','loop','longer','prior','half','shrink','shuffle'):
        gains={}
        for k in groups:
            rmse=[r['field']['rmse'] for r in rows if r['id']==k]
            gains[k]=float(np.median([100*(1-v['red']/max(v[name],1e-12)) for v in rmse]))
        values=list(gains.values())
        result[name]=dict(per_source=gains,median_gain_pct=float(np.median(values)),
            wins=sum(v>0 for v in values),ties=values.count(0),losses=sum(v<0 for v in values))
    return result


def audit(path,cache):
    check(path)
    with zipfile.ZipFile(path) as z:
        j=lambda s:json.loads(z.read(s))
        cfg=j('config.json')
        rows=j('scores.json')['rows']
        board=leaderboard(rows)
        assert board==j('three_way.json')
        needle={}
        if cache is not None:
            # Sever the prior channel completely and rebuild the plans from the same data.
            with tempfile.TemporaryDirectory() as d, patch('cycle.query',return_value={'items':[]}):
                alt=Path(d)
                save(alt/'config.json',cfg)
                jobs=plans(alt,cache,j('evidence.json')['sources'],cfg['horizons'],True)
                for arm in ('off','on'):
                    same=0
                    for t in jobs:
                        if t['arm']!=arm:
                            continue
                        key=arm+'/'+t['key']+'.plan'
                        same+=int((alt/key).read_bytes()==z.read(key))
                    needle[arm]=same
                assert needle['off']==board['off']['tasks']
        return dict(packet_sha256=sha(path.read_bytes()),scores_sha256=sha(z.read('scores.json')),
            unchanged_plans_without_titles=needle,leaderboard=board,
            red_vs_control_by_source={a:paired([r for r in rows if r['arm']==a]) for a in ('off','on')})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('packet',type=Path)
    p.add_argument('--cache',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    result=audit(args.packet,args.cache)
    if args.output:
        save(args.output,(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n').encode())
    print('Leaderboard reproduced. Unchanged plans with all titles removed',
          result['unchanged_plans_without_titles'])
