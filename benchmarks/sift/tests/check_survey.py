"""Offline verification of the frozen panels, also suitable for a large local run."""
from pathlib import Path
import json
import sys
from zipfile import ZipFile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from inputs import dump,load,sha


def verify(root,cache=None):
    if not __debug__:
        raise ValueError('Use Python without -O for all checks')
    summary=load(root/'summary.json')
    panels=load(root/'scores.json')['panels']
    seen=set()
    counts={'series':0,'pairs':0,'fits':0,'decoded':0,'with_hints':0}
    if cache:
        from evaluate import unroll
    for entry in panels:
        num=entry['panel']
        assert num.isdigit() and entry['file']=='panels/'+num+'.zip'
        path=root/entry['file']
        assert sha(path.read_bytes())==entry['sha256']
        with ZipFile(path) as z:
            assert z.testzip() is None
            j=lambda p: json.loads(z.read(p))
            lock=j('seal.json')
            sources=j('evidence.json')['sources']
            for k,meta in sources.items():
                assert meta['fingerprint'] not in seen
                seen.add(meta['fingerprint'])
                counts['series']+=1
                if cache:
                    assert sha((cache/num/(k+'.full')).read_bytes())==meta['series_sha256']
            assert sha(z.read('evidence.json'))==lock['evidence']
            assert all(sha(z.read('prior/'+k))==v for k,v in lock['priors'].items())
            s=j('scores.json')
            assert sha(z.read('seal.json'))==s['seal']
            rows={(r['id'],r['arm'],r['h']):r for r in s['rows']}
            assert len(rows)==len(s['rows'])==len(sources)*2*len(j('config.json')['horizons'])
            for k,meta in sources.items():
                for h in j('config.json')['horizons']:
                    key=f'{k}-{h:03}'
                    plans=[]
                    for arm in ('off','on'):
                        f=arm+'/'+key
                        raw=z.read(f+'.json')
                        assert sha(raw)==lock['fits'][f]
                        fit=json.loads(raw)
                        assert sha(z.read(f+'.plan'))==fit['plan_hash']
                        plan=j(f+'.plan')
                        row=rows[k,arm,h]
                        assert plan['seed']==row['seed']==int(sha(key.encode())[:7],16)
                        assert plan['development']==meta['development']
                        assert all(sources[source]['family']!=meta['family'] for source in plan['origins'])
                        hints=plan.pop('hints')
                        assert hints==fit['fit']['hints']==row['prior']
                        if arm=='off':
                            assert not hints
                        else:
                            counts['with_hints']+=int(bool(hints))
                        plans.append((plan,fit['fit']['idx'],fit['field']['train'],
                                      fit['field']['calibration'],row['n']))
                        if cache:
                            residue=(cache/num/(f+'.residue')).read_bytes()
                            assert sha(residue)==row['residue_sha256']
                            assert sha(dump(unroll(residue)))==meta['series_sha256']
                            counts['decoded']+=1
                        counts['fits']+=1
                    assert plans[0]==plans[1]
                    counts['pairs']+=1
    assert counts['pairs']==summary['pairs'] and counts['series']==summary['sources']
    assert counts['with_hints']==summary['hints']
    with ZipFile(root/'review.zip') as z:
        assert z.testzip() is None
        assert json.loads(z.read('summary.json'))==summary
        assert json.loads(z.read('scores.json'))['panels']==panels
        if (root/'morning.zip').exists():
            with ZipFile(root/'morning.zip') as m:
                assert m.testzip() is None and all(m.read(n)==z.read(n) for n in z.namelist())
    return counts


if __name__=='__main__':
    where=Path(sys.argv[1])
    scratch=Path(sys.argv[2]) if len(sys.argv)>2 else None
    print(json.dumps(verify(where,scratch),sort_keys=True))
