"""Run the frozen five-arm protocol after RH-01, preserving the pre-fix record."""
import argparse, hashlib, json
from pathlib import Path
from collections import Counter
import helper_trials as h

OUTPUT=Path(__file__).with_suffix('.json')

def main(save):
    old=Path(h.__file__).with_suffix('.json').read_bytes()
    before=json.loads(old)
    keys=('task','seed','arm')
    index={tuple(r[k] for k in keys):r for r in before['rows']}
    rows=[]
    timing=[]
    changed=Counter()
    for task in h.TASKS:
        for seed in h.SEEDS:
            for r,seconds in h.block((task,seed)):
                a=r['arm']
                v=index[task,seed,a]
                assert r['perm']==v['perm']
                if v['pred_hash']!=r['pred_hash']:
                    changed[a]+=1
                if a!='helper':
                    assert r==v,(task,seed,a)
                for fit,cat,flags in r.get('events',[]):
                    assert ('F45' in flags)==(fit>=.70 and cat>.05)
                rows.append(r)
                timing.append([task,seed,a,seconds])
        for r,_ in h.block((task,h.SEEDS[0])):
            assert r in rows
        print('finished',task,flush=True)
    result=dict(summary=h.summarise(rows),rows=rows,seeds=h.SEEDS,round_cap=h.ROUNDS,candidate_cap=h.CAP,
                before_sha256=hashlib.sha256(old).hexdigest(),changed_predictions=dict(changed))
    if save:
        result['process_seconds']=timing
        OUTPUT.write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')
    else:
        saved=json.loads(OUTPUT.read_text())
        del saved['process_seconds']
        assert result==saved
    print(changed,result['summary']['flags'],result['summary']['f45_eligible'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--save',action='store_true')
    main(p.parse_args().save)
