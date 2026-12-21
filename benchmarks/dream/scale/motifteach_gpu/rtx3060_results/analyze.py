"""Extract aggregate RTX pilot results without exporting workstation paths or checkpoints."""
import argparse,csv,json,hashlib,zipfile
from pathlib import Path
from statistics import mean
p=argparse.ArgumentParser();p.add_argument('zip',type=Path);p.add_argument('--out',type=Path,default=Path(__file__).parent);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(a.zip) as z:
    def get(f):return z.read('pilot/'+f)
    def put(f,data): (a.out/f).write_bytes(data)
    m=json.loads(get('manifest.json'))
    for k in ('parent','out'):m.pop(k,None)
    m['archive_sha256']=hashlib.sha256(a.zip.read_bytes()).hexdigest()
    put('manifest.json',(json.dumps(m,indent=2)+'\n').encode())
    for f in ['scores.tsv','paired.tsv','subset_scores.tsv','best_epochs.tsv','training_complete.json','scoring_complete.json']:
        put(f,get(f))
    rows=list(csv.DictReader(get('scores.tsv').decode().splitlines(),delimiter='\t'))
    cal=json.loads(get('readout_calibration.json'))
    all_epochs=[];summary=[]
    for arm in ['warm']+m['arms'].split(','):
        for seed in m['seeds'].split(','):
            e=[json.loads(l) for l in get(f'seed_{seed}/{arm}/epochs.jsonl').splitlines()]
            all_epochs.extend(e)
            if arm=='warm':continue
            e=[v for v in e if v['epoch']>0]
            r=next(v for v in rows if v['seed']==seed and v['arm']==arm and v['method']=='raw')
            o=next(v for v in rows if v['seed']==seed and v['arm']==arm and v['method']=='omp')
            c=cal[f'{seed}:{arm}:omp']
            audit=[v.get('train_pool_gate_audit',{}).get(arm) for v in e]
            audit=[v for v in audit if v is not None]
            summary.append(dict(seed=seed,arm=arm,confirm_r2=r['confirm_r2'],design_weighted_r2=r['weighted_pearson'],snv_r2=r['snv_r2'],confirm_mse=r['confirm_mse'],mean_teach_hit_fraction=mean(v['hit_sequence_fraction'] for v in e),teacher_loss=mean(v['teacher_loss'] for v in e),total_hits=sum(v['hits'] for v in e),audit_actual=mean(v['actual'] for v in audit) if audit else '',audit_null=mean(v['null'] for v in audit) if audit else '',seconds=sum(v['seconds'] for v in e),omp_directions=c['detail']['selected'],omp_confirm_r2=o['confirm_r2'],omp_confirm_rms_cos=c['confirm_rms_cos']))
    put('epochs.jsonl',(''.join(json.dumps(v)+'\n' for v in all_epochs)).encode())
    with (a.out/'summary.tsv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]),delimiter='\t');w.writeheader();w.writerows(summary)
