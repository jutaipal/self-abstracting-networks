"""GAME JSON point evaluator; labels never sent to predictor."""
import argparse,csv,json,math,random,urllib.request,hashlib
from pathlib import Path
from datetime import datetime,timezone
from sklearn.metrics import roc_auc_score,average_precision_score

def evaluate(rows,url,task,batch=256,seed=68213):
    if not rows or len({r['id'] for r in rows})!=len(rows):
        raise ValueError('Empty data or duplicate IDs')
    order=list(rows); random.Random(seed).shuffle(order)
    scores={}; metadata=None; predictor=None
    for start in range(0,len(order),batch):
        chunk=order[start:start+batch]
        seq={r['id']:r['sequence'] for r in chunk}
        payload={'readout':'point','prediction_tasks':[task],'sequences':seq}
        req=urllib.request.Request(url.rstrip('/')+'/predict',json.dumps(payload).encode(),
            {'Content-Type':'application/json','Accept':'application/json'})
        with urllib.request.urlopen(req,timeout=600) as response:
            data=json.load(response)
        matches=[t for t in data['prediction_tasks'] if t['name']==task['name']]
        if len(matches)!=1: raise ValueError('Missing or ambiguous task')
        t=matches[0]; p=t['predictions']
        if set(p)!=set(seq): raise ValueError('Prediction IDs mismatch')
        meta={k:v for k,v in t.items() if k!='predictions'}
        if metadata is not None and (metadata!=meta or predictor!=data['predictor_name']):
            raise ValueError('Predictor metadata changed between batches')
        metadata=meta; predictor=data['predictor_name']
        for k,v in p.items():
            if not isinstance(v,list) or len(v)!=1 or not math.isfinite(float(v[0])):
                raise ValueError('Expected finite point prediction')
            scores[k]=float(v[0])
    return predictor,metadata,scores

def metrics(rows,scores):
    y=[int(r['label']) for r in rows]; p=[scores[r['id']] for r in rows]
    if set(y)!={0,1}: raise ValueError('Both classes required')
    return {'auroc':roc_auc_score(y,p),'auprc':average_precision_score(y,p),
            'positive_fraction':sum(y)/len(y)}

def main():
    a=argparse.ArgumentParser()
    a.add_argument('host'); a.add_argument('port',type=int); a.add_argument('output')
    a.add_argument('--data',required=True); a.add_argument('--cell-type',required=True)
    a.add_argument('--name',choices=['sahu_raw','sahu_feature_kept'],required=True)
    args=a.parse_args()
    path=Path(args.data); rows=list(csv.DictReader(path.open(),delimiter='\t'))
    task=dict(name='activity',type='expression',cell_type=args.cell_type,species='homo_sapiens')
    predictor,meta,scores=evaluate(rows,f'http://{args.host}:{args.port}',task)
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S.%f')
    run=out/(args.name+'_'+stamp); run.mkdir()
    (run/'predictions.json').write_text(json.dumps(dict(scores=scores,metadata=meta,predictor=predictor,
        data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),task=task),indent=2))
    with (run/f'correlation_summary_{args.name}.csv').open('w') as f:
        w=csv.writer(f); w.writerow(['evaluator_name','description','predictor_name','time_stamp','metric','value','prediction_task(s)_data'])
        for k,v in metrics(rows,scores).items():
            w.writerow([args.name,'binary sequence classification',predictor,stamp,k,v,json.dumps(meta)])
if __name__=='__main__': main()
