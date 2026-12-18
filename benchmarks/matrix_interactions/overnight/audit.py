#!/usr/bin/env python3
"""Recompute aggregate.tsv and structural counts directly from the archived ZIP."""
import argparse,collections,csv,io,json,math,statistics,zipfile
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--zip',type=Path,default=Path(__file__).with_name('overnight_report.zip'))
p.add_argument('--out',type=Path,default=Path('audit'))
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(a.zip) as z:
    root='overnight_results/'
    def rows(path):
        return list(csv.DictReader(io.StringIO(z.read(root+path).decode()),delimiter='\t'))
    def js(path):return json.loads(z.read(root+path))
    table=rows('leaderboard.tsv')
    assert len(table)==128 and len({r['run'] for r in table})==128
    assert not any(v.lower() in ('nan','inf','-inf') for r in table for v in r.values())
    groups=collections.defaultdict(list)
    for r in table:groups[r['method']].append(r)
    result=[];structures=[];epochs=0
    for m,v in groups.items():
        mean=lambda k:statistics.mean(float(r[k]) for r in v)
        t=dict(method=m,datasets=len(v),excess_mse=mean('iid_excess_mse'),raw_mse=mean('iid_mse'),main_recovered=sum(int(r['main_recovered']) for r in v),pairs_recovered=sum(int(r['pair_recovered']) for r in v),null_main_rms=mean('null_main_rms'),null_pair_control_rms=mean('null_pair_rms'),best_seconds=mean('best_seconds'),best_fit_flops=mean('best_fit_flops'),total_fit_flops=mean('estimated_fit_flops'),mean_epochs=mean('epochs'),mean_best_epoch=mean('best_epoch'),n_full_mechanisms=sum(bool(r['first_40_3_flops']) for r in v),n_risk_below_01=sum(bool(r['first_risk_01_flops']) for r in v))
        if v[0]['status']=='partial':
            h=[rows(r['run']+'/history.tsv') for r in v]
            for run in h:
                epochs+=len(run)
                assert all(math.isfinite(float(x)) for r in run for x in r.values())
            t.update(last_train_mse=statistics.mean(float(p[-1]['train_mse']) for p in h),last_val_mse=statistics.mean(float(p[-1]['val_mse']) for p in h),best_val_mse=mean('best_val_mse'))
        else:
            for r in v:
                st=js(r['run']+'/structure.json');q=rows(r['run']+'/mechanisms.tsv')
                true_pairs={tuple(sorted([int(y['column_a']),int(y['column_b'])])) for y in q if y['kind']=='pair' and float(y['true_effect'])!=0}
                true_main={int(y['column_a']) for y in q if y['kind']=='main' and float(y['true_effect'])!=0}
                chosen={tuple(sorted(pair)) for pair in st['pairs']};bank=set(st['bank'])
                structures.append(dict(run=r['run'],method=m,condition=r['condition'],seed=r['seed'],selected_true_main=len(bank&true_main),selected_null_main=len(bank-true_main),selected_true_pair=len(chosen&true_pairs),selected_null_pair=len(chosen-true_pairs)))
        result.append(t)
    def write(name,data):
        with (a.out/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in data for k in row)),delimiter='\t')
            w.writeheader();w.writerows(data)
    write('aggregate.tsv',sorted(result,key=lambda t:t['excess_mse']))
    write('structural_counts.tsv',sorted(structures,key=lambda t:t['run']))
    print(len(table),'runs,',epochs,'logged epochs; finite histories and leaderboard')
