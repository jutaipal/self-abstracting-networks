"""Join the forecast with the additional readings. Phase summaries use mrad."""
import csv
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr
from scipy.stats import chi2
from design import read,save
from mask import runs


def table(path,rows):
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def errors(e,s,b):
    z = e/s
    return dict(mae=np.abs(e).mean(),bias=e.mean(),worst=max(abs(e)),residual=e,
                z=z,within_two=sum(abs(z)<=2),within_two_max_sd=sum(abs(e)<=2*b),
                normal_pit=ndtr(z),normal_mean_nll=np.mean(.5*z*z+np.log(s*np.sqrt(2*np.pi))))


def common_offset(r,s):
    # r_i +/- k*s_i intersect iff every pair overlaps.
    k = np.max(np.abs(r[:,None]-r)/(s[:,None]+s))
    a,b = max(r-2*s),min(r+2*s)
    return dict(min_multiple=k,lower_at_two=a,upper_at_two=b,possible_at_two=a<=b)


def permute(y,model):
    # Move complete phase triples together. Exact descriptive ranks, including identity.
    distances = []
    for idx in permutations(range(len(y))):
        d = y[list(idx)]-model
        mae = abs(d).mean(axis=0)
        excess = abs(d[:,0]-d[:,1:].mean(axis=1)).mean()
        distances.append(dict(order=idx,wide=mae[0],top=mae[1],bottom=mae[2],contrast=excess))
    ranks = {k:sum(t[k]<=distances[0][k]+1e-10 for t in distances)
             for k in ('wide','top','bottom','contrast')}
    return dict(as_good_or_better=ranks,total=len(distances),trials=distances)


def phase_test(src,out,f):
    t = runs(src/'Fig2.csv')
    x,idx,count = np.unique(t[:,0],return_inverse=True,return_counts=True)
    np.testing.assert_array_equal(x,f['position'])
    train = np.array(f['calibration'])
    test = ~train
    assert np.array_equal(count,[1,1,1,1,3,2]) and np.array_equal(train,x>0)
    c = np.array(f['coefficients'])
    v,s = 1000*t[:,2::2],1000*t[:,3::2]
    runs_y,runs_sd = v@c,np.linalg.norm(s*c,axis=1)
    np.testing.assert_allclose(runs_y,v[:,0]-v[:,1:].mean(axis=1),rtol=0,atol=1e-10)
    table(out/'phase_runs.csv',[dict(m=t[i,0],run=int(t[i,1]),contrast_mrad=y,
          rss_mrad=runs_sd[i],max_sd_mrad=s[i]@abs(c)) for i,y in enumerate(runs_y)])
    # Arithmetic within each height. No double-counting of the derived contrast.
    group = (np.arange(len(x))[:,None]==idx)/count[:,None]
    channels = group@v
    channel_sd = np.sqrt((group**2)@(s**2))
    y = group@runs_y
    sd = np.linalg.norm(channel_sd*c,axis=1)
    bound = group@(s@abs(c))
    y_iv = ((group@(v/s**2))/(group@(1/s**2)))@c
    y_run = (group@(runs_y/runs_sd**2))/(group@(1/runs_sd**2))
    calc = np.array(f['channel_rad'])*1000
    p = {k:1000*np.array(val) for k,val in f['contrast_rad'].items()}
    raw = p['nominal']
    np.testing.assert_allclose(raw,calc[:,0]-calc[:,1:].mean(axis=1),rtol=0,atol=1e-10)
    r = y-raw
    table(out/'positions.csv',[dict(m=a,role='calibration' if train[i] else 'test',
          runs=count[i],contrast_mrad=y[i],rss_mrad=sd[i],max_sd_mrad=bound[i],
          nominal_mrad=raw[i],offset_mrad=r[i],iv_channel_mrad=y_iv[i],iv_run_mrad=y_run[i],
          **{n+'_residual_mrad':channels[i,j]-calc[i,j]
             for j,n in enumerate(['wide','top','bottom'])}) for i,a in enumerate(x)])
    repeats = []
    for i in np.where(train)[0]:
        use = idx==i
        stat = np.sum(((runs_y[use]-y_run[i])/runs_sd[use])**2)
        repeats.append(dict(m=x[i],Q=stat,df=count[i]-1,p_if_independent=chi2.sf(stat,count[i]-1)))
    score = {k:errors((y-pred)[test],sd[test],bound[test]) for k,pred in p.items()}
    channel_score = {key:errors((channels-calc)[test,i],channel_sd[test,i],channel_sd[test,i])
                     for i,key in enumerate(['wide','top','bottom'])}
    robustness = {}
    for key,a in [('equal',y),('channel_iv',y_iv),('run_iv',y_run)]:
        offset = (a-raw)[train].mean()
        robustness[key] = dict(calibration=a[train],offset=offset,
                               test_mae=abs((a-raw)[test]-offset).mean())
    # Every possible choice of one replicate per calibration site.
    u,w = np.where(train)[0]
    pairs = [(a+b-raw[u]-raw[w])/2 for a in runs_y[idx==u] for b in runs_y[idx==w]]
    return dict(unit='mrad',scores=score,channels=channel_score,
        calibration_mae={k:abs((y-pred)[train]).mean() for k,pred in p.items()},
        repeats=repeats,aggregation=robustness,single_pair_offsets=pairs,
        single_pair_maes=[abs(r[test]-b).mean() for b in pairs],
        shared_offset_all=dict(rss=common_offset(r,sd),max_sd=common_offset(r,bound)),
        shared_offset_test=dict(rss=common_offset(r[test],sd[test]),
                                max_sd=common_offset(r[test],bound[test])),
        permutations=permute(channels[test],calc[test]))


def clock_test(src,f):
    ground = {}
    for row in read(src/'clocks.csv'):
        y,err = float(row['clock']),float(row['clock_sd'])
        if row['unit']=='alpha':
            orbit = dict(alpha=y,sd=err,z=y/err)
            continue
        d = f['clock'][row['id']]
        v = y*1e18/299792458**2
        np.testing.assert_allclose(d['pred_e18'],float(row['survey'])*1e18/299792458**2,rtol=1e-14)
        z = {str(k):(v-k*d['pred_e18'])/d['sigma_e18'] for k in (0,.99,1,1.01,2)}
        ground[row['id']] = dict(observed_e18=v,pred_e18=d['pred_e18'],z=z,
                                  within_two=[k for k in z if abs(z[k])<=2])
    assert set(ground)==set(f['clock']) and len(ground)==3
    return dict(ground=ground,orbit=orbit)


def neutron_test(src):
    row = read(src/'neutrons.csv')
    prior = Path(__file__).resolve().parents[1]
    ref = next(r for r in read(prior/'data/extra_targets.csv') if r['id']=='Lachaume16')
    g = float(ref['g_ref'])
    vals,errs = np.array([[float(r[k]) for r in row] for k in ('estimate','uncertainty')])
    use = np.array([r['condition']=='sine' for r in row])
    assert sum(use)==6 and all((r['unit']=='Hz')==(r['condition']=='spin') for r in row)
    v,s = vals[use],errs[use]
    mean = np.average(v,weights=s**-2)
    se = np.sum(s**-2)**-.5
    stat = np.sum(((v-mean)/s)**2)
    n = len(v)-1
    result = dict(weighted_mean=mean,formal_se=se,reference=g,z=(mean-g)/se,
                  published=[float(ref[k]) for k in ['value','error_minus']],
                  Q=stat,df=n,lower_tail_if_independent=chi2.cdf(stat,n),
                  leave_one_out=[np.average(np.delete(v,i),weights=np.delete(s,i)**-2)
                                 for i in range(len(v))],
                  z_by_id={r['id']:(a-g)/b for r,a,b in zip(row,vals,errs) if r['unit']=='m_s2'})
    spin = {r['id']:(v,s) for r,v,s in zip(row,vals,errs) if r['condition']=='spin'}
    delta,sd = spin['Up'][0]-spin['Down'][0],np.hypot(spin['Up'][1],spin['Down'][1])
    result['spin'] = dict(delta_Hz=delta,formal_sd_Hz=sd,z=delta/sd)
    return result


if __name__=='__main__':
    src,out = map(Path,sys.argv[1:])
    f = json.loads((out/'forecasts.json').read_text())
    save(out/'summary.json',dict(phase=phase_test(src,out,f),clocks=clock_test(src,f),
                                 neutrons=neutron_test(src)))
