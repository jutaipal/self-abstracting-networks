import numpy as np

def regression(pred,y,clean):
    mse=lambda x: float(np.mean(x.astype(float)**2))
    return dict(mse=mse(pred-y),clean_mse=mse(pred-clean),
        r2=1-mse(pred-y)/(mse(y-y.mean(0))+1e-12),
        clean_r2=1-mse(pred-clean)/(mse(clean-clean.mean(0))+1e-12))

def recovery(panel,truth,estimate):
    # Conditional average response, one vector per motif. No truth enters fitting.
    strength=np.linalg.norm(estimate,axis=1)
    effect=np.linalg.norm(truth,axis=1)
    error=np.sum((truth-estimate)**2,axis=1)
    kind=panel.kind
    inactive=np.flatnonzero(kind==0)
    screen=inactive[::2]
    hold=inactive[1::2]
    good=(error<.5*effect**2)&(effect>1e-6)
    def mean(x):return float(np.mean(x))
    def group(x):
        s=np.zeros_like(x)
        count=np.zeros(len(x))
        np.add.at(s,panel.family,x)
        np.add.at(count,panel.family,1)
        return s[count>0]/count[count>0,None]
    ft,fp=group(truth),group(estimate)
    real=(ft**2).sum(1)>1e-8
    result=dict(strong=int(good[kind==2].sum()),weak=int(good[kind==1].sum()),
        weak_low=int(good[(kind==1)&(panel.rate<1/len(kind))].sum()),
        weak_low_total=int(((kind==1)&(panel.rate<1/len(kind))).sum()),
        private=int(good[panel.roles=='private'].sum()),
        private_total=int((panel.roles=='private').sum()),
        family_recovered=int((((ft-fp)**2).sum(1)<.5*(ft**2).sum(1))[real].sum()),
        family_active=int(real.sum()),family_mse=mean((ft-fp)**2),
        inactive_power=mean(estimate[hold]**2),inactive_error=mean((estimate[hold]-truth[hold])**2),
        intervention_mse=mean((truth-estimate)**2),tail_error=mean(error[kind==1]))
    # Secondary matched prediction-power cap. Only shrink, never inflate a fit.
    # Use calibration decoys only and report actual power on different IDs.
    for tag,rms in [('10',.10),('30',.30),('50',.50)]:
        scale=min(1.,rms/np.sqrt(mean(estimate[screen]**2)+1e-12))
        adjusted=estimate*scale
        accurate=(np.sum((truth-adjusted)**2,axis=1)<.5*effect**2)&(effect>1e-6)
        result['capped_weak'+tag]=int((accurate&(kind==1)).sum())
        result['capped_power'+tag]=mean(adjusted[hold]**2)
    for q in [90,95,99]:
        level=float(np.percentile(strength[screen],q))
        passed=strength>level
        result.update({f'cut{q}':level,f'held_false{q}':mean(passed[hold]),
                       f'weak{q}':int((good&passed&(kind==1)).sum())})
    return result

def orthogonality(feat,b):
    z=feat.astype(float)-feat.mean(0)
    a=z.T@z/len(z)
    def off(m):
        return float(np.linalg.norm(m-np.diag(m.diagonal()))/(np.linalg.norm(m)+1e-12))
    return dict(activation_overlap=off(a),contribution_overlap=off(a*(b@b.T)))
