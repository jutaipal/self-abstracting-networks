"""Expose measured variables only. Never evaluate stored MATLAB fits or scripts."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.io.matlab._mio5 import MatFile5Reader
from io import BytesIO
from inputs import save

def splines(d):
    # MATLAB v5 serialises its object table as an unnamed nested MAT stream.
    # Only the measured angular interpolant knots are used, never slopes.
    a=d['__function_workspace__'].tobytes()
    stream=BytesIO(b'MATLAB 5.0 MAT-file'.ljust(124,b' ')+a[:4]+a[8:])
    rd=MatFile5Reader(stream,squeeze_me=True,struct_as_record=False)
    rd.initialize_read();rd.read_file_header()
    head,_=rd.read_var_header()
    objs=rd.read_var_array(head).MCOS[0][3]
    return [z for z in objs if hasattr(z,'breaks')]
def magnetic(dat,out):
    records=[];skips=[];raw={};knots=set()
    for p in sorted((dat/'controller_fit_data').glob('combined*/*.mat')):
        d=loadmat(p,simplify_cells=True);ss=splines(d)
        axis=p.stem.split('_')[-1].lower()
        source='light' if 'opto' in str(p.parent.name) else 'chronic'
        rows=d['controller_fit_struct_all']
        assert len(rows)==len(ss)
        for i,r in enumerate(rows):
            key=f"{source}_{int(r['ExprNum'])}_{int(r['MovNum'])}"
            a=r['c_'+axis][0]
            assert a[2]==b'cfit' and a[3][-2]==i+1
            s=ss[i]
            # The zero-order coefficient is the angular sample at each left knot.
            t0,end=r['pulseTiming']
            assert abs(end-t0-.007)<1e-10
            t=np.round((s.breaks[:-1]-t0)*1000,8);b=s.coefs[:,-1]
            assert s.order==4 and len(t)==len(b) and np.isfinite(b).all()
            signature=hashlib.sha256(b.tobytes()).hexdigest()
            assert signature not in knots
            knots.add(signature)
            pitch=axis=='pitch'
            w=r['deltaPhiFront' if pitch else 'phiAmpDiff']
            wt=np.round(1000*(r['fwdFlipTimes' if pitch else 'phiAmpTimes']-t0),7)
            assert len(w)==len(wt) and np.isfinite(w).all()
            # Pitch uses measured front reversals. Roll amplitudes are timestamped
            # at a midpoint. Delay availability by 3 ms for the completed stroke.
            avail=wt+(0 if pitch else 3.)
            if np.any(np.diff(wt)<=0) or avail[0]>0:
                skips.append([key,axis,'nonmonotonic' if np.any(np.diff(wt)<=0) else 'no initial stroke'])
                continue
            grid=np.arange(0,25,4)
            it=np.searchsorted(t,grid,side='right')-1
            iw=np.searchsorted(avail,grid,side='right')-1
            assert min(iw)>=0 and t[-1]>=24 and np.max(grid-t[it])<.126 and np.min(grid-avail[iw])>=0
            angle=b[it]-b[it[0]]
            # No inference from the genotype labels. They are metadata for checks.
            driver=r['driver'];effector=r['effector']
            arm='control' if driver in ('w1118','SS01062') or effector=='w1118' else ('b2' if driver=='b2-gal4' else 'b1')
            date=r['rootPath'].replace(chr(92),'/').strip('/').split('/')[-1].split('_')[-1]
            row=dict(id=key,axis=axis,session=source+'_'+date,source=source,arm=arm,driver=driver,
                     group=source+'_'+str(int(r['ExprNum'])),direction=int(r['pertType']))
            for j in range(len(grid)):
                row['a'+str(j)]=angle[j];row['w'+str(j)]=w[iw[j]]
            records.append(row)
            raw[key+'_'+axis+'_angle']=np.column_stack([t,b])
            raw[key+'_'+axis+'_wing']=np.column_stack([wt,w])
    frame=pd.DataFrame(records)
    assert not frame.duplicated(['id','axis']).any()
    print(frame.groupby(['source','axis']).agg({'id':'size','session':'nunique'}),skips)
    frame.to_csv(out/'magnetic.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    save(out/'excluded.json',skips)
    return frame
def motor(dat,out):
    rec=[];counts={};checks={}
    for p in sorted((dat/'opto_data').glob('*/*/*accelStruct.mat')):
        a=loadmat(p,simplify_cells=True)['avgBodyAccelStruct']
        b=loadmat(next(p.parent.glob('*wingKinPhase*')),simplify_cells=True)['wingKinPhaseGrandMeanStruct']
        ka=list(zip(a['exprNumMat'],a['movNumMat']));kb=list(zip(b['ExprNum'],b['MovNum']))
        assert len(ka)==len(set(ka)) and len(kb)==len(set(kb))
        lookup={k:j for j,k in enumerate(kb)}
        source=p.parent.parent.name.split('_')[0];driver=p.parent.name
        t=a['t'];tidx=[np.argmin(abs(t-v)) for v in [0,.03]]
        np.testing.assert_allclose(t[tidx],[0,.03],atol=1e-9)
        # CONN-R03. Integrate the measured world-frame velocity in m/s over seconds.
        # Use archived position only as an independent check, never as a metric scale.
        window=slice(tidx[0],tidx[1]+1)
        tv=t[window];vel=a['linearVelMat'][:,window,:]
        assert np.all(np.diff(tv)>0) and np.isfinite(vel).all()
        disp=np.trapezoid(vel,tv,axis=1)
        manual=np.einsum('j,ijk->ik',np.diff(tv),.5*(vel[:,1:]+vel[:,:-1]))
        np.testing.assert_allclose(disp,manual,atol=1e-14,rtol=0)
        old=a['linearPosMat'][:,tidx[1]]-a['linearPosMat'][:,tidx[0]]
        gain=(disp*old).sum(0)/(disp**2).sum(0)
        corr=np.diag(np.corrcoef(disp.T,old.T)[:3,3:])
        assert (corr>.999).all() and np.all((gain>19000)&(gain<21000))
        checks[source+'_'+driver]=dict(n=len(disp),native_per_m=gain,corr=corr,
            manual_max_mm=1000*np.max(abs(manual-disp)),median_abs_mm=np.median(abs(1000*disp),0))
        before=len(rec)
        for i,k in enumerate(ka):
            if k not in lookup:continue
            j=lookup[k]
            ang=a['anglePosMat'][i,tidx,:][:,[1,0,2]]
            delta=np.degrees(np.angle(np.exp(1j*(ang[1]-ang[0]))))
            y=np.r_[1000*disp[i],delta]
            pre=np.r_[a['linearVelMat'][i,tidx[0]],a['angleVelMat'][i,tidx[0],[1,0,2]]]
            # Bilateral phase profiles, summarised in 4 disjoint phase bins per
            # angle. Their acquisition overlaps the outcome interval.
            def wing(tag):
                return np.r_[np.hstack([b[name+'_'+tag+'_data'][j].reshape(4,25).mean(1)
                          for name in ['Phi','Theta','Eta']]),b['period_'+tag+'_data'][j]]
            vals=np.r_[pre,wing('prestim'),wing('stim'),y]
            if not np.isfinite(vals).all():continue
            row=dict(id=f'{source}_{driver}_{k[0]}_{k[1]}',source=source,driver=driver,session=source+'_'+str(k[0]))
            row.update({'v'+str(j):z for j,z in enumerate(vals)})
            rec.append(row)
        counts[source+'_'+driver]=[len(ka),len(kb),len(set(ka)&set(kb)),len(rec)-before]
    df=pd.DataFrame(rec);assert df.id.is_unique
    print('motor',len(df),df.session.nunique(),counts)
    df.to_csv(out/'motor.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    save(out/'joins.json',counts)
    save(out/'translation_checks.json',checks)
def vision(dat,out):
    rec=[];flies=set()
    fields=['left_amp','right_amp','x_pos','y_pos','wb_freq','b1','b2','b3','i1','iii1','iii3','hg1','hg2','hg3','hg4','iii24']
    for p in sorted((dat/'muscle_imaging/normalized_data').glob('fixation_initiation*mat')):
        v=loadmat(p,simplify_cells=True)['datamatStruct_out']
        assert not (set(v['flyNum'])&flies)
        flies.update(v['flyNum'])
        cond=p.stem.split('_')[-2]
        for j,fly in enumerate(v['flyNum']):
            frame={k:v[k][j] for k in fields}
            frame.update(fly=fly,condition=cond,trial=j,t=v['time'][j])
            rec.append(pd.DataFrame(frame))
    df=pd.concat(rec,ignore_index=True)
    assert not df.isna().any().any()
    print('vision',len(rec),len(flies),np.median(np.diff(df.t)))
    df.to_csv(out/'visual.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
if __name__=='__main__':
    dat=Path(sys.argv[1])/'dat';out=Path(sys.argv[2]);out.mkdir(exist_ok=True)
    magnetic(dat,out);motor(dat,out);vision(dat,out)
