"""Recompute paired contrasts and inspect selectors without training or executing the ZIP."""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT/'matrix_results.zip'
CORE = ('nested','independent','interaction','mixed')
RULES = CORE+('overlap','context')
KEY = ['seed','rule','scale']
SCORES = ['mse','rare','common','effect','gain','sign','valid']
TESTS = [('ind_pair','rot_pair'),('plain','agree'),('agree','agree_back'),('label_blend','hybrid')]
BANDS = ['bands_'+str(i) for i in range(2,9)]


def output(frame, name):
    frame.to_csv(ROOT/(name+'.tsv'),sep='\t',index=False,float_format='%.12g')


def read(z,stage,first,n):
    meta=json.loads(z.read(stage+'/manifest.json'))
    assert meta['stage']==stage and meta['first_seed']==first and meta['panel_count']==n
    assert meta['script_sha256']==sha256(z.read('matrix_run.py')).hexdigest()
    assert meta['arms']==49 and meta['device']=='cuda' and list(map(tuple,meta['tests']))==TESTS
    rules=RULES if stage=='confirm' else CORE
    grid=pd.MultiIndex.from_product([range(first,first+n),rules,[.45,1.]],names=KEY)
    def table(name):
        return pd.read_csv(z.open(stage+'/'+name+'.tsv'),sep='\t',float_precision='round_trip')
    d=table('diagnostics').set_index(KEY,verify_integrity=True)
    a=table('scores').set_index(KEY+['arm'],verify_integrity=True)
    assert len(d)==len(grid) and len(a)==len(grid)*49 and list(a)==SCORES
    d=d.loc[grid]
    assert np.isfinite(d.values).all() and d.init_gap.max()<.001
    wide=a.unstack().loc[grid]
    assert len(wide.columns)==49*7 and np.isfinite(wide.values).all()
    np.testing.assert_allclose(wide.mse,(wide.rare+15*wide.common)/16,atol=3e-6)
    assert (wide.effect >= (1-wide.gain)**2-2e-6).all().all()
    assert (((wide.sign>=0)&(wide.sign<=1))).all().all()
    arms={name:wide.xs(name,axis=1,level=1) for name in wide.mse.columns}
    def choose(keys,name,allowed=None,ix=None):
        costs=wide.valid[keys].to_numpy(copy=True)
        if allowed is not None:
            costs[:, -len(BANDS):][~allowed]=np.inf
        idx=costs.argmin(1)
        if ix:
            # GPU selection and reporting reduce differently shaped float32 buffers.
            # Audit within two float32 spacings and use the actual recorded picks.
            recorded=d[ix].to_numpy(dtype=int)
            np.testing.assert_array_equal(recorded,d[ix])
            minimum=costs.min(axis=1)
            excess=costs[np.arange(len(grid)),recorded]-minimum
            if np.any(recorded!=idx):
                print(stage,name,'different argmin',sum(recorded!=idx),'max excess',excess.max())
            assert (excess<=2*np.spacing(minimum.astype(np.float32))).all()
            idx=recorded
        values=np.stack([arms[k].values for k in keys],1)[np.arange(len(grid)),idx]
        if name in arms:
            np.testing.assert_array_equal(arms[name].values,values)
        else:
            arms[name]=pd.DataFrame(values,index=grid,columns=SCORES)
        d[name+'_pick']=np.take(keys,idx)
    gap=d[['gap_'+str(i) for i in range(2,9)]].to_numpy()
    for name,field,ix in [('menu','menu','menu'),('expanded','expanded','expanded'),
                          ('linear_menu','linear_menu','linear'),('band_menu','band_and_checked','band'),
                          ('checked_menu','band_and_checked','checked')]:
        choose(meta[field],name,gap<.1 if name=='checked_menu' else None,ix+'_index')
    # Exploratory re-scoring after inspection. A candidate has to win validation.
    choose(['label']+BANDS,'compact')
    # Falsification: trust tightly spaced levels alone without asking which values they predict.
    ix=np.where(gap.min(1)<.1,gap.argmin(1)+1,0)
    options=['label']+BANDS
    d['shape_only_pick']=np.take(options,ix)
    arms['shape_only']=pd.DataFrame(np.stack([arms[k].values for k in options],1)[np.arange(len(grid)),ix],
                                   index=grid,columns=SCORES)
    print(stage, len(grid),'cells, seconds',d.seconds.sum(),'max initial gap',d.init_gap.max())
    if n==1:
        return
    groups={'core':grid.get_level_values('rule').isin(CORE)}
    if stage=='confirm':
        groups['transfer']=~groups['core']
    for r in rules:
        for scale in (.45,1.):
            groups[r+'_'+str(scale)]=(grid.get_level_values('rule')==r)&(grid.get_level_values('scale')==scale)
    means=[]
    grouped={}
    for group,mask in groups.items():
        grouped[group]={}
        for name,frame in arms.items():
            a=frame.values[mask].reshape(n,-1,len(SCORES)).mean(1)
            grouped[group][name]=a
            means.append(dict(group=group,arm=name,**dict(zip(SCORES,a.mean(0)))))
    means=pd.DataFrame(means).set_index(['group','arm'])
    saved=table('means').set_index(['group','arm'])
    np.testing.assert_allclose(means.loc[saved.index,SCORES],saved[SCORES],atol=1e-12)
    output(means.reset_index(),stage+'_means')
    output(d.reset_index()[KEY+['gap_2','gap_4','linear_menu_pick','band_menu_pick','checked_menu_pick',
                                 'compact_pick','shape_only_pick']],stage+'_choices')
    draws=np.random.default_rng(4443).integers(n,size=(20000,n))
    primary=table('primary').set_index(['reference','candidate'])
    assert list(primary.index)==TESTS
    rows=[]
    extra=[('joint','agree'),('agree','label'),('late','agree'),('agree','hybrid'),
           ('plain','label'),('plain','band_menu'),('menu','expanded'),('linear_menu','band_menu'),
           ('band_menu','checked_menu'),('band_menu','compact'),('label','compact'),('label','shape_only')]
    for group,data in grouped.items():
        for ref,alt in TESTS+extra:
            diff=data[ref]-data[alt]
            plan=group=='core' and (ref,alt) in TESTS
            row=dict(group=group,reference=ref,candidate=alt,seeds=n,wins=(diff[:,0]>0).sum(),
                     losses=(diff[:,0]<0).sum(),planned=plan,exact_p='',exact_holm='',passes='')
            for j,key in enumerate(SCORES):
                values=diff[:,j]
                row[key+'_reduction']=values.mean()
                if plan or (key in ('mse','rare','effect') and group in ('core','transfer','interaction_1.0')):
                    boot=values[draws].mean(1)
                    lo,hi=np.quantile(boot,[.025,.975])
                    row[key+'_lo'],row[key+'_hi']=lo,hi
                    if key=='effect':
                        row['worsening_upper']=-np.quantile(boot,.0125)
            if plan:
                # For this archive all paired differences have the same strict sign.
                # Exactly two sign assignments attain the absolute observed sum.
                assert max(row['wins'],row['losses'])==n
                row['exact_p']=2.**(1-n)
                row['exact_holm']=len(TESTS)*row['exact_p']  # identical p values
                result=primary.loc[(ref,alt)]
                for col in ('wins','losses','mse_reduction','rare_reduction','effect_reduction',
                            'mse_lo','mse_hi','rare_lo','rare_hi','effect_lo','effect_hi'):
                    np.testing.assert_allclose(row[col],result[col],atol=1e-12)
                np.testing.assert_allclose(row['worsening_upper'],result.effect_worsening_upper,atol=1e-12)
                if stage=='confirm':
                    row['passes']=row['mse_reduction']>0 and row['exact_holm']<.05 and row['worsening_upper']<.05
                    assert row['passes']==result.confirmed
            rows.append(row)
    output(pd.DataFrame(rows),stage+'_contrasts')


def main():
    assert sha256(ARCHIVE.read_bytes()).hexdigest()=='d217dd969553ecacff576d09d8aaa08a15e1e03e518770aa914ec1c90aa8c308'
    with ZipFile(ARCHIVE) as z:
        assert z.testzip() is None and z.read('matrix_run.py')==(ROOT.parent/'matrix_run.py').read_bytes()
        for args in [('smoke',20101,1),('discover',22101,24),('confirm',23101,80)]:
            read(z,*args)


if __name__=='__main__':
    main()
