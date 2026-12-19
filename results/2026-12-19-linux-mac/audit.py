"""Audit CPT001 Linux and PT005 Mac ZIPs separately. No uploaded code is run."""
import hashlib
import json
import sys
import zipfile
import numpy as np
import pandas as pd
from scipy.stats import t

def paired(rows,run,case,scope,wide,method,base):
    for metric,table in wide.items():
        p=table[[method,base]].dropna()
        if len(p)<2: continue
        d=p[method]-p[base]
        ci=t.ppf(.975,len(d)-1)*d.sem()
        rows.append(dict(run=run,case=case,scope=scope,method=method,baseline=base,
                         metric=metric,seeds=len(d),mean=p[method].mean(),
                         reference=p[base].mean(),delta=d.mean(),lo=d.mean()-ci,
                         hi=d.mean()+ci,lower=(d<0).sum(),higher=(d>0).sum()))

def save(df,filename):
    df.to_csv(filename,sep='\t',index=False,float_format='%.10g')

def linux(file,rows):
    with zipfile.ZipFile(file) as z:
        assert z.testzip() is None
        prefix='night_results/'
        m=json.loads(z.read(prefix+'manifest.json'))
        assert m['benchmark_sha256']=='fedf1730817c1be3262670c882902072a7f3de3baed9882dc640b44bafff686a'
        assert m['runner_sha256']=='84599c716ee7b80b87433b1a16fe0f11ac521d935a39c5333dfca85e8a2a4553'
        a=pd.read_csv(z.open(prefix+'runs.tsv'),sep='\t')
        assert len(a)==24800 and a.status.eq('complete').all()
        assert set(a.condition)=={'shared','mixed','unrelated'}
        assert set(a.n_train)=={350,900} and set(a.noise)=={1.5,2.5}
        assert set(a.seed)==set(range(68301,68401))
        assert not a.duplicated(['seed','condition','n_train','noise','method']).any()
        assert np.isfinite(a.iid_excess).all()
        all_methods=set(a.method)
        assert len(all_methods)==21
        assert a.block.nunique()==1200
        for block,g in a.groupby('block'):
            assert set(g.method)==all_methods-({'structure_oracle'} if g.condition.iloc[0]=='unrelated' else set())
        neural=a[a.total_epochs.notna()]
        assert len(neural)==6000 and neural.total_epochs.eq(350).all()
        assert set(z.namelist()) >= {prefix+f'histories/{r.block}_{r.method}.tsv' for r in neural.itertuples()}
        print('Linux',len(a),a.block.nunique(),len(neural),'neural fits',m['actual_device'])
    a['epoch_zero']=a.best_epoch.eq(0).where(a.best_epoch.notna()).astype(float)
    a['last_epoch']=a.best_epoch.eq(350).where(a.best_epoch.notna()).astype(float)
    keys=['iid_excess','strict_unseen_pair_mse','strict_unseen_pair_recovered_fraction',
          'private_pair_mse','private_main_mse','null_pair_mse','total_complexity_proxy',
          'estimated_dominant_ops','total_fit_ops_estimate','best_epoch','epoch_zero','last_epoch']
    save(a.groupby(['condition','method'])[keys].mean().reset_index(),'linux_means.tsv')
    save(a.groupby(['condition','n_train','noise','method'])[keys].mean().reset_index(),'linux_cells.tsv')
    save(a[a.method=='conservative_adaptive'].groupby(['condition','chosen']).size().reset_index(name='count'),'choices.tsv')
    for case,g in a.groupby('condition'):
        assert g.groupby(['seed','method']).size().eq(4).all()
        by_seed=g.groupby(['seed','method'])[keys].mean()
        wide={k:by_seed[k].unstack() for k in keys[:6]}
        for method,base in [('conservative_adaptive','source_mlp'),('conservative_adaptive','cnn'),
                            ('conservative_adaptive','adaptive'),('conservative_adaptive','guarded_private'),
                            ('conservative_adaptive','target_linear'),('guarded_private','source_mlp'),
                            ('guarded_private','overlap_pool'),('guarded_private','guarded_nn'),
                            ('guarded_private','continuous_private'),('guarded_private','target_linear')]:
            paired(rows,'linux',case,'4 cells',wide,method,base)

def mac(file,rows):
    with zipfile.ZipFile(file) as z:
        assert z.testzip() is None
        meta=json.loads(z.read('manifest.json'))
        assert meta['sha256']=='4757210cf836dda6060a88ddf58e06bb21ed7e0c43fb5d15d8016b8c8a843008'
        assert not meta['smoke'] and hashlib.sha256(z.read('night_share.py')).hexdigest()==meta['sha256']
        a=pd.read_csv(z.open('runs.tsv'),sep='\t')
    assert not a.duplicated(['index','method','rule']).any()
    assert a.groupby('index').size().eq(24).all()
    assert set(a.method)=={'multi','pooled','local','adaptive','function1','rank1'}
    assert set(a.rule)=={'equal','validated','presence','amount'}
    assert set(a.n)=={2048,8192,16384}
    assert set(a.condition)=={'shared','mixed','conflict','unrelated'}
    assert (a.groupby('index')[['seed','n','condition']].nunique()==1).all().all()
    assert np.isfinite(a[['ap','rho','worst_ap','worst_rho']]).all().all()
    n=a.groupby('seed').size()
    ids=n[n==12*24].index
    assert len(ids)>1 and n.le(288).all()
    print('Mac',len(a),a['index'].nunique(),'paired trials',len(ids),'complete seeds',min(ids),max(ids),'partial',n[n!=288].to_dict())
    b=a[(a.seed.isin(ids))&(a.rule=='equal')]
    assert not b.duplicated(['condition','n','seed','method']).any()
    keys=['ap','rho','worst_ap','worst_rho','rank','ops_to_best','best_epoch','inference_params_proxy']
    save(b.groupby(['condition','n','method'])[keys].mean().reset_index(),'mac_means.tsv')
    counts=[]
    for (case,n),g in b.groupby(['condition','n']):
        assert len(g)==len(ids)*6
        wide={k:g.pivot(index='seed',columns='method',values=k) for k in keys[:4]}
        for method,base in [('adaptive','multi'),('adaptive','pooled'),('adaptive','local'),('function1','rank1')]:
            paired(rows,'mac',case,n,wide,method,base)
        h=g[g.method=='adaptive']
        dp=wide['ap']['adaptive']-wide['ap']['multi']
        dr=wide['rho']['adaptive']-wide['rho']['multi']
        counts.append(dict(condition=case,n=n,seeds=len(h),up_both=((dp>0)&(dr>0)).sum(),
                           down_both=((dp<0)&(dr<0)).sum(),unchanged=((dp==0)&(dr==0)).sum(),
                           **{f'rank{i}':h['rank'].eq(i).sum() for i in (0,1,2,4)}))
    save(pd.DataFrame(counts),'mac_counts.tsv')
    g=b[(b.condition=='mixed')&(b.n==2048)&(b.seed!=96001)]
    wide={k:g.pivot(index='seed',columns='method',values=k) for k in keys[:4]}
    paired(rows,'mac','mixed','2048 without pilot',wide,'adaptive','multi')

if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=3:
        sys.exit('Run without -O: python3 audit.py LINUX_ZIP MAC_ZIP')
    rows=[]
    linux(sys.argv[1],rows)
    mac(sys.argv[2],rows)
    save(pd.DataFrame(rows),'paired.tsv')
