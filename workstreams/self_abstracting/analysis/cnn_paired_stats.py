import sys, numpy as np, pandas as pd
from scipy import stats
R=str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'results') + '/'
def pick(df,lossc='val_loss'):
    # select lambda per (noise,method) by mean validation loss (repo convention)
    out=[]
    for (n,m),g in df.groupby(['noise','method']):
        if 'lambda' in g and g['lambda'].nunique()>1:
            lam=g.groupby('lambda')[lossc].mean().idxmin(); g=g[g['lambda']==lam]
        out.append(g)
    return pd.concat(out)
def paired(df,a,b,col='test_acc'):
    for n,g in df.groupby('noise'):
        A=g[g.method==a].set_index('seed')[col];B=g[g.method==b].set_index('seed')[col]
        d=(A-B).dropna();k=len(d)
        if k<2: continue
        se=d.std(ddof=1)/np.sqrt(k);t=stats.t.ppf(.975,k-1)
        p=stats.ttest_1samp(d,0).pvalue
        print(f'  noise={n} {a}-{b}: mean={100*d.mean():+.2f}pp  95%CI=[{100*(d.mean()-t*se):+.2f},{100*(d.mean()+t*se):+.2f}]  n={k} p={p:.2f}')
for f,pairs in [('wake_sleep_conv.tsv',[('post','dense'),('wake_weighted','dense'),('wake_weighted','fixed'),('wake_weighted','wake_svd'),('wake_random','wake_weighted')]),
                ('adaptive_wake_sleep_conv.tsv',[('wake','dense'),('wake','fixed'),('post','fixed')]),
                ('downstream_wake_sleep.tsv',[('cov','fixed'),('down','fixed'),('hybrid','fixed'),('hybrid','dense'),('down','cov')]),
                ('persistent_wake_sleep.tsv',[('current','fixed'),('current','dense'),('fixed','dense'),('persistent','current')])]:
    df=pick(pd.read_csv(R+f,sep='\t'))
    print(f); print(df.groupby(['noise','method'])[['test_acc','params']].mean().round(4).to_string())
    for a,b in pairs: paired(df,a,b)
    print()
