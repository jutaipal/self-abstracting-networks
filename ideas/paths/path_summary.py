"""Regenerate all summary tables using whole training runs as the sampling unit."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def load(name):
    p = ROOT/(name+'.tsv')
    return pd.read_table(p if p.exists() else str(p)+'.gz')


def summarise():
    edits, unit, comp, levels, track = [load(n) for n in ('edits','sources','complement','levels','track')]
    chosen = unit[(unit.step==256)&(unit.chosen==1)][['seed','task','layer','unit']]
    trace = unit.merge(chosen,on=['seed','task','layer','unit'],validate='many_to_one')
    result = []
    def save(name,table,groups,metrics):
        for keys,g in table.groupby(groups):
            row = dict(section=name,**dict(zip(groups,keys)))
            for col in metrics:
                vals = g.groupby('seed')[col].mean().dropna()
                if len(vals):
                    result.append(dict(**row,metric=col,seeds=len(vals),mean=vals.mean(),
                                       se=vals.std()/np.sqrt(len(vals))))
    save('fixed_source',trace,['task','step'],['ratio','parent','exception','cofire','distant','cancel'])
    save('individual',edits[edits.step==256],['task','method'],
         ['ratio','success','delta','rare_delta','alignment','distortion'])
    save('layers',edits[(edits.step==256)&(edits.method=='finite')],['task','layer'],
         ['ratio','success','alignment','cancel','breadth'])
    for name,table,groups in [('complement',comp,['task','layer','method','hinges']),
                              ('levels',levels,['task','layer','method']),
                              ('track',track,['task','layer','method','step'])]:
        save(name,table,groups,['mse','rare','parent','exception','relative']+
             ([] if name=='complement' else ['match_parent','match_exception','gates']))
    pd.DataFrame(result).to_csv(ROOT/'summary.tsv',sep='\t',float_format='%.8g',index=False)
    out = []
    def compare(panel,table,baseline,method,metric):
        t = table.pivot_table(index=['task','seed'],columns='method',values=metric)
        for task,g in t.groupby(level=0):
            a = g[baseline].to_numpy()
            b = g[method].to_numpy()
            diff = a-b
            assert len(diff)==16 and np.isfinite(diff).all()
            draws = np.random.default_rng(19417).choice(diff, size=(10000,16)).mean(axis=1)
            low,high = np.quantile(draws,[.025,.975])
            out.append(dict(panel=panel,task=task,metric=metric,reference=baseline,candidate=method,
                            before=a.mean(),after=b.mean(),reduction=diff.mean(),low=low,high=high,
                            wins=(diff>1.e-10).sum(),losses=(diff< -1.e-10).sum()))
    for method in ('random','cofire','derivative','weights','impact','gradient_only'):
        compare('individual',edits[edits.step==256],method,'finite','ratio')
    for m in ('linear','cofire','output','activation','random'):
        for metric in ('relative','mse','rare'):
            compare('H2',comp[(comp.layer==2)&comp.hinges.isin([0,4])],m,'paths',metric)
    for metric in ('mse','rare'):
        for baseline in ('first','first_pca','labels','original'):
            compare('two_moments',levels[levels.layer.isin([0,4])],baseline,'both',metric)
        for baseline in ('original','both','labels_removed'):
            compare('diagonal',track[track.layer.isin([0,4])&(track.step==256)],
                    baseline,'diagonal_removed',metric)
    pd.DataFrame(out).to_csv(ROOT/'contrasts.tsv',sep='\t',float_format='%.8g',index=False)


if __name__=='__main__':
    summarise()
