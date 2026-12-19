"""Matched seed bootstrap. Digit draws reuse test images. No independence across tasks assumed."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BITS = ['nested','mixed','smooth']


def plan(panel):
    if panel=='trials':
        def k(source,g=1.5,s='cold',mode='activity',when='alternate',solver='iterate'):
            return f'{source}_{g:g}_{s}_{mode}_{when}_{solver}'
        pairs=[('train','direct'),('train',k('labels')),('train',k('matrix')),
               (k('labels'),k('matrix')),(k('labels',0),k('matrix',0))]
        for a in ('labels','matrix'):
            pairs.extend([(k(a,0),k(a)),(k(a,.5),k(a)),(k(a,.9),k(a)),
                          (k(a,when='once'),k(a)),(k(a,when='end'),k(a)),
                          (k(a,0,when='end'),k(a,0)),
                          (k(a,mode='rewired'),k(a,mode='bifan')),
                          (k(a,mode='permuted'),k(a,mode='bifan'))])
            for g in (0,1.5):
                for sched in ('cold','flat','down'):
                    pairs.append((k(a,g,sched),k(a,g,'up')))
            for g in (.5,1.5):
                pairs.append((k(a,g),k(a,g,solver='closed')))
        return pairs
    if panel=='projection':
        pairs=[('train','one_edit'),('train','project_after'),('train_long','project_after'),
               ('project_all','project_after'),('project_long','project_after'),
               ('project_last','project_after'),('project_first','project_after'),
               ('project_all','full_1.5_up'),('project_all','residual'),('reset','residual'),
               ('residual_raw','residual'),('project_after','residual'),
               ('residual','residual_quadratic'),('quadratic','residual_quadratic'),
               ('direct','residual_quadratic'),('project_after','residual_quadratic'),
               ('residual','residual_1.5_up'),('quadratic_raw','quadratic')]
        for a in ('full','residual','matrix'):
            pairs += [(a+'_0_cold',a+'_1.5_cold')]
            pairs += [(a+'_1.5_'+s,a+'_1.5_up') for s in ('cold','down','flat')]
        return pairs
    if panel=='residual':
        pairs=[('net_direct','net_quadratic'),('net_quadratic','input_quadratic'),
               ('net_direct','input_direct'),('g0_cold','net_quadratic'),
               ('g0_cold','g0.5_cold'),('g0_cold','g1.5_cold'),
               ('g0_up','g0.5_up'),('g0_up','g1.5_up'),('g0_up','input_quadratic')]
        for a in ('g0','g0.5','g1.5'):
            pairs.extend((a+'_'+s,a+'_up') for s in ('flat','down','cold'))
        return pairs
    if panel in ('gradient','grad_digits'):
        pairs = [('train','after'),('train','g0_cold'),('train','raw1.5_cold'),
                 ('train','raw1.5_up'),('raw0_up','raw1.5_up'),
                 ('raw1.5_up','g1.5_up'),('g0_cold','g1.5_up'),
                 ('g0_cold','g1.5_cold'),('g0_cold','g0.5_cold'),
                 ('g0_up','g1.5_up'),('g0.5_up','g1.5_up'),('g0.5_cold','g1.5_cold')]
        for g in ('g0','g1.5'):
            pairs += [(g+'_'+s,g+'_up') for s in ('cold','down','flat','reorder','pulse')]
        return pairs
    pairs = [('train','after'),('train','all'),('after','all'),('rewired','bifan'),
             ('permuted','bifan'),('g1.5_up','bifan')]
    if panel=='digits':
        pairs += [('train','soft'),('train','quadratic_raw'),('quadratic_raw','quadratic'),
                  ('quadratic_raw','quadratic_soft'),('train','g1.5_up')]
    for g in ('g0','g1.5'):
        pairs += [(g+'_'+s,g+'_up') for s in ('cold','down','flat','reorder','pulse')]
        pairs += [('all',g+'_up'),('after',g+'_up')]
    pairs += [('g0_'+s,'g1.5_'+s) for s in ('cold','up','down','flat')]
    return pairs


def summarise(root=HERE):
    levels,comparisons=[],[]
    for panel in ('trials','projection','check','digits','gradient','grad_digits','residual'):
        is_digit = panel in ('digits','grad_digits')
        src = {'digits':'check','grad_digits':'gradient'}.get(panel,panel)
        d = pd.read_csv(root/(src+'.tsv'),sep='\t')
        tasks = ['tag','shift'] if is_digit else BITS
        if panel=='grad_digits':
            tasks += ['vertical']
        d = d[d.task.isin(tasks)]
        assert not d.duplicated(['task','seed','arm']).any()
        groups = [(t,d[d.task==t]) for t in tasks]
        if not is_digit:
            groups.insert(0,('pooled',d))
        metrics = ['mse','accuracy'] if is_digit else ['mse','rare']
        if panel in ('trials','projection','residual'):
            metrics += ['blend','blend_rare','ordinary','matrix_weight']
        for scope,block in groups:
            size = block.groupby(['arm','seed']).size()
            assert size.min()==size.max()==(len(tasks) if scope=='pooled' else 1)
            grouped = block.groupby(['seed','arm'])[metrics].mean()
            nd = grouped.index.get_level_values('seed').nunique()
            rng = np.random.default_rng(20261219)
            draws = rng.integers(nd,size=(10000,nd))
            for metric in metrics:
                vals = grouped[metric].unstack()
                assert np.isfinite(vals.to_numpy()).all()
                for name,value in vals.mean().items():
                    levels.append((panel,scope,metric,name,nd,value,vals[name].std()/np.sqrt(nd)))
                if metric in ('ordinary','matrix_weight'):
                    continue
                for a,b in plan(panel):
                    diff = (vals[a]-vals[b]).to_numpy() * (-1 if metric=='accuracy' else 1)
                    ci = np.quantile(diff[draws].mean(1),[.025,.975])
                    comparisons.append((panel,scope,metric,a,b,nd,diff.mean(),*ci,
                                        (diff>1e-12).sum(),(diff< -1e-12).sum()))
    for name,rows,keys in [('means',levels,'panel task metric arm n mean se'),
                          ('paired',comparisons,'panel task metric reference candidate n gain low high wins losses')]:
        pd.DataFrame(rows,columns=keys.split()).to_csv(root/(name+'.tsv'),sep='\t',index=False,
                                                      float_format='%.10g')


if __name__=='__main__':
    summarise()
