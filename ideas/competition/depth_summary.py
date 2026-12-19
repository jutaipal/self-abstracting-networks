"""Compare early residual access with co-firing as a predictor of routing gains."""
import numpy as np
from scipy.stats import spearmanr
from summary import average,load


def comparisons(traces,rows):
    out = []
    for record in traces:
        if record['step']!=128:
            continue
        g = {r['method']:r for r in rows
             if (r['scale'],r['seed'])==(record['scale'],record['seed'])}
        r = record.copy()
        for k in ('fit','validation','risk'):
            r['gain_'+k] = g['H4'][k]-g['H1'][k]
            r['vs_H3_'+k] = g['H3'][k]-g['H1'][k]
        r['oracle'] = min(g[x]['risk'] for x in ('H1','H2','H3','H4'))
        pick = min(('H1','H2','H3','H4'), key=lambda x:g[x]['validation'])
        r['selected'] = g[pick]['risk']
        r['early'] = float(pick=='H1')
        out.append(r)
    return out


def main():
    traces,rows = load('depth.tsv'),load('reroute.tsv')
    outcomes = comparisons(traces,rows)
    for sc in [1,3,5,10]:
        seq=[r for r in outcomes if r['scale']==sc]
        print(sc,' '.join(f'{k}={average(seq,k):.4f}' for k in seq[0] if k not in ('seed','scale','step')))
        print('method     fit   validation    risk   parent   exception')
        for name in dict.fromkeys(r['method'] for r in rows):
            sub=[r for r in rows if r['scale']==sc and r['method']==name]
            print(name,' '.join(f'{average(sub,k):.5f}' for k in ['fit','validation','risk','parent','exception']))
        print('H1 beats H4, H3:',sum(r['gain_risk']>0 for r in seq),sum(r['vs_H3_risk']>0 for r in seq))
    # Correlate within each scale to remove the task difficulty effect.
    from scipy.stats import rankdata
    def ranks(key):
        return np.hstack([rankdata([r[key] for r in outcomes if r['scale']==s]) for s in (1,3,5,10)])
    for k in ('chain3','chain4','gate14','cka14','gain_fit','gain_validation'):
        print('within-scale rank correlation with H4 minus H1 test error',k,np.corrcoef(ranks(k),ranks('gain_risk'))[0,1])


if __name__=='__main__':
    main()
