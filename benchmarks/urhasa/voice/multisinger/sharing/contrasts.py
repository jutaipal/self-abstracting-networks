"""Audit individual response contrasts inside the previously frozen families."""
from itertools import combinations
from pathlib import Path
import sys
import json
import numpy as np
from .derive import risks,verified,attack_table
from ..model import rows,spectrum
from ..adapt import convert
from ..data import BANKS,VOWELS
from ..train import write,rms


def effects(x,layout,fit):
    names = fit['slot_order']
    report = {}
    for i,j in combinations(range(len(names)),2):
        # The two centred slots equal plus and minus one half the contrast.
        cost = 4*risks([a[:,[i,j]] for a in x],layout).mean(2)
        bygroup = []
        for g in fit['families']:
            avg = cost[:,:,g['bins']].mean(2)
            gain = avg[:,0]-avg[:,1]
            local = avg[:,2]-avg[:,3]
            if gain.mean()>0:
                label = 'mixed' if local.mean()>0 else 'shared'
            else:
                label = 'specific' if local.mean()>0 else 'unresolved'
            bygroup.append(dict(kind=label,transfer=gain.tolist(),local=local.tolist()))
        report[names[i]+names[j]] = bygroup
    return report


def rule(fit,evidence,s,t):
    key = ''.join(sorted([s,t], key=VOWELS.index))
    # Shared-only: add the mean donor change intact. Local-only or
    # unresolved: leave the input in place. Mixed: use the learned carry.
    w = np.array(fit['carry'])
    abstain = np.zeros(len(w),bool)
    for family,item in zip(fit['families'],evidence[key],strict=True):
        if item['kind']=='shared':
            w[family['bins']] = 1.
        elif item['kind']!='mixed':
            abstain[family['bins']] = True
    return w,abstain


def gated(x,profile,weight,abstain,s,t):
    if abstain.all():
        return x.copy()
    p = np.array(profile)
    i,j = VOWELS.index(s), VOWELS.index(t)
    y = spectrum(x)
    delta = y-p[i]
    desired = p[j]+weight*delta
    desired[abstain] = y[abstain]
    p[j] = desired-.25*delta
    return convert(x,p,s,t)


def run(root,out):
    data = verified(root)
    read = lambda n:json.loads((out/(n+'.json')).read_text())
    inventory = read('inventory')
    folds = read('folds')['vowel']
    table = {b:rows(d) for b,d in data.items()}
    def vowel(f):
        return effects([table[b] for b in f['banks']],
                       [int(b=='Martin') for b in f['banks']],f)
    desc = dict(vowel=vowel(inventory['vowel']),
                consonant=effects([attack_table(data[b]) for b in BANKS[:2]],[0,0],inventory['consonant']))
    write(out/'contrasts.json',desc)
    trial = {}
    for bank,fit in folds.items():
        if bank in fit['banks'] or set(fit['banks'])!=set(BANKS)-{bank}:
            raise ValueError('wrong fold')
        ev = vowel(fit)
        cases = []
        for k,(row,items) in enumerate(data[bank].items()):
            for s,x in items.items():
                for j,t in enumerate(VOWELS):
                    if s==t:
                        continue
                    w,mask = rule(fit,ev,s,t)
                    y = gated(x,fit['template'],w,mask,s,t)
                    d = rms(spectrum(y)-table[bank][k])
                    cases.append([row,s,t,VOWELS[d.argmin()],float(d[j]),int(mask.sum())])
        trial[bank] = dict(hits=sum(r[2]==r[3] for r in cases),db=float(np.mean([r[4] for r in cases])),
                           abstain=sum(r[-1]==70 for r in cases),evidence=ev,trials=cases)
        print(bank,trial[bank]['hits'],trial[bank]['db'],trial[bank]['abstain'],flush=True)
    write(out/'gated.json',trial)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
