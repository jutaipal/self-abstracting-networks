"""Challenge the original observer at all positions. Results do not feed discovery."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from san.advisers.reasoning_helper import ReasoningHelperAdviser
from san.hasa import Contrast, audit_contrasts, sequence_probes
from .. import adapt
from ..model import analyze, rows, spectrum
from ..sharing.audit import erase
from ..sharing.derive import verified
from ..train import rms, write
from ..data import BANKS,VOWELS
from .detect import BASE


def run(root,out):
    d = verified(root)
    frozen = json.loads((BASE/'audit.json').read_text())
    ref = {b:dict(zip(panel,rows(panel),strict=True)) for b,panel in d.items()}
    adviser = ReasoningHelperAdviser()
    probes, pcm, tally = [],[],{}
    for b in BANKS[:2]:
        for c,row in d[b].items():
            def judge(z):
                # Replicate the legacy privileged row. Never sent to discover_f45.
                return int(rms(z-ref[b][c]).argmin())
            for v,x in row.items():
                u,_,a = analyze(x)
                def encode(contour):
                    return np.median(contour[(u>=.48)&(u<=.83)],axis=0)
                np.testing.assert_array_equal(encode(a),spectrum(x))
                batch = list(sequence_probes(a))
                names = [p.name for p in batch]
                report = audit_contrasts(batch,encode,judge,required=names)
                sensitive = audit_contrasts(batch,lambda x:x,lambda x:x,required=names)
                for f in report.findings:
                    tally.setdefault(f.name,Counter())[f.outcome]+=1
                probes.append([b,c,v,adviser.audit_context({'f45':report}).triggered_failure_modes,
                               [f.outcome for f in report.findings],
                               [f.name for f in sensitive.failed]])
            if not c:
                continue
            profile = adapt.profiles(adapt.train(ref,(b,c)),b,.8)
            for tc,s,t,audit in frozen[b]['trials']:
                if tc!=c:
                    continue
                y = adapt.convert(row[s],profile,s,t)
                waves = dict(intact=y,muted30=erase(y,.30),muted50=erase(y,.50))
                z = {k:spectrum(w) for k,w in waves.items()}
                for k,v in z.items():
                    target = rms(v-ref[b][c])[VOWELS.index(t)]
                    if VOWELS[judge(v)]!=audit[k][0] or abs(target-audit[k][1])>1e-8:
                        raise ValueError('legacy score mismatch')
                challenges = [Contrast(k,y,waves[k]) for k in ('muted30','muted50')]
                r = audit_contrasts(challenges,spectrum,judge,required=['muted30','muted50'])
                pcm.append([b,c,s,t,VOWELS[judge(z['intact'])]==t,
                            *[[f.outcome,float(rms(z[f.name]-z['intact']))] for f in r.findings]])
    result = dict(names=names,by_probe=tally,
        n_flagged=sum('F45' in t[3] for t in probes),
        sensitive_failures=sum(len(t[-1]) for t in probes),
        control_legacy=adviser.audit_context({'metrics':{'vowel_accuracy':sum(t[4] for t in pcm)/len(pcm)}}).triggered_failure_modes,
        frame_rows=probes,pcm_rows=pcm,
        hits=sum(t[4] for t in pcm),
        muted30=Counter(t[5][0] for t in pcm),muted50=Counter(t[6][0] for t in pcm))
    write(out/'observer.json',result)
    print('Flagged, sensitivity control failures, reproduced hits, PCM challenges',
          result['n_flagged'],result['sensitive_failures'],result['hits'],result['muted30'],result['muted50'])
    print(tally)


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
