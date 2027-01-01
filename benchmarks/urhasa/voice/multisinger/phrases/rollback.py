"""H-ASA over losslessly recoverable score-control matrices. Every judged sound is generated."""
from dataclasses import asdict
from hashlib import sha256
import zlib
import numpy as np
from san.hasa import DetailPacket,Contrast,audit_contrasts,f45_check,backtrack_perceptual
from .cepstra import SP,AP,decode
from .judge import listen,notes
from .analysis import DT
from .score import clock
from .dynamics import perform

LEVELS=(('context',72),('full',60),('group',42),('vowel',24))
WIDTH=SP+AP+3


def packet(base,y,level,k):
    live=np.c_[y[:,:k],y[:,SP:]].astype('<f4').tobytes()
    diff=np.frombuffer(base,'u1').copy()
    diff[:len(live)]^=np.frombuffer(live,'u1')
    return DetailPacket(level,live,sha256(live).digest()+zlib.compress(diff.tobytes()))


def recover(p,d):
    if sha256(p).digest()!=d[:32]:
        raise ValueError('state identity')
    x=np.frombuffer(zlib.decompress(d[32:]),'u1').copy()
    x[:len(p)]^=np.frombuffer(p,'u1')
    return x.tobytes()


def unpack(payload,k,n):
    y=np.frombuffer(payload,'<f4').reshape(n,k+AP+3)
    return np.c_[y[:,:k],np.zeros((n,SP-k)),y[:,k:]].astype(float)


def local_changes(x,score):
    z=listen(x)
    c=np.rint(np.array(score['t'])/DT).astype(int)
    # Windows cross the attack. The next score event is outside this window.
    b=z[c[:,None]+np.arange(-30,30)].reshape(len(c),6,10,-1).mean(2)
    return b-b[:,-1:]


def inspect(engine,x,score,reader):
    return dict(acoustic=reader.score(x,score),pitch=notes(engine,x,score),
                digest=sha256(x.tobytes()).hexdigest())


def probes(reference,candidate,score,assessment):
    a,b=local_changes(reference,score),local_changes(candidate,score)
    whole=np.linalg.norm(reference.astype(float)-candidate)/np.linalg.norm(reference)
    m=assessment['pitch']
    errors=np.array([1000 if c is None else abs(c) for c in m['cents']])
    target=assessment['acoustic']['target']
    guess=assessment['acoustic']['pred']
    p=[('global/pitch',np.mean(errors)/35)]
    for i in range(len(score['cv'])):
        p.append(('pitch/'+str(i),errors[i]/50))
        p.append(('coverage/'+str(i),(1-m['coverage'][i])/.35))
        p.append(('onset/'+str(i),float(target[i][0]!=guess[i][0])*2))
        p.append(('vowel/'+str(i),float(target[i][1]!=guess[i][1])*2))
        # A relative limit on lost temporal contrast and on its direction.
        p.append(('local/'+str(i),np.linalg.norm(a[i]-b[i])/(.47*np.linalg.norm(a[i])+.1)))
        if i:
            expected=a[i]-a[i-1]
            observed=b[i]-b[i-1]
            p.append(('order/'+str(i),np.linalg.norm(expected-observed)/(.64*np.linalg.norm(expected)+.7)))
    cs=[Contrast(k,0.,float(v),False) for k,v in p]
    audit=audit_contrasts(cs,lambda v:v,lambda v:v,required=[k for k,v in p],tolerance=1.)
    return audit,dict(wave_error=float(whole),worst=float(max(v for _,v in p)),
                      failed=[r.name for r in audit.failed],pitch_pass=bool(max(errors)<=50 and min(m['coverage'])>=.65))


def generate(engine,model,score,style,sigma,seed,reader):
    # Source for exact rollback is a prediction in float64. Never a human recording.
    full=perform(model.predict(score,'context'),score,sigma,seed)
    base=full.astype('<f8').tobytes()
    reference=decode(engine,score,style,full)
    packets=[]
    reports={}
    clips={}
    indexed={}
    for mode,k in LEVELS:
        y=perform(model.predict(score,mode),score,sigma,seed)
        state=packet(base,y,mode,k)
        if recover(state.payload,state.detail)!=base:
            raise ValueError('non-reversible state')
        x=decode(engine,score,style,unpack(state.payload,k,len(full)))
        obs=inspect(engine,x,score,reader)
        audit,detail=probes(reference,x,score,obs)
        indexed[state.payload]=(audit,detail)
        reports[mode]=dict(**obs,**detail,live=len(state.payload),archive=state.archive_bytes)
        packets.append(state)
        clips[mode]=x
    def select(strict):
        res=backtrack_perceptual(base,packets,restore=recover,
                listen=lambda p:indexed[p][1]['pitch_pass'],
                invariants={'F45':f45_check(lambda p:indexed[p][0])} if strict else {})
        return dict(kept=res.selected.level if res.selected else None,
                    trace=[asdict(t) for t in res.trace])
    for mode in ['label','plain']:
        y=model.predict(score,'label' if mode=='label' else 'context')
        x=decode(engine,score,style,perform(y,score,sigma,seed,expressive=mode!='plain'),flat=mode=='plain')
        reports[mode]=inspect(engine,x,score,reader)
        clips[mode]=x
    return dict(states=reports,selected=select(True),pitch_only=select(False),base=len(base)),clips
