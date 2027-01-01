"""Full-phrase, score-to-control design. Coefficients see all training frames jointly."""
import json
import numpy as np
from scipy.special import expit
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix,hstack
from .analysis import DT, TOKENS, VOW, HERE

def scenarios():
    rows=json.loads((HERE/'scores.json').read_text())
    for a in rows:
        cv=a['cv'].split()
        if len(cv)!=len(a['midi']) or len(cv)!=len(a['beats']) or len(set(cv))<4:
            raise ValueError('score')
        dur=np.array(a['beats'])*60/a['bpm']
        t=.30+np.r_[0,np.cumsum(dur)]
        yield dict(cv=cv,t=t[:-1].tolist(),midi=a['midi'],end=float(t[-1]),title=a['title'])


def clock(score):
    return np.arange(int(round((score['end']+.24)/DT))+1)*DT


def contour(score,style,flat=False):
    # Vary glide width with the measured slope on sustained, moving voice.
    time=clock(score)
    note=np.array(score['midi'],float)
    onset=np.array(score['t'])
    if flat:
        return note[np.searchsorted(onset[1:],time)]
    speed=np.median([s['speed'] for s in style])
    width=np.clip(abs(np.diff(note))/(4*speed),.019,.068)
    y=note[0]+expit((time[:,None]-onset[1:]+.058)/width)@np.diff(note)
    rate=np.median([s['rate'] for s in style])
    depth=np.median([s['depth'] for s in style])
    ix=np.searchsorted(onset[1:]-.075,time)
    age=time-onset[ix]
    vibrato=depth*np.sin(2*np.pi*(rate*time+.08*np.sin(5*time)))
    return (y+vibrato*expit((age-.26)/.085)+.07*np.sin(time*5.1)
            -.70*np.exp(-((time-onset[0]+.044)/.073)**2)-.55*expit((time-score['end']+.06)/.052))


def coding(cv,groups,mode):
    c=np.array([TOKENS.index(x[0]) if x!='N' else len(TOKENS) for x in cv])
    v=np.array([VOW.index(x[-1]) for x in cv])
    prev=np.r_[len(VOW),v[:-1]]
    cc=np.eye(len(TOKENS)+1)[c]
    vv=np.eye(len(VOW))[v]
    pp=np.eye(len(VOW)+1)[prev]
    start=(prev==len(VOW))[:,None]*1.
    block=[np.ones_like(start),start*1.5,pp*.68,vv*.68]
    if mode in ('group','full','context'):
        block.append(groups[c]*1.4)
    if mode in ('label','full','context'):
        block.append(cc*1.12)
    if mode=='context':
        block.extend([.53*np.einsum('ij,ik->ijk',cc,vv).reshape(len(c),-1),
                      .33*np.einsum('ij,ik->ijk',cc,pp).reshape(len(c),-1)])
    return vv,np.hstack(block)


def design(time,score,groups,mode):
    # Smooth vowel occupancy and continuous local temporal basis at score events.
    # Each predicted frame has a context on the original timeline. No indexing
    # of training frames occurs at inference.
    t=np.asarray(score['t'])
    cv=score['cv']
    vv,features=coding(cv,groups,mode)
    act=expit((time[:,None]-t[1:]+.050)/.025)
    sustain=vv[0]+act@np.diff(vv,axis=0)
    if mode=='vowel':
        return csr_matrix(sustain)
    centres=np.arange(-.225,.171,.015)
    row,event=np.where(abs(time[:,None]-t[None,:]+.025)<.24)
    delta=time[row]-t[event]
    phi=np.exp(-.5*((delta[:,None]-centres)/.013)**2)
    sel,bin_=np.where(phi>.0008)
    pulse=csr_matrix((phi[sel,bin_],(row[sel],event[sel]*len(centres)+bin_)),
                     shape=(len(time),len(t)*len(centres)))
    # Map each event to shared coefficients. No note carries its own free parameter.
    from scipy.sparse import kron,eye
    x=pulse@kron(csr_matrix(features),eye(len(centres)),format='csr')
    return hstack([csr_matrix(sustain),x],format='csr')


def expression(score,style,y,flat=False):
    time=clock(score)
    midi=contour(score,style,flat)
    # The last three predictions are voicing, relative tuning and level.
    gate=gaussian_filter1d(y[:,-3],.9)
    cents=np.clip(y[:,-2],-.6,.6)
    pitch=440*2**((midi+cents-69)/12)
    pitch[gate<.51]=0
    age=time-score['t'][0]
    tail=score['end']-time
    env=expit((age+.152)/.018)*expit((tail-.010)/.043)
    volume=1+.055*np.sin(3.8*time)+.035*np.sin(9.4*time)
    return pitch,(env*volume)**2
