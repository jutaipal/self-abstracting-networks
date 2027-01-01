"""Compile fitted H-ASA point predictors, discarding unused input views.
Shared conditional machine for the tested regression fragment only.
"""
import struct
import numpy as np
from .intrinsic import Layer1, X, VIEWS, Q
from .library_mdl import library_words,unpack_library
from ..polynomial_codec import _gamma

def columns(view,bank):
    if view[0]=='concat':
        return columns(view[1],bank)+columns(view[2],bank)
    return [(view,i) for i in range(bank.evaluate(view).shape[1])]

def term(kind,ports,params):
    if kind=='linear':return ports[0]
    if kind=='square':return ('mul',ports[0],ports[0])
    if kind=='pair_prod':return ('mul',*ports)
    if kind=='abs':return ('abs',ports[0])
    if kind=='abs_diff':return ('abs',('sub',*ports))
    if kind=='hinge_pos':return ('hinge',ports[0],float(params.get('knot',params.get('threshold',0.))))
    raise ValueError('unsupported readout '+kind)

def leaf(view,i):
    x=('port',X,i)
    return ('mul',x,x) if view==Q else ('port',view,i)

def real(x):
    return ''.join(format(b,'08b') for b in struct.pack('>d',x))

K=('port','mul','sub','abs','hinge')

def compile_mean(bank,view,session):
    if session.target_chart!='raw' or session.task!='regression':
        raise ValueError('raw regression only')
    refs=columns(view,bank)
    terms=[term(f.kind,[leaf(*refs[i]) for i in f.indices],f.params) for f in session.active_features]
    roots=[]
    def collect(t):
        if t[0]=='port':
            if t[1] not in roots:roots.append(t[1])
        else:
            for c in t[1:]:
                if isinstance(c,tuple):collect(c)
    for t in terms:collect(t)
    if not roots:roots.append(X)
    dictionary=min(library_words(roots),key=len)
    def code(t):
        k=t[0]
        head=format(K.index(k),'03b')
        if k=='port':return head+_gamma(roots.index(t[1])+1)+_gamma(t[2]+1)
        return head+''.join(code(a) if isinstance(a,tuple) else real(a) for a in t[1:])
    return (_gamma(len(dictionary))+dictionary+_gamma(len(terms)+1)+real(session.bias_)+
            ''.join(code(t)+real(w) for t,w in zip(terms,session.weights_,strict=True)))

def predict_mean(bank,word):
    pos=0
    def read(n):
        nonlocal pos
        if pos+n>len(word):raise ValueError('short program')
        pos+=n
        return word[pos-n:pos]
    def number():return struct.unpack('>d',int(read(64),2).to_bytes(8,'big'))[0]
    def gamma():
        n=0
        while read(1)=='0':n+=1
        return int('1'+read(n),2)
    roots=unpack_library(read(gamma()))
    n=gamma()-1
    bias=number()
    def expr():
        k=K[int(read(3),2)]
        if k=='port':return bank.evaluate(roots[gamma()-1])[:,gamma()-1]
        a=expr()
        if k=='abs':return np.abs(a)
        if k=='hinge':return np.maximum(0,a-number())
        b=expr()
        return a*b if k=='mul' else a-b
    pairs=[(expr(),number()) for _ in range(n)]
    if pos!=len(word):raise ValueError('trailing bits')
    return np.column_stack([v for v,w in pairs]+[np.ones(len(bank.fit))])@np.array([w for v,w in pairs]+[bias])

def dispatch(bank,name,y,ix,day,seed):
    """One opt-in Layer 1 view into the branch's unmodified Tier 2A worker."""
    from san.hasa.orchestrator import SymbolicASAWorker
    from san.session import SANSession,SessionBudget
    tr,va,sc,cf=ix
    if np.any(tr & ~bank.fit) or not tr.any() or not va.any() or np.any(bank.fit & (va | sc | cf)) or day[bank.fit].max() >= day[va|sc|cf].min():
        raise ValueError('calibration outside training period')
    x=bank.evaluate(VIEWS[name])
    s=SANSession(x[tr],y[tr],x[va],y[va],seed=seed,val_groups=day[va]//7,
                 task='regression',budget=SessionBudget(max_total_candidates=24,max_rounds=2))
    p=SymbolicASAWorker(s,rounds_per_dispatch=2,warm_start_max_features=8).run(
        x[tr],y[tr],x[sc],y[sc],x[cf],cycle_idx=1)
    return p,compile_mean(bank,VIEWS[name],s)
