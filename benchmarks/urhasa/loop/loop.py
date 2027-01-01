"""Experimental periodic graph revision. No target definitions or scorer imports."""
import functools
import itertools
import math
import operator

import numpy as np
import torch
from torch import nn

from san.hasa.urhasa import Language,Op,UrHASA
from san.visionary.semantic_composer import SemanticComposer

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

ARMS = ('ordinary','double_steps','unfiltered','sphere','oval','no_reuse',
        'hand_compiler','random_routes','frozen_edits')
CAPACITY = 4
STEPS = (20,30,30)


class Graph(nn.Module):
    """Every slot always computes three dense affine forms and two multiplies."""
    def __init__(self,d):
        super().__init__()
        self.proj = nn.Parameter(torch.randn(CAPACITY,3,d+1,dtype=torch.float64)/math.sqrt(d))
        self.mix = nn.Parameter(torch.full((CAPACITY,),.22,dtype=torch.float64))
        self.skip = nn.Parameter(torch.zeros(d+1,dtype=torch.float64))

    def forward(self,x,slots=False):
        z = torch.cat([x,torch.ones_like(x[:,:1])],dim=1)
        h = (z@self.proj.flatten(0,1).T).reshape(len(x),CAPACITY,3)
        v = h[:,:,0]*h[:,:,1]*h[:,:,2]*self.mix
        return v if slots else z@self.skip+v.sum(1)

    @torch.no_grad()
    def install(self,k,route,amplitude):
        if len(route)>3:
            raise ValueError('no free rail')
        self.proj[k].zero_()
        for i in range(3):
            self.proj[k,i,route[i] if i<len(route) else -1] = 1.
        self.mix[k] = amplitude

    @torch.no_grad()
    def compute(self,x,slots=False):
        return self(torch.from_numpy(x),slots).numpy()


def gradient(net,batches,n,frozen):
    x,y = (torch.from_numpy(np.concatenate(v)) for v in zip(*batches))
    opt = torch.optim.AdamW(net.parameters(),lr=.018,weight_decay=0.)
    log,rail = [],[]
    for _ in range(n):
        opt.zero_grad(set_to_none=True)
        loss = ((net(x)-y)**2).mean()
        loss.backward()
        rail.append(net.proj.grad.flatten(1).norm(dim=1).tolist())
        if frozen:
            net.proj.grad[frozen] = 0.
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        log.append(loss.item())
    return log,rail


def feature(x,route):
    return np.prod(x[:,list(route)],axis=1)


def lower(term):
    """Fuse the signs and ports in the writer's expression onto existing rails."""
    if isinstance(term,int):
        return 1,[term]
    if term[0]=='neg':
        s,p = lower(term[1])
        return -s,p
    assert term[0]=='mul'
    a,u = lower(term[1])
    b,v = lower(term[2])
    return a*b,u+v


@functools.lru_cache(None)
def compile_table(n,table):
    cases = tuple(itertools.product((-1,1),repeat=n))
    mapping = dict(zip(cases,table,strict=True))
    source = Language.finite('residual',(-1,1),[Op('unknown',n,lambda *xs:mapping[xs])])
    native = Language.finite('rails',(-1,1),[
        Op('mul',2,operator.mul),Op('neg',1,operator.neg)])
    writer = UrHASA.fit(source,native,max_ops=3,budget=5000,rounds=1).forward
    if writer.missing:
        return None
    term = writer.write(('unknown',*range(n)))
    s,p = lower(term)
    if sorted(p)!=list(range(n)):
        return None
    assert tuple(s*math.prod(a[j] for j in p) for a in cases)==table
    return s,p,term,writer.encode()


def propose(net,batch,memory,arm,seed):
    """Blind proposal on a fresh discovery batch. No test or evidence rows here."""
    x,y = batch
    base = net.compute(x)
    residual = y-base
    cols = [(i,) for i in range(x.shape[1])]
    if arm!='no_reuse':
        cols += [tuple(r) for r in memory.values() if len(r)==2]
    a = np.column_stack([feature(x,r) for r in cols])
    inject = SemanticComposer().compose_numeric(a,y,base_pred=base,seed=seed,
        max_common_terms=6,max_context_gates=8,max_dormant_recoveries=1)
    terms = inject.stabilizer_.term_specs_
    report = dict(accepted=inject.base_injection_accepted_,terms=terms,
                  audit_before=inject.report_.audit_mse_base,
                  audit_after=inject.report_.audit_mse_injected,
                  available=cols,proposals=[])
    if not inject.base_injection_accepted_:
        return [],report
    out,seen = [],set()
    rng = np.random.default_rng(seed)
    for kind,ix in terms:
        if kind not in ('gate','pair_prod'):
            continue
        path = cols[ix[0]]+cols[ix[1]]
        if len(set(path))!=len(path) or len(path)>3:
            continue
        route = tuple(sorted(path))
        if route in memory.values() or route in seen:
            continue
        seen.add(route)
        means = []
        for cell in itertools.product((-1,1),repeat=len(route)):
            mask = (x[:,route]==cell).all(1)
            if mask.sum()<4:
                break
            means.append(float(residual[mask].mean()))
        detail = dict(sc_kind=kind,columns=ix,route=route,cells=means)
        report['proposals'].append(detail)
        if len(means)!=2**len(route):
            detail['status']='low_support'
            continue
        truth = tuple(1 if z>np.mean(means) else -1 for z in means)
        detail['table']=truth
        if arm=='hand_compiler':
            sign = 1
            detail['term']='direct_product'
        else:
            compiled = compile_table(len(route),truth)
            if compiled is None:
                detail['status']='untranslated'
                continue
            sign,ports,expr,bits = compiled
            detail.update(term=expr,code=bits,ports=ports)
            route = tuple(route[j] for j in ports)
        if arm=='random_routes':
            route = tuple(sorted(map(int,rng.choice(x.shape[1],len(route),replace=False))))
        z = sign*feature(x,route)
        amplitude = float(np.mean(z*residual))
        if arm!='hand_compiler' and amplitude<=0:
            detail['status']='sign_conflict'
            continue
        detail.update(status='proposed',amplitude=sign*amplitude)
        out.append((route,sign*amplitude))
    return out,report


def evidence(net,batch,proposals,arm,seed):
    """Subtract a calibrated shell from candidate scores, then refit without shrinkage."""
    if not proposals:
        return [],{}
    x,y = batch
    r = y-net.compute(x)
    phi = np.column_stack([feature(x,k)*np.sign(a) for k,a in proposals])
    # Nuisance directions included in the covariance estimate, never installed.
    u = r[:,None]*np.column_stack([phi,x])
    mu = u.mean(0)
    centered = u-mu
    n,d = u.shape
    cov = centered.T@centered/(n*(n-1))
    scale = max(float(np.trace(cov)/d),1.e-12)
    shrink = 1. if arm=='sphere' else .20
    v = (1-shrink)*cov+shrink*scale*np.eye(d)
    precision = np.linalg.inv(v)
    test = (precision/np.sqrt(np.diag(precision)))[:,:len(proposals)]
    stats = mu@test
    rng = np.random.default_rng([seed,703])
    null = rng.choice([-1.,1.],size=(255,n))@(centered@test)/n
    cutoff = float(np.quantile(np.max(np.abs(null),axis=1),.95,method='higher'))
    excess = stats-cutoff
    keep = [int(j) for j in np.argsort(-stats) if arm=='unfiltered' or excess[j]>0]
    if arm=='unfiltered':
        keep = list(range(len(proposals)))
    return keep,dict(scores=stats.tolist(),threshold=cutoff,excess=excess.tolist(),
                     covariance=cov.tolist(),mean=mu.tolist(),shrinkage=shrink)


def revise(net,memory,discovery,ev,confirmation,arm,seed,screener=evidence):
    proposals,sc = propose(net,discovery,memory,arm,seed)
    keep,shell = screener(net,ev,proposals,arm,seed)
    x,y = confirmation
    # Fix the order and slot choices before reading confirmation labels.
    free = [int(i) for i in np.argsort(net.compute(ev[0],True).var(0)) if i not in memory]
    choices = list(zip(free[:2],keep[:2]))
    before = {k:v.clone() for k,v in net.state_dict().items()}
    old = net.compute(x)
    active,price = [],0.
    for slot,j in choices:
        route,a = proposals[j]
        net.install(slot,route,a)
        active.append(dict(slot=slot,route=route,amplitude=a))
        price += 2+len(route)*math.ceil(math.log2(x.shape[1]))+8
    if choices:
        price += math.log2(2*len(proposals)/.05)
    new = net.compute(x)
    old_mse = float(np.mean((y-old)**2))
    new_mse = float(np.mean((y-new)**2))
    gain = len(y)*.5*math.log2(max(old_mse,1.e-12)/max(new_mse,1.e-12))
    accepted = gain>price and bool(active)
    if accepted:
        for a in active:
            memory[a['slot']] = tuple(sorted(a['route']))
    else:
        net.load_state_dict(before)
        assert np.array_equal(net.compute(x),old)
    return dict(sc=sc,shell=shell,keep=keep,attempted=active,accepted=accepted,
                old=old_mse,new=new_mse,gain_bits=gain,price_bits=price)


def fit(train,arm,seed,*,screeners=None):
    torch.manual_seed(seed)
    net = Graph(train['warm'][0].shape[1])
    memory,history = {},[]
    batches = [train['warm']]
    for t,n in enumerate(STEPS):
        note = {}
        if t:
            j = t-1
            new = [train[f'{a}{j}'] for a in ('d','e','v')]
            if arm not in ('ordinary','double_steps'):
                note = revise(net,memory,*new,arm,seed+701*j,
                              screener=evidence if screeners is None else screeners[j])
            batches.extend(new)
        anchor = net.proj.detach().clone()
        losses,grads = gradient(net,batches,n*(2 if arm=='double_steps' else 1),
                                list(memory) if arm=='frozen_edits' else [])
        drift = (net.proj.detach()-anchor).flatten(1).norm(dim=1).tolist()
        history.append(dict(revision=note,loss=losses,grad=grads,drift=drift,
                            memory=dict(memory),params=sum(p.numel() for p in net.parameters())))
    return net,history
