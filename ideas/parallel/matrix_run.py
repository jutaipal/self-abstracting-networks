#!/usr/bin/env python3
"""Self-contained paired matrix experiment. Python 3.10+, NumPy, PyTorch. No downloads."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import signal
import sys
import time
import zipfile
from dataclasses import asdict, dataclass

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for variable in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
import torch

CORE = ('nested','independent','interaction','mixed')
TRANSFER = ('overlap','context')
SCALES = (0.45,1.0)
TESTS = (
    ('ind_pair','rot_pair'),
    ('plain','agree'),
    ('agree','agree_back'),
    ('label_blend','hybrid'),
)
START = {'smoke':20101,'pilot':21101,'discover':22101,'confirm':23101}
SIZE = {'smoke':1,'pilot':12,'discover':24,'confirm':80}
K = 8
STOP = False


@dataclass(frozen=True)
class Design:
    n:int
    width:int
    depth:int
    warm:int
    half:int
    cycles:int

    @property
    def steps(self):
        return self.warm + 2*self.half*self.cycles


def design(stage):
    if stage=='smoke':
        return Design(256,32,3,4,2,2)
    if stage=='pilot':
        return Design(512,64,3,32,8,4)
    return Design(2048,128,4,64,16,4)


def cells(stage):
    return [(rule,s) for rule in CORE+(TRANSFER if stage=='confirm' else ()) for s in SCALES]


def rng(seed, stream):
    return np.random.default_rng([seed, stream, 7283])


def bits(number,d):
    return (((number[...,None] >> np.arange(d))&1)*2.-1.).astype('float32')


def latent(seed,n):
    """Stratify on eight bits. Disjoint full states by construction, including probes."""
    g = rng(seed,0)
    pool = np.stack([g.permutation(256) for _ in range(256)])
    pos = 0
    sets = []
    for m in (n,max(256,n//4),n):
        width = m//256
        a = np.repeat(np.arange(256),width)
        b = pool[:,pos:pos+width].ravel()
        pos += width
        sets.append(bits(g.permutation(a+256*b),16))
    return sets,pool[:,pos:]


def indices(rule):
    if rule in ('nested','mixed'):
        return (0,1,2,3)
    if rule=='overlap':
        return (1,2,3,4)
    return (2,3,4,5)


def target(z,rule):
    a = ((z[:,0]>0)&(z[:,1]>0)).astype('float32')
    r = (z[:,indices(rule)]>0).all(axis=1).astype('float32')
    u = z[:,0]*z[:,1]
    y = 2*(a-.25)-3*(r-.0625)
    if rule=='interaction':
        y = u*(1-2*r)
    elif rule=='mixed':
        y += .85*np.tanh(z[:,4]+.7*z[:,5]-.45*z[:,8]) + .4*z[:,6]*z[:,7]
    elif rule=='context':
        y = .8*z[:,6]*z[:,7] + (1.-2*r)*np.tanh(z[:,0]+.65*z[:,8]+.5*z[:,9])
    elif rule=='overlap':
        y += .55*z[:,0]*z[:,8]
    elif rule not in CORE:
        raise ValueError(rule)
    return y, r>0


def dataset(seed,rule,scale,cfg,device):
    states, pool = latent(seed,cfg.n)
    g = rng(seed,1)
    d = cfg.width
    rotation = np.linalg.qr(g.normal(size=(d,d)))[0].astype('float32')
    def tensor(x):
        return torch.as_tensor(x,dtype=torch.float32,device=device)
    def encode(s,noise):
        return tensor(np.column_stack((s,noise*scale))@rotation)
    train,val,test = states
    inputs = [encode(s,g.standard_normal((len(s),d-16),dtype=np.float32)) for s in states]
    y,yv,yt = [target(s,rule)[0] for s in states]
    y = tensor(y+.35*g.normal(size=len(y)))
    yv = tensor(yv+.35*g.normal(size=len(yv)))
    # Force the last literal on and off. Exclude any full state used in the other splits.
    idx = indices(rule)
    last = 1<<idx[-1]
    prefixes = [i for i in range(256) if all(i & (1<<j) for j in idx)]
    aa,bb = [],[]
    per = min(64,cfg.n//32)
    for i in prefixes:
        off = i-last
        common = np.intersect1d(pool[i],pool[off])
        suffix = g.choice(common,per,replace=False)
        aa.extend(off+256*suffix)
        bb.extend(i+256*suffix)
    s0,s1 = bits(np.array(aa),16),bits(np.array(bb),16)
    noise = g.standard_normal((len(s0),d-16),dtype=np.float32)
    delta = target(s1,rule)[0]-target(s0,rule)[0]
    fit = (inputs[0],y,inputs[1],yv)
    score = (inputs[2],tensor(yt),tensor(target(test,rule)[1]).bool(),
             encode(s0,noise),encode(s1,noise),tensor(delta))
    return fit,score


def init(seed,cfg,device):
    g = rng(seed,7)
    weights = []
    for i in range(cfg.depth+1):
        m = 1 if i==cfg.depth else cfg.width
        w = g.standard_normal((2,cfg.width,m),dtype=np.float32)*math.sqrt((1 if m==1 else 2)/cfg.width)
        weights += [torch.as_tensor(w,device=device),torch.zeros((2,1,m),device=device)]
    q = torch.as_tensor(np.linalg.qr(g.normal(size=(cfg.width,cfg.width)))[0],
                        device=device,dtype=torch.float32)
    return weights,q


def forward(x,w):
    for j in range(0,len(w),2):
        x = torch.baddbmm(w[j+1], x, w[j])
        if j+2<len(w):
            x = x.relu()
    return x.squeeze(-1)


def train(x,y,w,steps,lr):
    """Independent full-batch Adam per replica. Restart moments at a phase boundary."""
    w = [p.detach().clone().requires_grad_(True) for p in w]
    opt = torch.optim.Adam(w,lr=lr,foreach=False)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pred = forward(x,w)
        ((pred-y).square().mean(dim=1).sum()*.5).backward()
        opt.step()
    return [p.detach() for p in w]


def centre(z):
    return z-z.mean(dim=0,keepdim=True)


def statistics(x,f):
    h = centre(x)
    u = f-f.mean()
    phi = torch.stack((u,u.square()-u.square().mean()),1)
    phi = phi/phi.square().mean(0).clamp_min(1.e-8).sqrt()
    a = h.T@phi/len(x)
    b = h.T@(h*phi[:,0:1])/len(x)
    norm = lambda m:m/m.square().sum().clamp_min(1.e-12).sqrt()
    return norm(a),norm(b)


def matrix_views(x,y,fa,fb,q):
    """No validation, evaluation or hidden group information."""
    h = centre(x)
    a,b = statistics(x,fa)
    u,v = statistics(x,fb)
    p,r = statistics(x,y)
    second = b@b.T
    first = a@a.T
    left = first+second
    right = u@u.T+v@v.T
    direct = p@p.T+r@r.T
    shared = (a@u.T+u@a.T+b@v.T+v@b.T)*.5
    # Batched eigenvectors, descending *signed* eigenvalue for the agreement matrix.
    names = ['pca','second','joint','agree','label','peer']
    m = torch.stack([h.T@h,second,left,shared,direct,right])
    _,e = torch.linalg.eigh(.5*(m+m.transpose(-1,-2)))
    result = {name:e[i,:,-K:] for i,name in enumerate(names)}
    # Match K by filling out the span of the two moments with input PCs.
    result['first'] = torch.linalg.qr(torch.cat((a,result['pca'].flip(1)),1),mode='reduced')[0][:,:K]
    result['random'] = q[:,:K]
    # Invariant to choosing different signs or rotations inside a subspace.
    overlap = (result['joint'].T@result['peer']).square().sum()/K
    return result,overlap


def quad(x,y,z,basis):
    """Read out all monomials up to degree two in the chosen subspace."""
    i,j = torch.triu_indices(K,K,device=x.device)
    def features(h):
        return torch.cat([h,h[:,i]*h[:,j]],1)
    mu = x.mean(0)
    a = (x-mu)@basis
    sig = a.square().mean(0).clamp_min(1.e-8).sqrt()
    f = features(a/sig)
    avg = f.mean(0)
    f = f-avg
    reg = .03*len(x)*torch.eye(f.shape[1],device=x.device)
    coef = torch.linalg.solve(f.T@f+reg, f.T@(y-y.mean()))
    return y.mean()+(features(((z-mu)@basis)/sig)-avg)@coef


def blend(a,b,validation):
    n = len(validation)
    d = (b-a)[:n]
    weight = (d@(validation-a[:n])/(d@d).clamp_min(1.e-9)).clamp(0.,1.)
    return a+weight*(b-a),weight


ARMS = ('plain','peer','rotated','random','shrink','pca','first','second','joint',
        'agree','label','late','back','agree_back')


def project(first,bases,final):
    """Output new matrices. Apply no intervention to plain, peer or rotated replicas."""
    keys = ['random','shrink','pca','first','second','joint','agree','label','agree_back']
    if final:
        keys.append('late')
    ix = [ARMS.index(k) for k in keys]
    maps = torch.stack([bases['agree' if k in ('late','agree_back') else
                              'random' if k=='shrink' else k] for k in keys])
    tmp = first[ix]
    kept = maps@(maps.transpose(-1,-2)@tmp)
    kept[1].zero_()
    first[ix] = (tmp+kept)*.5



BANDS = tuple('bands_'+str(k) for k in range(2,9))
LINEAR = ('group_mean','least_squares')


def alternating(h,response,query,nvalid):
    """Vectorised second route. Only the alignment check uses validation features."""
    weak = (response<0).to(h.dtype)
    weak = weak-weak.mean()
    mean = h.T@weak
    inverse = torch.linalg.solve(h.T@h,h.T)
    coeff = inverse@weak
    w = coeff[:,None].expand(-1,len(BANDS))
    k = torch.arange(2,9,dtype=h.dtype,device=h.device)
    def standardise(u):
        rms2 = (h@u).square().mean(0)
        return (k/rms2.clamp_min(1.e-12)).sqrt(),rms2
    def nearest(counts):
        return torch.minimum(counts.round().clamp_min(0),k)
    for _ in range(8):
        scale,_ = standardise(w)
        counts = ((h@w)*scale+k)*.5
        w = inverse@(2*nearest(counts)-k)
    scale,rms2 = standardise(w)
    counts = ((query[:nvalid]@w)*scale+k)*.5
    gaps = (counts-nearest(counts)).square().mean(0).sqrt()
    gaps = torch.where(rms2<1.e-12,1.,gaps)
    # Fit all two-level readouts simultaneously, learning thresholds on training rows.
    directions = torch.cat((mean[:,None],coeff[:,None],w),1)
    vals,ix = torch.sort(h@directions,dim=0)
    sums = response[ix].cumsum(0)
    n = len(h)
    j = torch.arange(8,n-7,device=h.device)
    a = sums[j-1]
    b = sums[-1]-a
    costs = a.square()/j[:,None]+b.square()/(n-j[:,None])
    costs = costs.masked_fill(vals[j-1]>=vals[j],-torch.inf)
    best,pos = costs.max(0)
    col = torch.arange(len(best),device=h.device)
    cut = j[pos]
    mid = (vals[cut-1,col]+vals[cut,col])*.5
    answer = torch.where(query@directions<mid,a[pos,col]/cut,b[pos,col]/(n-cut))
    return torch.where(torch.isfinite(best),answer,response.mean()),gaps


def feedback_maps(x, y, warm, z, nvalid):
    """Post-pilot diagnostic models only. No change to the planned comparisons."""
    mean = x.mean(0)
    h = x-mean
    query = z-mean
    def carrier(response):
        mat = (h.T*(response-response.mean()))@h/len(h)
        weights,vecs = torch.linalg.eigh(.5*(mat+mat.T))
        def sign(a):
            s = ((a@vecs[:,[0,-1]]).square()*weights[[0,-1]]).sum(1)
            return torch.where(s>=0,1.,-1.)
        return sign(h),sign(query)
    def split(signal, response):
        # Minimise residual sum of squares across one-dimensional two-level splits.
        centered = signal-signal.mean()
        v = h.T@centered/len(h)
        proj = h@v - h.square().sum(1)*centered/len(h)
        vals,ix = torch.sort(proj)
        sums = response[ix].cumsum(0)
        n = len(h)
        counts = torch.arange(8,n-7,device=h.device)
        left = sums[counts-1]
        right = sums[-1]-left
        objective = left.square()/counts+right.square()/(n-counts)
        objective = objective.masked_fill(vals[counts-1]>=vals[counts],-torch.inf)
        j = counts[objective.argmax()]
        threshold = (vals[j]+vals[j-1])*.5
        answer = torch.where(query@v<threshold,sums[j-1]/j,(sums[-1]-sums[j-1])/(n-j))
        return torch.where(torch.isfinite(objective.max()),answer,response.mean())
    g,gt = carrier(y)
    w,wt = carrier(warm)
    pred,gaps = alternating(h,y*g,query,nvalid)
    extra = dict(zip(LINEAR+BANDS,(pred*gt[:,None]).T))
    return {**extra,'carrier':gt,'flip_label':gt*split(y*g,y*g),
            'flip_warm':wt*split(warm*w,warm*w),
            'flip_mixed':wt*split(y*w,y*w),
            'flip_energy':gt*split((y-g).square(),y*g),
            'additive':gt+split(y-g,y-g)},gaps


def validation_pick(result, names, yv, gaps=None):
    predictions = torch.stack([result[name] for name in names])
    error = (predictions[:,:len(yv)]-yv).square().mean(1)
    if gaps is not None:
        error[-len(BANDS):].masked_fill_(gaps>=.10,torch.inf)
    which = error.argmin()
    return predictions[which],which


MENU = ('plain','ind_pair','agree','label','hybrid','quad_label')
EXTRAS = ('carrier','flip_label','flip_warm','flip_mixed','flip_energy','additive')


CONTINUOUS = MENU+EXTRAS+LINEAR
FULL = CONTINUOUS+BANDS
N_ARMS = 49


def fit(data, queries, cfg, seed):
    x,y,xv,yv = data
    w,q = init(seed,cfg,x.device)
    z = torch.cat((xv,*queries))
    # Keep the rotated model in its coordinates for the whole run.
    triple = [torch.cat((p,p[:1]),0) for p in w]
    triple[0][2] = q.T@w[0][0]
    xx = torch.stack([x,x,x@q])
    init_pred = forward(xx,triple)
    initial_gap = (init_pred[0]-init_pred[2]).abs().max()
    triple = train(xx,y,triple,cfg.warm,.004)
    pred = forward(xx,triple)
    bases,overlap = matrix_views(x,y,pred[0],pred[1],q)
    w = [torch.cat((p,p[:1].expand(len(ARMS)-3,-1,-1))) for p in triple]
    xx = x.unsqueeze(0).expand(len(ARMS),-1,-1).clone()
    xx[2] = x@q
    for cycle in range(cfg.cycles):
        before = [u[-2:].clone() for u in w]
        w = train(xx,y,w,cfg.half*2,.002)
        for par,old in zip(w,before):
            par[-2:].lerp_(old,.5)
        project(w[0],bases,cycle+1==cfg.cycles)
    w[0][2] = q@w[0][2]
    all_pred = forward(z[None].expand(len(ARMS),-1,-1),w)
    result = {k:v for k,v in zip(ARMS,all_pred)}
    result['rot_pair'] = (result['plain']+result['rotated'])*.5
    result['ind_pair'] = (result['plain']+result['peer'])*.5
    averaged = [(u[:1]+u[2:3])*.5 for u in w]
    result['weight_mean'] = forward(z[None],averaged)[0]
    # Extended single-network control with exactly the pair's total number of Adam steps.
    extra = train(x[None],y,[p[:1] for p in w],cfg.steps,.002)
    result['long'] = forward(z[None],extra)[0]
    for name in ('pca','first','second','joint','agree','label','random'):
        result['quad_'+name] = quad(x,y,z,bases[name])
    result['hybrid'],wa = blend(result['agree_back'],result['quad_agree'],yv)
    result['label_blend'],wb = blend(result['ind_pair'],result['quad_label'],yv)
    result['agree_blend'],wc = blend(result['ind_pair'],result['quad_agree'],yv)
    result['plain_blend'],wd = blend(result['plain'],result['quad_label'],yv)
    alternatives,gaps = feedback_maps(x,y,pred[0],z,len(yv))
    result.update(alternatives)
    result['menu'],before = validation_pick(result,MENU,yv)
    result['expanded'],after = validation_pick(result,MENU+EXTRAS,yv)
    result['linear_menu'],lin = validation_pick(result,CONTINUOUS,yv)
    result['band_menu'],bank = validation_pick(result,FULL,yv)
    result['checked_menu'],guard = validation_pick(result,FULL,yv,gaps)
    diagnostics = torch.stack([initial_gap,overlap,wa,wb,wc,wd,(pred[0]-pred[1]).square().mean(),
                               before.float(),after.float(),lin.float(),bank.float(),guard.float(),*gaps])
    return result,diagnostics


def trial(seed,rule,scale,cfg,device):
    data,score = dataset(seed,rule,scale,cfg,device)
    xt,yt,rare,x0,x1,delta = score
    outputs,diag = fit(data,(xt,x0,x1),cfg,seed)
    pred = torch.stack(list(outputs.values()))
    valid,held,off,on = pred.split([len(data[3]),len(yt),len(delta),len(delta)],1)
    err = (held-yt).square()
    change = on-off
    metrics = {'mse':err.mean(1),'rare':err[:,rare].mean(1),'common':err[:,~rare].mean(1),
               'effect':(change-delta).square().mean(1)/delta.square().mean(),
               'gain':(change@delta)/(delta@delta),
               'sign':((change*delta)>0).float().mean(1),
               'valid':(valid-data[3]).square().mean(1)}
    values = torch.stack(list(metrics.values()),1).cpu().numpy()
    diag = diag.cpu().numpy()
    if not np.isfinite(values).all() or not np.isfinite(diag).all():
        raise FloatingPointError('Nonfinite trial, leaving this cell incomplete')
    if diag[0]>.001:
        raise ValueError('Initial rotation failed to preserve the network')
    diagnostics = dict(zip(['init_gap','subspace_overlap','hybrid_weight','label_weight',
                            'agree_weight','plain_weight','warm_disagreement','menu_index','expanded_index',
                            'linear_index','band_index','checked_index',*['gap_'+str(k) for k in range(2,9)]],
                           map(float,diag),strict=True))
    if len(outputs)!=N_ARMS:
        raise ValueError('Unexpected number of methods')
    return dict(seed=seed,rule=rule,scale=scale,diagnostics=diagnostics,
                scores={key:dict(zip(metrics,map(float,v))) for key,v in zip(outputs,values)})


def ordered(stage):
    for seed in range(START[stage],START[stage]+SIZE[stage]):
        settings = cells(stage)
        for ix in rng(seed,19).permutation(len(settings)):
            yield seed,*settings[ix]


def complete_panels(records,stage):
    required = set(cells(stage))
    grouped = {}
    for r in records:
        key = (r['rule'],r['scale'])
        panel = grouped.setdefault(r['seed'],{})
        if key in panel:
            raise ValueError('Duplicate result in a panel')
        panel[key] = r
    return [grouped[s] for s in sorted(grouped) if set(grouped[s])==required]


def paired_p(x):
    """Two-sided paired randomisation on complete seeds. Exact for small n."""
    if not np.isfinite(x).all() or not len(x):
        raise ValueError('Bad paired data')
    obs = abs(x.sum())-1.e-12
    if len(x)<=16:
        signs = 2*((np.arange(1<<len(x))[:,None]>>np.arange(len(x)))&1)-1
        return float(np.mean(abs(signs@x)>=obs))
    g = np.random.default_rng(5808)
    count = 0
    for _ in range(20):
        signs = g.integers(0,2,size=(5000,len(x)),dtype=np.int8)*2-1
        count += int(np.sum(abs(signs@x)>=obs))
    return (1+count)/100001


def holm(ps):
    order = np.argsort(ps)
    result = np.empty(len(ps))
    result[order] = np.minimum(1.,np.maximum.accumulate(
        np.asarray(ps)[order]*np.arange(len(ps),0,-1)))
    return result


def tsv(rows):
    if not rows:
        return ''
    f = io.StringIO()
    out = csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
    return f.getvalue()


def tables(records,stage):
    """No interim confirmation contrasts. Complete panel means use a fixed cell order."""
    panels = complete_panels(records,stage)
    n = len(panels)
    if not n or (stage=='confirm' and n<SIZE[stage]):
        return {}
    metrics = ('mse','rare','common','effect','gain','sign','valid')
    arms = list(records[0]['scores'])
    scores = np.array([[[[p[c]['scores'][a][k] for k in metrics] for a in arms]
                        for c in cells(stage)] for p in panels],dtype=np.float64)
    groups = {'core':list(range(len(CORE)*len(SCALES)))}
    if stage=='confirm':
        groups['transfer'] = list(range(len(CORE)*len(SCALES),len(cells(stage))))
    for j,(rule,scale) in enumerate(cells(stage)):
        groups[rule+'_'+str(scale)]=[j]
    means = []
    for key,idx in groups.items():
        block = scores[:,idx].mean(axis=1)
        for i,a in enumerate(arms):
            val = block[:,i]
            means.append(dict(group=key,arm=a,seeds=n,**dict(zip(metrics,val.mean(0))),
                         se_mse=val[:,0].std(ddof=1)/math.sqrt(n) if n>1 else ''))
    results = {'means.tsv':tsv(means)}
    if n<2:
        return results
    pooled = scores[:,groups['core']].mean(axis=1)
    draw = np.random.default_rng(4443).integers(n,size=(20000,n))
    secondary = [('plain',a) for a in arms if a!='plain' and ('plain',a) not in TESTS]
    secondary += [('label','agree'),('agree_blend','hybrid'),('quad_label','quad_agree'),
                  ('label_blend','agree_blend'),('plain_blend','label_blend'),
                  ('ind_pair','weight_mean'),('late','agree'),('back','agree_back'),
                  ('menu','expanded'),('expanded','linear_menu'),('linear_menu','band_menu'),
                  ('linear_menu','checked_menu'),('band_menu','checked_menu'),('carrier','flip_label'),('additive','flip_label'),
                  ('flip_energy','flip_label'),('flip_label','flip_mixed'),('flip_label','flip_warm')]
    primary,extras = [],[]
    for ref,method in list(TESTS)+secondary:
        diff = pooled[:,arms.index(ref)]-pooled[:,arms.index(method)]
        row = dict(reference=ref,candidate=method,n=n,
                   wins=int((diff[:,0]>0).sum()),losses=int((diff[:,0]<0).sum()))
        for k in ('mse','rare','effect'):
            x = diff[:,metrics.index(k)]
            boots = x[draw].mean(axis=1)
            low,high = np.quantile(boots,[.025,.975])
            row[k+'_reduction'] = float(x.mean())
            row[k+'_lo'],row[k+'_hi'] = float(low),float(high)
        if (ref,method) in TESTS:
            row['effect_worsening_upper'] = -float(np.quantile(boots,.05/len(TESTS)))
            row['p'] = paired_p(diff[:,0])
            primary.append(row)
        else:
            extras.append(row)
    for r,adjusted in zip(primary,holm([r['p'] for r in primary])):
        r['holm'] = adjusted
        r['confirmed'] = ('exploratory' if stage!='confirm' else
                          bool(r['mse_reduction']>0 and adjusted<.05 and
                               r['effect_worsening_upper']<.05))
    results.update({'primary.tsv':tsv(primary),'exploratory.tsv':tsv(extras)})
    return results


def raw(records):
    return {'scores.tsv':tsv([dict(seed=r['seed'],rule=r['rule'],scale=r['scale'],
                                  arm=a,**values) for r in records for a,values in r['scores'].items()]),
            'diagnostics.tsv':tsv([dict(seed=r['seed'],rule=r['rule'],scale=r['scale'],
                                  seconds=r['seconds'],**r['diagnostics']) for r in records])}


def atomic(path,content):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_bytes(content)
    tmp.replace(path)


def manifest(stage,device):
    return dict(protocol=3,menu=list(MENU),expanded=list(MENU+EXTRAS),
                linear_menu=list(CONTINUOUS),band_and_checked=list(FULL),arms=N_ARMS,stage=stage,design=asdict(design(stage)),
                first_seed=START[stage],panel_count=SIZE[stage],cells=[list(v) for v in cells(stage)],
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                device=device,model=torch.cuda.get_device_name() if device=='cuda' else platform.machine(),
                cuda=torch.version.cuda if device=='cuda' else None,tests=[list(v) for v in TESTS])


def stamp(stage,device,root,report_only=False):
    folder = root/stage
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/'manifest.json'
    if report_only and not path.exists():
        raise FileNotFoundError('No run in '+str(folder))
    if path.exists():
        saved = json.loads(path.read_text())
        if report_only:
            if saved['script_sha256']!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
                raise ValueError('Use the original script to report these results.')
            return saved
        if saved!=manifest(stage,device):
            raise ValueError('Run configuration changed. Use the original environment or a new --out folder.')
        return saved
    data = manifest(stage,device)
    if any(folder.glob('cell*.json')):
        raise ValueError('Existing cells lack their manifest. Choose a new directory.')
    atomic(path,json.dumps(data,indent=2).encode())
    return data


def file_for(folder,job):
    seed,rule,scale=job
    return folder/f'cell_{seed}_{rule}_{scale}.json'


def read_cell(path,job):
    r = json.loads(path.read_text())
    if (r['seed'],r['rule'],r['scale'])!=job or len(r['scores'])!=N_ARMS:
        raise ValueError('Inconsistent trial in '+str(path))
    if not all(math.isfinite(v) for a in r['scores'].values() for v in a.values()):
        raise ValueError('Invalid scores in '+str(path))
    return r


def package(root,states):
    tmp = root/'matrix_results.tmp'
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(Path(__file__),'matrix_run.py')
        for stage,(meta,records) in states.items():
            folder = root/stage
            z.writestr(stage+'/manifest.json',json.dumps(meta,indent=2))
            done = len(complete_panels(records,stage))
            z.writestr(stage+'/progress.txt',f'{done}/{SIZE[stage]} complete panels, {len(records)} cells\n')
            # Withhold all partial confirmation metrics to prevent optional stopping.
            if stage=='confirm' and done<SIZE[stage]:
                continue
            files = {**raw(records),**tables(records,stage)}
            for filename,content in files.items():
                z.writestr(stage+'/'+filename,content)
                atomic(folder/filename,content.encode())
    tmp.replace(root/'matrix_results.zip')


def interrupt(*_):
    global STOP
    if STOP:
        raise KeyboardInterrupt()
    STOP = True
    print('\nFinishing this cell and saving. Press Ctrl-C again for immediate interruption.',flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=(*SIZE,'suite'),default='suite')
    ap.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    ap.add_argument('--out',type=Path,default=Path('matrix3060'))
    ap.add_argument('--hours',type=float,default=0.,help='0 runs to fixed completion. A new invocation gets a fresh budget.')
    ap.add_argument('--max-cells',type=int,default=0,help='Pause after this many new full cells, 0 for all.')
    ap.add_argument('--report-only',action='store_true')
    args = ap.parse_args()
    if args.hours<0 or not math.isfinite(args.hours) or args.max_cells<0:
        ap.error('Invalid run budget')
    if not args.report_only and args.device=='cuda' and not torch.cuda.is_available():
        ap.error('The active Python has no available CUDA GPU. Use a CUDA PyTorch environment or --device cpu.')
    torch.set_num_threads(1)
    if args.device=='cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
    root = args.out
    root.mkdir(parents=True,exist_ok=True)
    if os.name=='posix':
        import fcntl
        lock = (root/'.run.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stages = ['smoke','discover','confirm'] if args.stage=='suite' else [args.stage]
    states = {}
    signal.signal(signal.SIGINT,interrupt)
    started = time.perf_counter()
    deadline = started+3600*args.hours if args.hours else math.inf
    nnew = 0
    for stage in stages:
        if args.report_only and not (root/stage/'manifest.json').exists():
            continue
        meta = stamp(stage,args.device,root,args.report_only)
        jobs = list(ordered(stage))
        records = []
        pending = []
        for job in jobs:
            path = file_for(root/stage,job)
            if path.exists():
                records.append(read_cell(path,job))
            else:
                pending.append(job)
        states[stage]=(meta,records)
        print(f"{stage}: {len(records)}/{len(jobs)} saved  {meta['model']}",flush=True)
        if not args.report_only:
            last = time.perf_counter()
            for job in pending:
                t = time.perf_counter()
                if STOP or t>=deadline or (args.max_cells and nnew>=args.max_cells):
                    break
                r = trial(*job,design(stage),args.device)
                r['seconds'] = time.perf_counter()-t
                atomic(file_for(root/stage,job),json.dumps(r,allow_nan=False).encode())
                records.append(r)
                nnew += 1
                n = len(records)
                now = time.perf_counter()
                eta = np.median([v['seconds'] for v in records[-24:]])*(len(jobs)-n)
                print(f'{stage:8} {n:4}/{len(jobs)}  {100*n/len(jobs):5.1f}%  '
                      f'{job[0]} {job[1]:11} {job[2]:4.2f}  {r["seconds"]:.2f}s  '
                      f'stage ETA {eta/60:.1f} min',flush=True)
                if now-last>=300 or n==1:
                    package(root,states)
                    last = time.perf_counter()
        if not args.report_only and len(records)<len(jobs):
            print('Paused. Repeat the same command to resume. Keep the entire output folder.')
            break
    if not states:
        ap.error('No results for the requested stage and output directory')
    package(root,states)
    print('Results:',root/'matrix_results.zip',flush=True)


if __name__=='__main__':
    main()
