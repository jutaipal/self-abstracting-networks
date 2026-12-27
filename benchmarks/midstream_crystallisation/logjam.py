"""Noisy two-rule extension of fog_escape. No truth or test pairs enter any fit."""
import csv
from pathlib import Path
import numpy as np
import networkx as nx
try:
    from autoseed_graph import graph_motifs as ag
except ModuleNotFoundError as exc:
    if exc.name != 'autoseed_graph':
        raise
    import graph_motifs as ag  # pinned standalone module, see LOGJAM.md
import fog_escape as f
import plumber as p

GROUP = np.arange(32)//8
CROSS = GROUP[:,None]!=GROUP
LR = .18
FORK,END = f.FORK,f.END
OUT = Path('logjams')
PHASES = {'mine':(87101,48),'calibrate':(87201,48),'evaluate':(87301,64)}


def world(seed,kind='shared',mask=False):
    w,check,test,_,_,_ = f.world(seed,'shared')
    rng,noise,init,flip = map(np.random.default_rng,np.random.SeedSequence([seed,812]).spawn(4))
    def factor():
        return np.vstack([np.linalg.qr(rng.normal(size=(8,2)))[0] for _ in range(4)])*np.sqrt(8)
    truth = (factor()*[1.,.75])@factor().T
    y = truth+noise.normal(0,.35,truth.shape)
    if kind=='scramble':
        signs = flip.choice([-1.,1.],(4,4))
        np.fill_diagonal(signs,1.)
        y[~test] *= signs[GROUP[:,None],GROUP][~test]
    else:
        assert kind=='shared'
    if mask:
        y[test] = np.nan
    start = init.normal(0,.12,(2,32,2))
    return (w,np.where(w>0,y,0.),start),(check,np.where(check,y,0.)),(test,truth)


def rates(steps,arm):
    # run_wormhole_bakeoff.build_arm_schedule, with plain GD and ridge here.
    t = np.arange(steps)/(steps-1)
    phase = (t/.8)*6*np.pi
    s = np.sin(phase)**2
    if arm=='wave':
        raw = np.where(t<.8,.25+2.25*np.array([s,np.cos(phase)**2]),.70)
    elif arm=='scalar':
        raw = np.tile(np.where(t<.8,.20+2.80*(1-(t/.8)**2)*s**2,.50),(2,1))
    else:
        raw = np.ones((2,steps))
    r = LR*raw/raw.mean(axis=1,keepdims=True)
    np.testing.assert_allclose(r.sum(axis=1),LR*steps)
    return r


def predict(state):
    u,v = state
    return u@v.swapaxes(-1,-2)


def loss(state,w,y):
    return .5*((w*(y-predict(state))**2).sum(axis=(-2,-1))+p.L*(state**2).sum(axis=(0,-2,-1)))


def train(state,w,y,schedule):
    u,v = state
    for a,b in schedule.swapaxes(0,1):
        g = w*(y-u@v.swapaxes(-1,-2))
        u,v = u+a*(g@v-p.L*u),v+b*(g.swapaxes(-1,-2)@u-p.L*v)
    assert np.isfinite(u).all() and np.isfinite(v).all()
    return np.stack([u,v])


def rotate(state,w,y,j):
    # Both sides of the same context move together. Preserve every within-block prediction.
    u,v = state
    a,b = GROUP==j,GROUP!=j
    m = w*y
    h = u[a].T@m[a][:,b]@v[b]+v[a].T@m[b][:,a].T@u[b]
    left,_,right = np.linalg.svd(h)
    z = state.copy()
    z[:,a] = z[:,a]@(left@right)
    np.testing.assert_allclose(predict(z)[~CROSS],predict(state)[~CROSS],atol=1e-12)
    return z


def graph_features(state,w,y):
    err = (predict(state)-y)**2*(w>0)
    block = err.reshape(4,8,4,8).sum((1,3))/8
    np.fill_diagonal(block,0)
    G = nx.DiGraph()
    for i in range(4):
        for j in range(4):
            if i!=j:
                G.add_edge(i,j,hot=1+int(block[i,j]>.8**2))
    counts = []
    for j in range(4):
        nx.set_node_attributes(G,{i:int(i==j) for i in G},'root')
        c,labs = ag.count_fragments(G,3,label='root',edge_label='hot')
        assert labs==[0,1]
        c = {k:v for k,v in c.items() if sum(k[0])==1}
        assert sum(c.values())==3
        counts.append(c)
    return counts,block.sum(0)+block.sum(1)


def checkpoint(data):
    w,y,start = data
    assert np.all(y[w==0]==0)
    early = train(start,w,y,rates(316,'gd'))
    state = train(early,w,y,rates(FORK-316,'gd'))
    progress = 1-loss(state,w,y)/loss(early,w,y)
    counts,residual = graph_features(state,w,y)
    sites = np.stack([rotate(state,w,y,j) for j in range(4)],axis=1)
    return state,sites,counts,residual,progress


def score(pred,validation):
    check,labels = validation
    return ((pred[...,check]-labels[check])**2).mean(-1)


def discovery(seed):
    data,validation,_ = world(seed)
    state,sites,counts,residual,progress = checkpoint(data)
    val = score(predict(state),validation)
    trial = train(np.concatenate([state[:,None],sites],axis=1),*data[:2],rates(100,'gd'))
    scores = score(predict(trial),validation)
    return progress,val,scores[0]-scores[1:],counts,residual


def name(key):
    # Canonical order of the two nonroots followed by the root, omit diagonal.
    assert key[0]==(0,0,1)
    return ''.join(str(i-1) for i in key[1] if i)


def mine():
    OUT.mkdir(exist_ok=True)
    samples = {}
    for phase in ('mine','calibrate'):
        first,n = PHASES[phase]
        samples[phase] = [discovery(s) for s in range(first,first+n)]
    keys = sorted({k for _,_,_,cs,_ in samples['mine'] for c in cs for k in c})
    def matrix(cs):
        return np.array([[c.get(k,0) for k in keys] for c in cs])
    with (OUT/'discovery.tsv').open('w') as h:
        writer = csv.writer(h,delimiter='\t',lineterminator='\n')
        writer.writerow(['phase','seed','site','progress','validation','val_gain','residual',*map(name,keys)])
        for phase,rows in samples.items():
            for s,(pr,val,gain,cs,res) in enumerate(rows,PHASES[phase][0]):
                for j,row in enumerate(matrix(cs)):
                    writer.writerow([phase,s,j,pr,val,gain[j],res[j],*row])
    stable = [x for x in samples['mine'] if x[0]<=.05]
    bad = np.array([x[1]>.8 for x in stable])
    X = np.array([matrix(x[3]).mean(0) for x in stable])
    print('slow, high-error, low-error, candidates',len(X),sum(bad),sum(~bad),len(keys))
    assert 0<sum(bad)<len(X)
    def effect(z):
        return z@X/sum(bad)-(1-z)@X/sum(~bad)
    enrich = effect(bad.astype(float))
    rng = np.random.default_rng(87400)
    null = effect(np.stack([rng.permutation(bad) for _ in range(1999)]).astype(float))
    prob = (1+(null.max(1)[:,None]>=enrich).sum(0))/2000
    peaks = dict(ag.local_maxima(dict(zip(keys,enrich)),min_score=1e-9))
    # Independent treatment contrast for each motif. Penalise low support.
    gains = np.stack([x[2] for x in samples['calibrate']])
    C = np.stack([matrix(x[3]) for x in samples['calibrate']])
    contrast = (C*(gains-gains.mean(1,keepdims=True))[:,:,None]).sum((0,1))/(C.sum((0,1))+4)
    weights = {}
    with (OUT/'motifs.tsv').open('w') as h:
        writer = csv.writer(h,delimiter='\t',lineterminator='\n')
        writer.writerow('motif worlds high low delta maxT_p peak calibration_count relative_gain weight'.split())
        for i,k in enumerate(keys):
            support = sum(X[:,i]>0)
            val = max(0.,contrast[i]) if k in peaks and support>=4 else 0.
            if val:
                weights[k] = val
            writer.writerow([name(k),support,X[bad,i].mean(),X[~bad,i].mean(),enrich[i],
                             prob[i],int(k in peaks),C[:,:,i].sum(),contrast[i],val])
    print('weights',{name(k):v for k,v in weights.items()})
    return weights


if __name__=='__main__':
    mine()
