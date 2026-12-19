"""Alternating waking training and temporary replay. No writes to the source checkout."""
import argparse
import csv
import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[name] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get('IDEAS_BASE',HERE.parent/'ideas'/'competition'))
if not (BASE/'compile_rules.py').exists():
    BASE = HERE/'base'
if not (BASE/'compile_rules.py').exists():
    raise SystemExit('Run python fetch_base.py once or set IDEAS_BASE to the competition folder.')
sys.path.insert(0,str(BASE))
import deep
import settle
import sleep as sl
from compile_rules import compile_rules

TASKS = ('nested','mixed','smooth')
HEAT = np.arange(4)*.10
SCHEDULE = dict(cold=np.zeros(4),up=HEAT,down=HEAT[::-1],
                flat=np.full(4,np.sqrt(np.mean(HEAT**2))))


def data(seed,task):
    """All configurations get the same input rows. Two label-preserving ID changes."""
    rng = np.random.default_rng([seed,88])
    bits = np.array(list(itertools.product((-1.,1.),repeat=8)))
    parity = bits.prod(axis=1)
    fit = rng.permutation(bits[parity>0])
    held = rng.permutation(bits[parity<0])
    # Exactly 32 independent validation states. Balance the split on the first four bits.
    val, test = [],[]
    for head in np.unique(held[:,:4],axis=0):
        rows = held[(held[:,:4]==head).all(1)]
        val.extend(rows[:2])
        test.extend(rows[2:])
    val,test = np.array(val),np.array(test)
    def target(s):
        parent = (s[:,:2]>0).all(1)-.25
        child = (s[:,:4]>0).all(1)-.0625
        # Shared nested component plus a distributed effect outside the two-rule family.
        smooth = np.tanh((s[:,4]+.65*s[:,5]-.45*s[:,6]+.4*s[:,7])*.85)
        if task=='nested':
            return 2*parent-3*child
        if task=='mixed':
            return 2*parent-3*child+1.15*smooth
        if task=='smooth':
            return 1.15*smooth+.45*s[:,0]*s[:,2]-.65*child
        raise ValueError(task)
    scale = 5.
    rot = np.linalg.qr(rng.normal(size=(136,136)))[0]
    ids = rng.normal(size=(128,128))
    tags = scale*(ids-ids.mean(0))@rot[8:]/np.sqrt(128)
    signal = fit@rot[:8]
    x = signal+tags
    shifts = np.stack([signal+rng.permutation(tags) for _ in range(2)])
    y = target(fit)+.5*rng.normal(size=len(fit))
    vx = val@rot[:8]+rng.permutation(tags)[:len(val)]
    vy = target(val)+.5*rng.normal(size=len(val))
    tx = np.vstack([test@rot[:8]+rng.permutation(tags)[:len(test)] for _ in range(4)])
    truth = np.tile(target(test),4)
    rare = np.tile((test[:,:4]>0).all(1),4)
    return x,shifts,y,vx,vy,tx,truth,rare


def swap_edges(mask,seed):
    """Degree-preserving switches, used as a structural control."""
    rng = np.random.default_rng([seed,48])
    m = mask.copy()
    src,dst = np.nonzero(m)
    for i,j in rng.integers(len(src),size=(10*len(src),2)):
        a,b = src[i],src[j]
        c,d = dst[i],dst[j]
        if m[a,d] or m[b,c]:
            continue
        m[a,c] = m[b,d] = False
        m[a,d] = m[b,c] = True
        dst[i],dst[j] = d,c
    return m


def targets(mask):
    m = mask.astype(float)
    shared = m@m.T
    counts = shared*(shared-1)/2
    np.fill_diagonal(counts,0)
    return counts


def geometry(xx,base,seed):
    h,_ = deep.forward(xx,base)
    u,_,_ = sl.parameters(xx,base)
    v = dict(activity=u)
    w = np.abs(base[1][0])
    mask = w>=np.sort(w,axis=1)[:,[-6]]
    info = {}
    for key,m in [('bifan',mask),('rewired',swap_edges(mask,seed))]:
        counts = targets(m)
        score = np.linalg.eigh(counts)[1][:,-1]
        v[key] = np.abs(score)
        info[key] = int(counts.sum()/2)
    v['permuted'] = np.random.default_rng([seed,77]).permutation(v['bifan'])
    return v,info


def shift(z,u,gain,solver):
    mode = np.maximum(z,0.)@u
    param = u,mode.mean(),max(1e-10,3*mode.std())
    if solver=='closed':
        return settle.settle(settle.prefixes(z,param),gain)
    return sl.run_mode(z,param,gain,12,True)[0]


def update(net,xx,targ,u,gain,noise,solver):
    # Fixed noise draw throughout one episode. Only the final affine readout is rewritten.
    z = xx@net[0][0]+net[0][1]+noise
    if gain:
        s = shift(z,u,gain,solver)
        z += s[:,None]*u
    last,out = deep.forward(np.maximum(z,0.),net[1:])
    v,b = deep.ridge_residual(last[-1],targ-out)
    net[-1][0][:,0] += .65*v
    net[-1][1][:] += .65*b


def train_block(net,x,y):
    return next(deep.train(x,y,net,(8,),.002))[1]


def plans():
    for teacher in (False,True):
        for g in (0.,1.5):
            for schedule in SCHEDULE:
                yield teacher,g,schedule,'activity','alternate','iterate'
            yield teacher,g,'cold','activity','end','iterate'
            yield teacher,g,'cold','activity','once','iterate'
        for g in (.5,.9):
            yield teacher,g,'cold','activity','alternate','iterate'
        for mode in ('bifan','rewired','permuted'):
            yield teacher,1.5,'cold',mode,'alternate','iterate'
        yield teacher,1.5,'cold','activity','alternate','closed'
        yield teacher,.5,'cold','activity','alternate','closed'


def key(t,g,s,m,timing,solver):
    return f"{'matrix' if t else 'labels'}_{g:g}_{s}_{m}_{timing}_{solver}"


def mix_weight(model,rule,vy):
    delta = rule-model
    return np.clip(((vy-model)@delta)/max(1e-12,delta@delta),0.,1.)


def run(job):
    seed,task = job
    x,changes,y,vx,vy,tx,truth,rare = data(seed,task)
    xx = np.vstack((x,*changes))
    yy = np.tile(y,3)
    _,base = next(deep.train(x,y,deep.start(seed,x.shape[1]),(128,),.004))
    original = deep.forward(x,base)[1]
    started = time.perf_counter()
    circuit = compile_rules(x,changes,base[0][0],original,seed)
    teacher = circuit(xx)
    test = np.vstack((vx,tx))
    direct = circuit(test)
    matrix_seconds = time.perf_counter()-started
    axes,info = geometry(xx,base,seed)
    z = xx@base[0][0]+base[0][1]
    rms = np.sqrt(np.mean(z*z))
    draws = np.random.default_rng([seed,173]).normal(size=(4,*z.shape))
    draws *= rms/np.sqrt(np.mean(draws*draws,axis=(1,2),keepdims=True))
    rows = []
    def record(name,out,seconds):
        prediction = out[len(vy):]
        weight = mix_weight(out[:len(vy)],direct[:len(vy)],vy)
        residual = prediction-truth
        combined = (prediction+weight*(direct[len(vy):]-prediction))-truth
        rows.append(dict(seed=seed,task=task,arm=name,mse=np.mean(residual**2),
                         rare=np.mean(residual[rare]**2),ordinary=np.mean(residual[~rare]**2),
                         validation=np.mean((out[:len(vy)]-vy)**2),matrix_weight=weight,
                         blend=np.mean(combined**2),blend_rare=np.mean(combined[rare]**2),
                         seconds=seconds,clauses=len(circuit.clauses),**info))
    record('base',deep.forward(test,base)[1],0.)
    record('direct',direct,matrix_seconds)
    start = time.perf_counter()
    net = base
    for _ in range(4):
        net = train_block(net,xx,yy)
    record('train',deep.forward(test,net)[1],time.perf_counter()-start)
    for spec in plans():
        src,gain,sched,mode,when,solver = spec
        net = base
        start = time.perf_counter()
        def inject(index):
            update(net,xx,teacher if src else yy,axes[mode],gain,
                   draws[index]*SCHEDULE[sched][index],solver)
        for j in range(4):
            net = train_block(net,xx,yy)
            if when=='alternate':
                inject(j)
        if when=='end':
            for j in range(4):
                inject(j)
        if when=='once':
            inject(3)
        record(key(*spec),deep.forward(test,net)[1],time.perf_counter()-start+
               (matrix_seconds if src else 0.))
    return rows


def save(path,rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,default=24)
    p.add_argument('--first',type=int,default=12001)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--out',type=Path,default=HERE/'trials.tsv')
    args = p.parse_args()
    tasks=[(s,k) for s in range(args.first,args.first+args.seeds) for k in TASKS]
    rows=[]
    with ProcessPoolExecutor(args.workers) as pool:
        for i,batch in enumerate(pool.map(run,tasks),1):
            rows.extend(batch)
            if i%6==0 or i==len(tasks):
                print(i,len(tasks),flush=True)
                save(args.out,rows)
