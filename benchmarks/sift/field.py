"""Small continuous counterpart of urhasa/loop. No literature or network imports."""
import functools
import itertools
import operator
import time

import numpy as np
from san.hasa.red_plenty import fit_kantorovich_continuous_mixer
from san.hasa.urhasa import Language, Op, UrHASA
from learn import WIDTH, encode, fit_eq, inputs, parameter_bytes, predict, proposal, split, unique

MAIN=('ordinary','loop','red')
CONTROLS=('longer','prior','half','rotated','direct','shrink','shuffle')
CELLS=tuple(itertools.product((-1,1),repeat=2))


@functools.lru_cache(maxsize=16)
def compile_sign(table):
    """Translate a complete observed sign table. Abstain on non-bilinear rules."""
    mapping=dict(zip(CELLS,table,strict=True))
    src=Language.finite('residual',(-1,1),[Op('unknown',2,lambda a,b:mapping[a,b])])
    dst=Language.finite('graph',(-1,1),[Op('mul',2,operator.mul),Op('neg',1,operator.neg)])
    writer=UrHASA.fit(src,dst,max_ops=2,budget=500,rounds=1).forward
    if writer.missing:
        return None
    term=writer.write(('unknown',0,1))
    def lower(t):
        if isinstance(t,int):
            return 1,[t]
        s,i=lower(t[1])
        if t[0]=='neg':
            return -s,i
        if t[0]!='mul':
            raise ValueError(t)
        a,j=lower(t[2])
        return s*a,i+j
    sign,ports=lower(term)
    if sorted(ports)!=[0,1]:
        return None
    if tuple(sign*q[ports[0]]*q[ports[1]] for q in CELLS)!=table:
        raise AssertionError('translation failed')
    return dict(term=term,sign=sign,ports=ports,code=writer.encode())


def forward(z,state):
    w,u,v=state
    return z@w+((z@u)*(z@v)).sum(axis=1)


def descend(z,y,state,n):
    """Fit a linear skip and two products of dense projections with clipped Adam."""
    params=[a.copy() for a in state]
    m=[np.zeros_like(a) for a in params]
    v=[np.zeros_like(a) for a in params]
    for k in range(1,n+1):
        w,l,r=params
        a,b=z@l,z@r
        d=(z@w+(a*b).sum(1)-y)/len(y)
        grads=[z.T@d,z.T@(d[:,None]*b),z.T@(d[:,None]*a)]
        for j,g in enumerate(grads):
            g=np.clip(g,-2.,2.)
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            params[j]-=.006*(m[j]/(1-.9**k))/(np.sqrt(v[j]/(1-.999**k))+1e-8)
    return params


def rewrite(z,y,state,seed,stage,mode='writer'):
    a=z[:,:-1]
    baseline=forward(z,state)
    residual=y-baseline
    pairs,event=proposal(a,y,baseline,seed)
    event.update(tried=[],stage=stage,action='abstained')
    for pair in pairs[:2]:
        cols=a[:,list(pair)]
        means=[]
        for signs in CELLS:
            take=((cols>=0)==(np.array(signs)>0)).all(1)
            if take.sum()<4:
                break
            means.append(float(residual[take].mean()))
        step=dict(pair=pair,means=means)
        event['tried'].append(step)
        if len(means)!=4:
            continue
        table=tuple(1 if q>np.mean(means) else -1 for q in means)
        term=compile_sign(table) if mode=='writer' else dict(sign=1,ports=[0,1])
        step.update(table=table,translation=term)
        if term is None:
            continue
        i,j=[pair[k] for k in term['ports']]
        w,l,r=[p.copy() for p in state]
        slot=int(np.argmin(((z@l)*(z@r)).var(axis=0)))
        old=(z@l[:,slot])*(z@r[:,slot])
        feature=a[:,i]*a[:,j]*term['sign']
        beta=float(feature@(residual+old)/(feature@feature+1e-9))
        if beta<=0 and mode=='writer':
            continue
        l[:,slot]=0
        r[:,slot]=0
        l[i,slot]=1
        r[j,slot]=beta*term['sign']
        candidate=[w,l,r]
        if np.mean((y-forward(z,candidate))**2)<np.mean(residual**2):
            event.update(action='installed',slot=slot)
            return candidate,event
    return state,event


def train(z,y,seed,mode):
    rng=np.random.default_rng(seed)
    w=np.linalg.solve(z.T@z+np.eye(z.shape[1])*.002*len(y),z.T@y)
    state=[w]+[rng.normal(0,.04,size=(z.shape[1],2)) for _ in range(2)]
    events=[]
    state=descend(z,y,state,12)
    for i in range(2):
        if mode in ('writer','direct'):
            state,ev=rewrite(z,y,state,seed+i,i,mode)
            events.append(ev)
        state=descend(z,y,state,18)
    if mode=='longer':
        state=descend(z,y,state,48)
    return [a.tolist() for a in state],events


def graph(x,idx,h,record,name):
    f=record['transform']
    z=(inputs(x,idx,h,f['lags'])-f['center'])/f['spread']
    z=np.column_stack((np.clip(z,-5.,5.),np.ones(len(idx))))
    return f['mu']+f['scale']*forward(z,[np.asarray(q) for q in record['models'][name]])


def prior_change(x,idx,h,record):
    return predict(record['prior'],x,idx,h)-x[idx-h]


def fit_graphs(row,plan):
    h,seed=plan['h'],plan['seed']
    x,i,c,depth=split(row,h)
    # Only shared discovery features, plus the explicit on-lane hint. No test input.
    lags=unique(plan['hints']+plan['local'],depth)[:WIDTH]
    X=inputs(x,i,h,lags)
    y=x[i]-x[i-h]
    mu,scale=float(y.mean()),max(1.e-8,float(y.std()))
    center,spread=X.mean(0),X.std(0).clip(1.e-8)
    f=dict(lags=lags,center=center.tolist(),spread=spread.tolist(),mu=mu,scale=scale)
    z=np.column_stack((np.clip((X-center)/spread,-5.,5.),np.ones(len(X))))
    models,events,cost={},{},{}
    for name,mode in [('ordinary','plain'),('longer','longer'),('loop','writer'),('direct','direct')]:
        t=time.process_time()
        models[name],events[name]=train(z,(y-mu)/scale,seed,mode)
        cost[name]=time.process_time()-t
    # Rotated control reruns screening as well as fitting. No target-dependent lag reuse.
    from learn import screen
    shuffled=np.roll(y,len(y)//3)
    null_lags=unique(plan['hints']+screen(inputs(x,i,h,range(1,depth+1)),shuffled,WIDTH),depth)[:WIDTH]
    U=inputs(x,i,h,null_lags)
    null_f=dict(lags=null_lags,center=U.mean(0).tolist(),spread=U.std(0).clip(1.e-8).tolist(),mu=mu,scale=scale)
    zn=np.column_stack((np.clip((U-null_f['center'])/null_f['spread'],-5.,5.),np.ones(len(U))))
    models['rotated'],events['rotated']=train(zn,(shuffled-mu)/scale,seed,'writer')
    t=time.process_time()
    # Transfer only the form of the rule. Fit its coefficients locally.
    memory=unique(plan['memory'],depth)
    prior=fit_eq(inputs(x,i,h,memory),y,memory) if memory else dict(lags=[],pairs=[],coef=[],intercept=0.)
    record=dict(transform=f,models=models,prior=prior,events=events,rotated_transform=null_f,
                train=[int(i[0]),int(i[-1])],calibration=[int(c[0]),int(c[-1])])
    mixer=fit_kantorovich_continuous_mixer(graph(x,c,h,record,'loop'),prior_change(x,c,h,record),
        x[c]-x[c-h],groups=np.arange(len(c))*4//len(c))
    record['mixer']=mixer.to_dict()
    cost['red_increment']=time.process_time()-t
    # Matched post-hoc controls, never fed back into training or candidate selection.
    perm=np.random.default_rng(seed+119).permutation(depth)+1
    random_lags=[int(perm[j-1]) for j in memory]
    scramble=fit_eq(inputs(x,i,h,random_lags),y,random_lags) if memory else prior
    record['scramble']=scramble
    for key,alt in [('shrink',np.zeros(len(c))),('shuffle',predict(scramble,x,c,h)-x[c-h])]:
        record[key]=fit_kantorovich_continuous_mixer(graph(x,c,h,record,'loop'),alt,x[c]-x[c-h],
            groups=np.arange(len(c))*4//len(c)).to_dict()
    record['cost']=cost
    return record


def predictions(x,idx,h,record):
    a=record['mixer']['alpha_star']
    out={n:graph(x,idx,h,record,n) for n in ('ordinary','loop','longer','direct')}
    out['rotated']=graph(x,idx,h,dict(record,transform=record['rotated_transform']),'rotated')
    out['prior']=prior_change(x,idx,h,record)
    out['red']=(1-a)*out['loop']+a*out['prior']
    out['half']=.5*(out['loop']+out['prior'])
    for key,alt in [('shrink',np.zeros(len(idx))),
                    ('shuffle',predict(record['scramble'],x,idx,h)-x[idx-h])]:
        b=record[key]['alpha_star']
        out[key]=(1-b)*out['loop']+b*alt
    return {n:np.rint(np.clip(x[idx-h]+v,-2**48,2**48)) for n,v in out.items()}


def bill(record,name):
    if name=='prior' or (name=='red' and record['mixer']['alpha_star']==1):
        return parameter_bytes(record['prior'])
    if name in ('shrink','shuffle'):
        weight=record[name]['alpha_star']
        if weight==0:
            return bill(record,'loop')
        prior=record['scramble'] if name=='shuffle' else 'persistence'
        if weight==1:
            return parameter_bytes(prior)
        return parameter_bytes(dict(graph=record['models']['loop'],scale=record['transform'],
                                    prior=prior,weight=weight))
    graph_name='loop' if name in ('red','half') else name
    transform='rotated_transform' if name=='rotated' else 'transform'
    state=dict(graph=record['models'][graph_name],scale=record[transform])
    if name=='half' or name=='red' and record['mixer']['alpha_star']>0:
        state.update(prior=record['prior'],weight=.5 if name=='half' else record['mixer']['alpha_star'])
    return parameter_bytes(state)


def evaluate_field(record,x,idx,h,scale):
    if record['calibration'][1]>=int(idx.min()) or record['train'][1]>=record['calibration'][0]-h:
        raise ValueError('field split violation')
    preds=predictions(x,idx,h,record)
    err={k:x[idx]-preds[k] for k in preds}
    rmse={k:float(np.sqrt(np.mean(v*v))/scale) for k,v in err.items()}
    cost={k:8*(len(encode(v))+bill(record,k)) for k,v in err.items()}
    return dict(rmse=rmse,bits=cost,alpha=record['mixer']['alpha_star'],
                edits=sum(e['action']=='installed' for e in record['events']['loop']),
                sc_accepts=sum(e['accepted'] for e in record['events']['loop']),
                attempts=sum(len(e['tried']) for e in record['events']['loop']))


def leaderboard(data):
    """Count a tie as a tie. Median across horizons first, then across sources."""
    board={}
    for arm in ('off','on'):
        rows=[r for r in data if r['arm']==arm]
        sources=sorted(set(r['id'] for r in rows))
        scores={}
        for method in MAIN+CONTROLS:
            relative={}
            for k in sources:
                group=[r for r in rows if r['id']==k]
                relative[k]=float(np.median([100*(1-r['field']['rmse'][method]/
                    max(1.e-12,r['rmse'][r['reference']])) for r in group]))
            scores[method]=dict(per_series=relative,
                median_gain_pct=float(np.median(list(relative.values()))),
                beat_best_baseline=sum(r['field']['rmse'][method]<r['rmse'][r['reference']] for r in rows),
                beats_best_code=sum(r['field']['bits'][method]<
                    min(r['encoded_bits'][n] for n in ('persistence','seasonal','ridge')
                        if n in r['encoded_bits']) for r in rows))
        pairs={}
        for left,right in [('loop','ordinary'),('loop','longer'),('loop','direct'),
                           ('red','loop'),('red','ordinary'),('red','half'),('red','prior'),
                           ('red','longer'),('loop','rotated'),('red','shrink'),('red','shuffle')]:
            diff=[r['field']['rmse'][right]-r['field']['rmse'][left] for r in rows]
            pairs[left+'_vs_'+right]=dict(win=sum(d>0 for d in diff),tie=diff.count(0),
                loss=sum(d<0 for d in diff))
        board[arm]=dict(scores=scores,paired=pairs,tasks=len(rows),sources=len(sources),
            edited=sum(r['field']['edits']>0 for r in rows),
            accepted_prior=sum(r['field']['alpha']>0 for r in rows),
            proposals=sum(r['field']['attempts'] for r in rows))
    return board


def display(board):
    lines=['## Three-way training comparison','',
        'Each graph forecasts the same target dates. Gain is relative to the best conventional '
        'baseline, taking the median over horizons within each source and then across sources. '
        'Counts are paired forecasts, not independent replications.','',
        '| EKI | Graph | Median RMSE gain | Beat baseline | Shorter code |',
        '|---|---|---:|---:|---:|']
    for arm,m in board.items():
        for k in MAIN+CONTROLS:
            v=m['scores'][k]
            lines.append(f"| {arm} | {k} | {v['median_gain_pct']:.2f}% | "
                         f"{v['beat_best_baseline']}/{m['tasks']} | {v['beats_best_code']}/{m['tasks']} |")
    lines+=['','Ordinary and loop have matched gradient steps. The loop adds SC and H-ASA proposals '
            'and urH-ASA translation. Red adds separate calibration and a transferable lag model. '
            'Longer doubles gradient steps. Direct bypasses translation. Half fixes the prior weight at 50%. Shrink and shuffle recalibrate with persistence or shuffled lag labels.','']
    for a,m in board.items():
        lines.append(f"EKI {a} retained edits on {m['edited']} tasks and used the prior on "
                     f"{m['accepted_prior']} of {m['tasks']}.")
        for k in ('loop_vs_ordinary','loop_vs_longer','red_vs_loop','red_vs_half','red_vs_shrink','red_vs_shuffle'):
            q=m['paired'][k]
            lines.append(f"* {k.replace('_',' ')} had {q['win']} wins, {q['tie']} ties and {q['loss']} losses.")
        lines.append('')
    return lines
