"""Data-free abstraction of two local memory modules with a graded Hasse DAG.
Teacher stores boundary patterns and responses in exact-match memory units.
Search sees only stored patterns/responses; synthetic truth used for evaluation.
Membership of partial assignment p: product of x_j or (1-x_j); * is 2.
Each parent = sum of its two children for any value of the omitted coordinate.
Beam searches UP from rounded memory patterns, refits selected rules jointly.
Flat control scores all nodes; random control follows the same number of sampled
nodes per level as beam. Validation chooses path length, then refit on memories.
Predictor is a product/linear computational graph; not an exact ReLU conversion.
"""
import argparse, csv, itertools, time
import numpy as np


def phi(x, nodes):
    nodes=np.asarray(nodes,dtype=np.int8).reshape(-1,x.shape[1])
    return np.prod(np.where(nodes[None,:,:]==2,1.,np.where(nodes[None,:,:]==1,x[:,None,:],1-x[:,None,:])),axis=2)


def rmse(x,y):return float(np.sqrt(np.mean((x-y)**2)))


def fit_module(x,y,method,seed,beam=24,steps=10):
    rng=np.random.default_rng(seed); n,d=x.shape
    ix=rng.permutation(n); tr,va=ix[:int(.75*n)],ix[int(.75*n):]
    X,Y=x[tr],y[tr]; V,T=x[va],y[va]
    leaves=sorted(set(map(tuple,(X>=.5).astype(int))))
    allnodes=list(itertools.product(range(3),repeat=d)) if method=='flat' else None
    cache={}; counts=set(); traces=[]; active=[]; residual=Y.copy(); best=(np.inf,[],np.array([])); start=time.perf_counter()
    def matrix(nodes):
        # Batch compute only previously unvisited graph vertices.
        missing=[p for p in nodes if p not in cache]
        if missing:
            a=phi(X,missing)
            cache.update((p,a[:,j]) for j,p in enumerate(missing))
        counts.update(nodes)
        return np.column_stack([cache[p] for p in nodes])
    def score(nodes):
        F=matrix(nodes)
        # Orthogonal matching pursuit: account for features already selected.
        if active:
            A=matrix(active); Q=np.linalg.qr(A,mode='reduced')[0]; F=F-Q@(Q.T@F)
        norm=(F*F).sum(0); cost=np.array([2+sum(v!=2 for v in p) for p in nodes])
        gain=(F.T@residual)**2/np.maximum(norm,1e-15)/cost
        gain[(norm<1e-12)|np.array([p in active for p in nodes])]=-np.inf
        return gain
    def select(nodes,k):
        scores=score(nodes)
        if method=='random': sel=rng.choice(len(nodes),size=min(k,len(nodes)),replace=False)
        else: sel=np.argsort(-scores,kind='stable')[:k]
        return [nodes[i] for i in sel], scores
    for step in range(steps):
        candidates=[]; parent_of={}; score_of={}
        if method=='flat':
            candidates=allnodes; gains=score(candidates); j=int(np.argmax(gains)); pick=candidates[j]; gain=gains[j]
        else:
            frontier=leaves
            while frontier:
                survivors,gains=select(frontier,beam)
                score_of.update(zip(frontier,gains)); candidates.extend(survivors)
                parents={}
                for p in survivors:
                    for j,a in enumerate(p):
                        if a!=2:
                            q=p[:j]+(2,)+p[j+1:]
                            if q not in parents or score_of[p]>score_of[parents[q]]:parents[q]=p
                parent_of.update(parents);frontier=sorted(parents)
            gs=score(candidates);j=int(np.argmax(gs));pick=candidates[j];gain=gs[j]
        if not np.isfinite(gain) or gain<1e-13:break
        active.append(pick); F=matrix(active); w=np.linalg.lstsq(F,Y,rcond=None)[0]; residual=Y-F@w
        err=rmse(phi(V,active)@w,T); cost=sum(2+sum(v!=2 for v in p) for p in active)
        # A validation-based complexity criterion, not literal MDL.
        criterion=len(va)*np.log(max(err**2,1e-12))+cost*np.log(len(va))
        path=[pick]
        while path[-1] in parent_of:path.append(parent_of[path[-1]])
        path.reverse()
        # Score edge similarity by graded memberships; predictive gain by current residual search score.
        for child,parent in zip(path,path[1:]):
            a,b=cache[child],cache[parent]; sim=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30))
            traces.append(dict(step=step+1,child=''.join(map(str,child)),parent=''.join(map(str,parent)),similarity=sim,child_gain=score_of[child],parent_gain=score_of[parent],validation_rmse=err,cost=cost))
        if criterion<best[0]:best=(criterion,active.copy(),w.copy())
    rules=best[1];w=np.linalg.lstsq(phi(x,rules),y,rcond=None)[0]
    for t in traces:t['retained']=int(t['step']<=len(rules))
    return rules,w,len(counts),time.perf_counter()-start,traces


def truth(x,rules,weights):return phi(x,rules)@np.asarray(weights)

def check_transfer(x,rules,w,y):
    # Construct sparse upward flow recursively for each selected rule, starting
    # with residual weights over all complete fuzzy assignments plus point residuals.
    # Each move has exact conservation: phi(parent)=phi(child0)+phi(child1).
    d=x.shape[1];weights={}; edges=0;maxerr=0.
    def descendants(p):
        j=next((i for i,v in enumerate(p) if v==2),None)
        if j is None: return [p]
        return descendants(p[:j]+(0,)+p[j+1:])+descendants(p[:j]+(1,)+p[j+1:])
    for p,t in zip(rules,w):
        for leaf in descendants(p):weights[leaf]=weights.get(leaf,0.)+t
    base=phi(x,list(weights))@np.array(list(weights.values()))
    point_residual=y-base
    def lift(p,t):
        nonlocal edges,maxerr
        j=next((i for i,v in enumerate(p) if v==2),None)
        if j is None:return
        a=p[:j]+(0,)+p[j+1:];b=p[:j]+(1,)+p[j+1:]
        lift(a,t);lift(b,t)
        maxerr=max(maxerr,float(np.max(abs(phi(x,[p])[:,0]-phi(x,[a,b]).sum(1))))*abs(t))
        weights[a]=weights.get(a,0.)-t;weights[b]=weights.get(b,0.)-t;weights[p]=weights.get(p,0.)+t;edges+=2
    for p,t in zip(rules,w):lift(p,t)
    final=phi(x,list(weights))@np.array(list(weights.values()))
    return max(maxerr,float(np.max(abs(final+point_residual-y)))),edges


def run(seed,noise,n=600,d=8,beam=24):
    rng=np.random.default_rng(seed); x=rng.beta(.7,.7,size=(n+5000,d+4)); perm=rng.permutation(d)
    def rule(indices,signs):
        p=[2]*d
        for i,s in zip(indices,signs):p[i]=s
        return tuple(p)
    # Two intermediate motif-like responses: distinct small conjunctions of graded activities.
    a=[rule(perm[:3],[1,0,1]),rule(perm[3:5],[1,0])]
    b=[rule(perm[1:4],[0,1,1]),rule(perm[5:8],[0,1,0])]
    z=np.column_stack([truth(x[:,:d],a,[.55,.45]),truth(x[:,:d],b,[.6,.4])]); upper=np.column_stack([z,x[:,d:]])
    high=[(1,1,2,2,2,2),(0,2,1,0,2,2),(2,1,2,2,1,1)]
    y=truth(upper,high,[2.,-1.,1.5]); y=y/y.std()
    # Memory modules contain their own inputs, hidden responses and local targets.
    # We perturb ONLY final stored outputs to test robustness without confusing
    # measurement noise with changes in the interface between the two modules.
    stored_y=y[:n]+rng.normal(0,noise,n); results=[];trace=[]
    for method in ['greedy','beam','flat','random']:
        models=[];visited=0;elapsed=0;edgecount=0;cons=0;cost=0
        for k,(X,Y) in enumerate([(x[:n,:d],z[:n,0]),(x[:n,:d],z[:n,1]),(upper[:n],stored_y)]):
            rules,w,v,sec,tr=fit_module(X,Y,method,seed+101*k,beam=1 if method=='greedy' else beam)
            models.append((rules,w));visited+=v;elapsed+=sec;cost+=sum(2+sum(t!=2 for t in p) for p in rules)
            if method=='beam':
                err,e=check_transfer(X,rules,w,Y);cons=max(cons,err);edgecount+=e
                trace.extend(dict(seed=seed,noise=noise,module=k,**t) for t in tr)
        zz=np.column_stack([phi(x[n:,:d],r)@w for r,w in models[:2]])
        pred=phi(np.column_stack([zz,x[n:,d:]]),models[2][0])@models[2][1]
        results.append(dict(seed=seed,noise=noise,method=method,rmse=rmse(pred,y[n:]),cost=cost,visited=visited,seconds=elapsed,conservation_error=cons,edges=edgecount,rules=sum(len(r) for r,w in models)))
    # Simple linear upper/lower and exact match teacher (zero on unseen continuous inputs).
    def reg(X,Y,T):return np.c_[np.ones(len(T)),T]@np.linalg.lstsq(np.c_[np.ones(len(X)),X],Y,rcond=None)[0]
    zz=np.column_stack([reg(x[:n,:d],z[:n,k],x[n:,:d]) for k in range(2)])
    pred=reg(upper[:n],stored_y,np.column_stack([zz,x[n:,d:]]))
    results.append(dict(seed=seed,noise=noise,method='linear',rmse=rmse(pred,y[n:]),cost=2*(d+1)+7,visited=0,seconds=0,conservation_error=0,edges=0,rules=0))
    results.append(dict(seed=seed,noise=noise,method='memory',rmse=rmse(np.zeros(len(y[n:])),y[n:]),cost=n*(d+4+2+1),visited=0,seconds=0,conservation_error=0,edges=0,rules=n))
    return results,trace

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=5);p.add_argument('--beam',type=int,default=24);p.add_argument('--output',default='graded_hasse_results.tsv');p.add_argument('--trace',default='graded_hasse_trace.tsv');a=p.parse_args();rows=[];tr=[]
    for noise in [0,.1,.3]:
        for seed in range(a.seeds):
            rr,tt=run(seed,noise,beam=a.beam);rows+=rr;tr+=tt
            print(noise,seed,[(r['method'],round(r['rmse'],4),r['cost'],r['visited'],round(r['seconds'],3)) for r in rr],flush=True)
            for path,data in [(a.output,rows),(a.trace,tr)]:
                if data:
                    with open(path,'w',newline='') as f:
                        w=csv.DictWriter(f,fieldnames=list(data[0]),delimiter='\t');w.writeheader();w.writerows(data)
