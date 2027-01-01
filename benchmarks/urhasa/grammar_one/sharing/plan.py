"""Exact decision design on observable response masks. No simulator imports."""
from functools import lru_cache
from itertools import product
import json,subprocess,sys
from fit import save
from .learn import OUT


def partitions(n):
    if n==0:
        yield ()
    else:
        for p in partitions(n-1):
            for i in range(max(p,default=-1)+2):
                yield p+(i,)


def model(n):
    # Each question reads one operation. Flipping the operation itself adds
    # only the complement of a baseline read, so merge that redundant column.
    actions=[(j,i) for j in range(n) for i in [None,*range(n)] if j!=i]
    worlds=[]
    for label,p in enumerate(partitions(n)):
        for state in product((0,1),repeat=1+max(p)):
            bits=tuple(state[c] for c in p)
            row=[bits[j]^int(i is not None and p[j]==p[i]) for j,i in actions]
            worlds.append(dict(label=label,group=p,state=state,bits=bits,row=row))
    return actions,worlds


def column(values):
    return sum(int(bool(v))<<i for i,v in enumerate(values))


def solve(worlds,goal,depth):
    masks=[column(v) for v in zip(*(h['row'] for h in worlds))]
    classes=[column(o[goal]==h[goal] for o in worlds) for h in worlds]
    root=(1<<len(worlds))-1
    def terminal(s):
        return not (s&~classes[(s&-s).bit_length()-1])
    @lru_cache(None)
    def best(s,d):
        if terminal(s):
            return 0,-1
        if d==0 or (goal=='id' and s.bit_count()>1<<d):
            return None
        opts=[]
        seen=set()
        for q,m in enumerate(masks):
            a=s&m
            b=s^a
            if not a or not b or min(a,b) in seen:
                continue
            seen.add(min(a,b))
            if a.bit_count()<b.bit_count():
                a,b=b,a
            u=best(a,d-1)
            if u is None:
                continue
            v=best(b,d-1)
            if v is not None:
                opts.append((u[0]+v[0]+s.bit_count(),q))
        return min(opts) if opts else None

    for budget in range(depth+1):
        if best(root,budget) is not None:
            break
    assert budget==depth and best(root,budget) is not None
    def tree(s,d,greedy):
        if terminal(s):
            j=(s&-s).bit_length()-1
            return dict(label=worlds[j][goal],size=s.bit_count())
        if greedy:
            q=min(range(len(masks)),key=lambda i:abs(2*(s&masks[i]).bit_count()-s.bit_count()))
        else:
            q=best(s,d)[1]
        yes=s&masks[q]
        assert yes and yes!=s
        return dict(q=q,children=[tree(s^yes,d-1,greedy),tree(yes,d-1,greedy)])
    def report(policy):
        counts=[]
        for h in worlds:
            node=policy
            length=0
            while 'q' in node:
                length+=1
                node=node['children'][h['row'][node['q']]]
            assert h[goal]==node['label']
            counts.append(length)
        return dict(worst=max(counts),mean=sum(counts)/len(counts),counts=counts,tree=policy)
    opt=report(tree(root,budget,False))
    assert sum(opt['counts'])==best(root,budget)[0]
    return dict(exact=opt,greedy=report(tree(root,budget,True)),evaluations=best.cache_info().misses)


def verify(binary,actions,worlds):
    rows=[str(len(worlds))+' '+str(len(actions))]
    for w in worlds:
        rows.append(f"{w['label']} {column(w['row'])}")
    output=subprocess.run([binary],input='\n'.join(rows)+'\n',text=True,capture_output=True,check=True)
    return [list(map(int,z.split())) for z in output.stdout.splitlines()]


def run(binary,n):
    actions,worlds=model(n)
    for j,h in enumerate(worlds):
        h['id']=j
    cert=verify(binary,actions,worlds)
    result=dict(actions=actions,worlds=worlds,states=cert[0][2],splits=cert[0][3])
    for i,goal in enumerate(('label','id')):
        depth=cert[0][i]
        batch,mask,*counts=cert[1+i]
        record=solve(worlds,goal,depth)
        take=[j for j in range(len(actions)) if mask>>j&1]
        check_pairs={tuple(h['row'][i] for i in take):h[goal] for h in worlds}
        assert all(check_pairs[tuple(h['row'][i] for i in take)]==h[goal] for h in worlds)
        result[goal]=dict(fixed=batch,actions=take,batches=counts,**record)
        print(n,len(worlds),goal,'optimal',depth,record['exact']['mean'],'greedy',
              record['greedy']['worst'],record['greedy']['mean'],'fixed',batch,counts[batch],
              'audit',cert[0],flush=True)
    return result


if __name__=='__main__':
    frozen=json.loads((OUT/'frozen.json').read_text())
    sizes={len(z['tests']) for z in frozen['fits'].values()}
    assert len(sizes)==1
    n=sizes.pop()
    save(OUT/'policies.json',{i:run(sys.argv[1],i) for i in range(2,n+1)})
