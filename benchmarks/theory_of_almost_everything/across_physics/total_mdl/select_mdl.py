"""Select globally reusable programs by total length. Nothing caps a program."""
import gzip
import json
import struct
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from wire import FLEX, DESIGN, SCOPE, VAL, applies, extras, program_bytes, constants, vocab, inputs
from continuous import write

OUT=Path("results")
IDS={k:i for i,k in enumerate(vocab(list(inputs(DESIGN))))}


def get_menu(null=0):
    path=OUT/("null_menu.json.gz" if null else "menu.json.gz")
    return [json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]


def eligible(rows,method,wide,precision):
    """Reject locally dominated choices. Direct uses the same routing field."""
    edges={}
    uses=defaultdict(set)
    for t,row in enumerate(rows):
        for c in row["candidates"]:
            p=tuple(c["program"])
            external="external" in c["groups"]
            if external and not method.endswith("+"):continue
            if not external and method.startswith("hasa") and row["route"] not in c["groups"] and "mean" not in c["groups"]:
                continue
            if precision and c["width"]!=precision:continue
            if p[0]=="@ryd" and method in ("hasaPacked+","hasaByte+"):
                c=dict(c,degree=len(p)-1,gain=c["gain"]-int(method=="hasaByte+"))
                if c["gain"]<=0:continue
                p=FLEX
            if (t,p) not in edges or c["gain"]>edges[t,p]["gain"]:
                edges[t,p]=c
                uses[p].add(t)
    # Single-user programs cannot be shared. For the same task and set of
    # literals retain only the best net cost. Counts are preserved.
    group={}
    def fee(p):return len(program_bytes(p,IDS,wide))
    for (t,p),c in edges.items():
        if len(uses[p])>1:continue
        tags=tuple(sorted({k for a in p for k in extras(a)}))
        item=(fee(p)-c["gain"],p)
        group[t,tags]=min(group.get((t,tags),item),item)
    best={(t,p) for (t,_),(cost,p) in group.items()}
    return {(t,p):v for (t,p),v in edges.items() if len(uses[p])>1 or (t,p) in best}


class Menu:
    def __init__(self,rows,scope,method,wide=False,precision=0):
        self.rows=rows
        self.scope=scope
        self.flex={"hasaPacked+":1,"hasaByte+":2}.get(method,0)
        self.wide=wide
        self.edges=eligible(rows,method,wide,precision)
        programs=sorted({p for t,p in self.edges})
        self.prog=programs
        nv=len(programs)
        self.pcount=nv
        costs=[len(program_bytes(p,IDS,wide)) for p in programs]
        atoms=sorted({k for p in programs for a in p for k in extras(a)})
        costs += [4]*len(atoms)
        start=len(costs)
        costs += [-c["gain"] for c in self.edges.values()]
        self.cost=np.array(costs,dtype=int)
        self.nvar=len(costs)
        self.start=start
        self.base=2+sum(13+len(r["raw"])//2 for r in rows)
        self.mult=len(rows)+1
        self.progcols={p:i for i,p in enumerate(programs)}
        rowids,cols,values,upper=[],[],[],[]
        def add(pairs,up=0):
            for j,x in pairs:
                rowids.append(len(upper));cols.append(j);values.append(x)
            upper.append(up)
        tasks=defaultdict(list)
        links=defaultdict(list)
        for i,(t,p) in enumerate(self.edges,start):
            j=self.progcols[p]
            add([(i,1),(j,-1)])
            tasks[t].append(i);links[j].append(i)
        for q in tasks.values():add([(i,1) for i in q],1)
        for j,p in enumerate(programs):
            add([(j,1)]+[(i,-1) for i in links[j]])
            for k in {k for a in p for k in extras(a)}: add([(j,1),(nv+atoms.index(k),-1)])
        self.constraints=[]
        if len(costs):
            mat=coo_matrix((values,(rowids,cols)),shape=(len(upper),len(costs))).tocsc()
            self.constraints=[LinearConstraint(mat,-np.inf,np.array(upper))]
        self.counter=(np.arange(len(costs))<nv).astype(int)

    def solve(self,force=None,sign=1):
        if force==0 or self.nvar==0:
            if force not in (None,0):return None
            return self.base,{}
        objective=self.mult*self.cost+sign*self.counter
        con=self.constraints[:]
        if force is not None: con.append(LinearConstraint(self.counter[None,:],force,force))
        res=milp(objective,integrality=np.ones(self.nvar),bounds=Bounds(0,1),
                 constraints=con,options={"mip_rel_gap":0.0})
        if res.status==2 and force is not None:return None
        if not res.success or abs(res.fun-res.mip_dual_bound)>1.e-5:raise RuntimeError(res)
        x=res.x.round().astype(int)
        if np.max(abs(res.x-x))>1.e-6:raise ValueError("noninteger solution")
        sel={t:(p,self.edges[t,p]) for i,(t,p) in enumerate(self.edges,self.start) if x[i]}
        used={p for p,c in sel.values()}
        assert used=={p for j,p in enumerate(self.prog) if x[j]}
        assert len(sel)==sum(x[self.start:])
        assert force is None or len(used)==force
        computed=self.base+int(self.cost@x)
        expected=self.base+sum(len(program_bytes(p,IDS,self.wide)) for p in used)+len(constants(used))-sum(c["gain"] for p,c in sel.values())
        assert computed==expected
        return computed,sel

    def pack(self,solution):
        total,sel=solution
        lib=sorted({p for p,c in sel.values()})
        structure=b"".join(program_bytes(p,IDS,self.wide) for p in lib)
        fixed=constants(lib)
        buf=bytearray([self.flex*16+self.wide*8+SCOPE.index(self.scope),len(lib)])
        buf.extend(structure+fixed)
        data=[]
        for i,t in enumerate(self.rows):
            p,c=sel.get(i,((),dict(w="",width=4,r=t["raw"],gain=0)))
            code=1+lib.index(p) if p else 0
            coef=bytes.fromhex(c["w"])
            r=bytes.fromhex(c["r"])
            tag=r[0]+128*(c["width"]==2)
            if p==FLEX and self.flex==1:
                buf.append(128+c["degree"])
            else:
                buf.append(code)
                if p==FLEX and self.flex==2:
                    buf.append(c["degree"])
            buf.extend(struct.pack("<IdB",len(r)-1,1.99999*t["sd"]*t["e"],tag))
            buf.extend(coef+r[1:])
            data.append(dict(task=t["name"],n=t["n"],route=t["route"],id=code,
                program=" ".join(p),params=len(coef)//c["width"],coef=len(coef),residual=len(r),
                tree=int(bool(tag&32)),gain=c["gain"]))
        assert len(buf)==total
        stats=dict(k=len(lib),assigned=len(sel),distinct=len(self.prog),direct=self.base,total=total,
                   header=2+13*len(self.rows)+int(self.flex==2)*sum(p==FLEX for p,c in sel.values()),law=len(structure),fixed=len(fixed),
                   fitted=sum(z["params"] for z in data),params=sum(z["coef"] for z in data),
                   residual=sum(z["residual"] for z in data))
        assert sum(stats[k] for k in ("header","law","fixed","params","residual"))==total
        return bytes(buf),stats,data


def run():
    real,null=get_menu(),get_menu(1)
    results,details,fronts=[],[],[]
    def measure(e=.1,method="hasa+",scope="all",wide=False,precision=0,control=False,profile=False):
        rows=[r for r in (null if control else real) if r["e"]==e and applies(r["name"],scope)]
        menu=Menu(rows,scope,method,wide,precision)
        tag="_".join(map(str,[method,scope,e,int(wide),precision,int(control)]))
        summary=dict(label=tag,method=method,scope=scope,e=e,wide=int(wide),fp=precision,
                     control=int(control),tasks=len(rows),points=sum(r["n"] for r in rows))
        lo=menu.solve()
        hi=menu.solve(sign=-1)
        stream,metrics,items=menu.pack(lo)
        assert lo[0]==hi[0]
        kmax=len({p for p,c in hi[1].values()})
        results.append(dict(**summary,**metrics,kmax=kmax))
        details.extend(dict(label=tag,**q) for q in items)
        print(tag,metrics["k"],kmax,metrics["direct"],metrics["total"],flush=True)
        (OUT/"packets"/(tag+".bin")).write_bytes(stream)
        if profile:
            for k in range(min(len(rows),max(4,kmax+1))+1):
                sol=menu.solve(force=k)
                if sol is None:break
                size,t=sol
                fronts.append(dict(label=tag,k=k,total=size,delta=size-lo[0],programs=json.dumps(sorted({p for p,c in t.values()}))))
    (OUT/"packets").mkdir(exist_ok=True)
    for method in ("hasa","hasa+","all","all+"):
        for e in (.03,.10,.30):measure(e,method,profile=e==.1)
        measure(method=method,control=True)
    for method in ("hasa+","all+"):
        for scope in SCOPE[1:]:measure(method=method,scope=scope,profile=True)
        for e in (.03,.3):measure(e,method,scope="joint",profile=True)
        measure(method=method,scope="joint",control=True)
        measure(method=method,scope="joint",precision=4)
        measure(method=method,scope="joint",wide=True)
        measure(method=method,wide=True)
        measure(method=method,precision=4)
    for method in ("hasa","all","hasaPacked+","hasaByte+"):
        measure(method=method,scope="joint",profile=True)
    write(OUT/"summary.tsv",results)
    write(OUT/"assignments.tsv",details)
    write(OUT/"frontier.tsv",fronts)


if __name__=="__main__":run()
