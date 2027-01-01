"""Project each disjoint block onto an actual donor subtree, without refitting it."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree

from benchmarks.float_primitives.pilot import store
from benchmarks.neural_graph.pilot import rate
from san.hasa.primitive_transfer import (FrozenExpressions,TreeLayer,TreeNetwork,_masks,
                                         _roots,_nll,relative_error,read_tree)
from .fit import DONORS,TARGETS,dictionaries,network,shuffle,blocks
from .pilot import check,details


class Bank:
    def __init__(self,grammar,depth):
        self.v = grammar.vocab.prefix(depth)
        self.depth = depth
        self.width = 1<<depth
        self.tokens = grammar.tables[depth-1].view("<i2").reshape(-1,self.width-1)
        a = np.ones((len(self.tokens),1))
        for i in range(depth):
            b = self.tokens[:,(1<<i)-1:(2<<i)-1]
            m = self.v.slopes[b//2]
            a = np.stack((a*np.where(b%2,m,1.),a*np.where(b%2,1.,m)),axis=-1).reshape(len(a),-1)
        self.bodies = a
        rays = a/np.linalg.norm(a,axis=1,keepdims=True)
        self.tree = cKDTree(np.vstack((rays,-rays)))

    def fit(self,w):
        x = w.reshape(-1,self.width,w.shape[1]).transpose(0,2,1).reshape(-1,self.width).astype(float)
        norm = np.linalg.norm(x,axis=1)
        _,j = self.tree.query(x/np.where(norm>0,norm,1.)[:,None])
        ids = j%len(self.bodies)
        b = self.bodies[ids]
        amp = ((b*x).sum(1)/(b*b).sum(1)).astype(np.float32)
        err = np.square(x-(b*amp[:,None]).astype(np.float32)).sum(1)
        return ids,amp,err,norm

    def transplant(self,net,parts,selected):
        layers = []
        offset = 0
        for w,b,(ids,amp,err,norm) in zip(net.weights,net.biases,parts):
            h = len(b)
            keep = selected[offset:offset+len(ids)]
            offset += len(ids)
            tokens = []
            for i in reversed(range(self.depth)):
                m = np.full((len(ids),1<<i),-1,np.int32)
                m[keep] = self.tokens[ids[keep],(1<<i)-1:(2<<i)-1]
                tokens.append(m.reshape(-1,h,1<<i).transpose(0,2,1).reshape(-1,h))
            roots = list(_roots(_masks(len(w),h,tokens)))
            amps = (w[roots[0]],)+(np.empty(0,np.float32),)*(self.depth-1)+(amp[keep],)
            layers.append(TreeLayer(len(w),b.copy(),tuple(tokens),amps))
        return TreeNetwork(self.v,tuple(layers),net.divisor)

    def select(self,net,val,grammar,e=.005):
        parts = [self.fit(w) for w in net.weights]
        err = np.concatenate([p[2] for p in parts])
        norm = np.concatenate([p[3] for p in parts])
        order = np.argsort(err,kind="stable")
        n = int(np.searchsorted(np.cumsum(err[order]),e*e*np.sum(norm**2),side="right"))
        rel = np.sqrt(err)/np.where(norm>0,norm,1.)
        info = dict(total=len(err), donors=len(self.tokens),eligible=n,
                    median=float(np.median(rel)),local=[int(np.sum(rel<=r))
                              for r in (.005,.01,.025,.05)],probes=[])
        x,y = val
        ref = net.logits(x)
        while True:
            keep = np.zeros(len(err),bool)
            keep[order[:n]] = True
            g = self.transplant(net,parts,keep)
            r = read_tree(g.code())
            error = relative_error(net,r)
            if abs(error-np.sqrt(np.sum(err[keep])/np.sum(norm**2)))>1.e-9:
                raise ArithmeticError("transplanted body differs from selected projection")
            z = r.logits(x)
            changes = int(np.sum(z.argmax(1)!=ref.argmax(1)))
            delta = _nll(z,y)-_nll(ref,y)
            info["probes"].append([n,error,changes,delta])
            if not changes and delta<=.001 and error<=e:
                break
            if not n:
                raise ArithmeticError("no valid program")
            n //= 2
        info.update(retained=n,program=details(net,r,grammar))
        if info["program"]["witnessed"][-1]!=n:
            raise ArithmeticError("not a frozen donor template")
        return r,info


def run(root,out):
    out.mkdir(exist_ok=True,parents=True)
    books = dictionaries(root)
    data,_ = blocks()
    records,plans = {},{}
    for name in ("transfer","shuffled"):
        donors = [network(root,k) for k in DONORS]
        if name=="shuffled":
            donors = [shuffle(m,k+90000) for m,k in zip(donors,DONORS)]
        gram = FrozenExpressions(donors,books[name])
        for depth in (2,3,4):
            bank = Bank(gram,depth)
            tag = name+str(1<<depth)
            records[tag],plans[tag] = {},{}
            for seed in TARGETS:
                model = network(root,seed)
                g,row = bank.select(model,data["target_validation"],gram)
                records[tag][seed],plans[tag][seed] = row,g
            print(tag,[r["retained"] for r in records[tag].values()],flush=True)
    store(out/"retrieval.json.gz",records)
    test,y = data["test"]
    shifted = np.zeros_like(test).reshape(-1,8,8)
    shifted[:,:,:-1] = test.reshape(-1,8,8)[:,:,1:]
    scores = {}
    for tag,models in plans.items():
        scores[tag] = {}
        for seed,g in models.items():
            row = scores[tag][seed] = {}
            for split,x in (("ordinary",test),("left",shifted.reshape(-1,64))):
                z = network(root,seed).logits(x)
                row[split] = check(g,x,y,z,rate(y,z))[0]
    store(out/"retrieval_scores.json.gz",scores)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
