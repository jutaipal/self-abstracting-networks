"""All fitted maps are differentiable Torch operations. Rows are observations."""
from typing import NamedTuple
import torch


class Basis(NamedTuple):
    q: torch.Tensor          # orthogonal innovations in training space
    t: torch.Tensor          # transports raw features to innovations
    c: torch.Tensor          # ungated evidence in response coordinates
    error: torch.Tensor      # irreducible training residual for this dictionary

    def predict(self, x, gates):
        return x @ self.t @ (gates[:,None]*self.c)

    def queries(self, f, masks):
        """Column j asks about f_j after projecting away channels masks[:,j]."""
        return f.T @ self.error + ((f.T @ self.q)*(1-masks.T)) @ self.c

    def deletion(self):
        """Factors E, D, B for the residual after each RAW input is deleted."""
        dual=self.q @ self.t.T
        return self.error,dual,(self.t @ self.c)/dual.square().sum(0)[:,None]


def basis(x,y,lift=0.,rounds=None):
    """Unpivoted parallel orthogonalisation, full rank or positive scalar lift.

    Include sqrt(lift) I and zero labels for ridge in the augmented space.
    For a fixed lift and bank width the graph has no data-dependent branches.
    """
    m=x.shape[1]
    eye=torch.eye(m,dtype=x.dtype,device=x.device)
    if lift:
        x=torch.cat((x,lift**.5*eye))
        y=torch.cat((y,y.new_zeros((m,y.shape[1]))))
    upper=torch.triu(torch.ones_like(eye),diagonal=1)
    scale=torch.rsqrt(x.square().sum(0))
    q,t=x*scale,eye*scale
    for _ in range(m-1 if rounds is None else rounds):
        mix=eye-upper*(q.T@q)
        q,t=q@mix,t@mix
        scale=torch.rsqrt(q.square().sum(0))
        q,t=q*scale,t*scale
    c=q.T@y
    return Basis(q,t,c,y-q@c)


def fragments(roots,logits,depth):
    """All soft tree splits by level. Each node returns one contrast.

    roots: n by k, logits: n by k*(2**depth-1), ordered breadth first.
    No branch is ever pruned during analysis.
    """
    nodes=roots
    features=[nodes]
    start=0
    for _ in range(depth):
        end=start+nodes.shape[1]
        delta=nodes*torch.tanh(logits[:,start:end])
        features.append(delta)
        nodes=.5*torch.stack((nodes+delta,nodes-delta),dim=2).flatten(1)
        start=end
    if start!=logits.shape[1]: raise ValueError("Unexpected context count")
    return torch.cat(features,1),nodes


def ancestors(k,depth,device=None,dtype=torch.float64):
    """Columns index queries, rows index their strict ancestors."""
    m=k*2**depth
    a=torch.zeros((m,m),dtype=dtype,device=device)
    for j in range(k,m):
        parent=j-k if j<2*k else k+(j-2*k)//2
        a[:,j]=a[:,parent]
        a[parent,j]=1
    return a


def support(c,variance,ratio=16.):
    """Posterior-mean factor for a unit column with a Gaussian slab and inactive state."""
    q,p=c.shape
    r=ratio/(1+ratio)
    log_odds=.5*(r*c.square().sum(1)/variance-p*c.new_tensor(1+ratio).log())-c.new_tensor(q).log()
    return r*torch.sigmoid(log_odds)


def permits(b,k):
    n,p=b.error.shape
    v=b.error.square().sum()/((n-1-b.q.shape[1])*p)+1.e-12
    return torch.cat((b.c.new_ones(k),support(b.c[k:],v)))


def fit(x,y,k):
    """Centre on training rows, then transport a single prediction matrix."""
    xm,ym=x.mean(0),y.mean(0)
    b=basis(x-xm,y-ym)
    g=permits(b,k)
    weight=b.t@(g[:,None]*b.c)
    return weight,ym-xm@weight,b,g


def conditional(x,y,b,k,joint=True):
    """Order-independent decisions on original columns, output in Q coordinates.

    Pass centred full rank x,y and the unlifted basis b. First k columns
    define the shared subspace. No dependency on the number of levels.
    """
    n,p=y.shape
    raw=b.t@b.c
    norms2=b.t[k:].square().sum(1)
    variance=b.error.square().sum()/((n-1-x.shape[1])*p)+1.e-12
    g=support(raw[k:]/torch.sqrt(norms2[:,None]),variance)
    if joint:
        # Solve the simultaneous penalised problem by orthogonalising a lift.
        penalty=torch.sqrt((1-g)/(g*norms2))
        pad=torch.cat((x.new_zeros((len(g),k)),torch.diag(penalty)),dim=1)
        a=basis(torch.cat((x,pad)),torch.cat((y,y.new_zeros((len(g),p)))))
        weights=a.t@a.c
    else:
        weights=raw[k:]*g[:,None]
        shared=b.t[:k,:k]@(b.q[:,:k].T@(y-x[:,k:]@weights))
        weights=torch.cat((shared,weights))
    return b.q.T@(x@weights),g
