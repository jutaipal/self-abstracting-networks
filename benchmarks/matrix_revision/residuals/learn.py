"""Can gradients discover one split direction? No supplied correct splitter."""
from pathlib import Path
import csv
import torch
from matrices import fragments,basis,permits

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)


def optimise(x,z,y,w,steps=20):
    # Unroll the exploration updates without a detach, including their derivatives.
    for _ in range(steps):
        h,_=fragments(x,z@w,1)
        b=basis(h-h.mean(0),y-y.mean(0))
        score=b.c[1].square().sum()/len(x)
        g,=torch.autograd.grad(score,w,create_graph=True)
        w=w+.5*g
        w=w/torch.sqrt(w.square().sum()+1e-12)
    return w


def trial(seed):
    rng=torch.Generator().manual_seed(seed)
    def normal(*shape):return torch.randn(*shape,generator=rng)
    # Isotropic truth, no prescribed starting correlation.
    target=normal(6,1)
    target=target/target.norm()
    def sample(n):
        x,z=normal(n,1),normal(n,6)
        y=120*x+x*torch.tanh(z@target)
        return x,z,y
    x,z,clean=sample(256)
    y0=clean+.30*normal(256,1)
    xx,zz,truth=sample(1024)
    private=normal(1024,6)
    actual=xx*(torch.tanh(private@target)-torch.tanh(zz@target))
    for perm in (False,True):
        y=y0[torch.randperm(len(x),generator=rng)] if perm else y0
        start=torch.eye(6)[:,:1].clone().requires_grad_()
        final=optimise(x,z,y,start)
        for mode,w in (("start",start),("learn",final)):
            bank,_=fragments(x,z@w,1)
            held,_=fragments(xx,zz@w,1)
            b=basis(bank-bank.mean(0),y-y.mean(0))
            gates=permits(b,1)
            coef=b.t@(gates[:,None]*b.c)
            pred=y.mean(0)+(held-bank.mean(0))@coef
            response=xx*(torch.tanh(private@w)-torch.tanh(zz@w))*coef[1]
            loss=(pred-truth).square().mean()
            # Check through the entire unroll. Never apply this test gradient.
            grad,=torch.autograd.grad(loss,start)
            if not torch.isfinite(grad).all():raise FloatingPointError(seed)
            with torch.no_grad():
                yield dict(seed=seed,permuted=int(perm),mode=mode,alignment=abs((w.T@target).item()),
                   gate=gates[1].item(),mse=loss.item(),r2=(1-loss/(truth-y.mean()).square().mean()).item(),
                   skill=(1-(response-actual).square().sum()/actual.square().sum()).item(),grad_norm=grad.norm().item())


if __name__=="__main__":
    rows=[r for s in range(9701,9717) for r in trial(s)]
    with Path("learn.tsv").open("w") as f:
        writer=csv.DictWriter(f,list(rows[0]),delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for perm in (0,1):
        for name in ("start","learn"):
            sub=[r for r in rows if r["permuted"]==perm and r["mode"]==name]
            print(perm,name,{k:sum(r[k] for r in sub)/len(sub) for k in list(rows[0])[3:]})
