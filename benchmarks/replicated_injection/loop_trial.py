"""Non-invasive checks of the pinned upstream one-register solver."""
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
from loop_check import verify
from graph_trial import generate
from graph_writer import packed, ir, GRAMMAR
from unified_ir import solve_nonlinear_fixpoint_1reg as solve


def jacobian(m,u,x,alpha,beta,gamma,reaction):
    if reaction=="fisher_kpp":
        b,db=u*(1-u),1-2*u
    elif reaction=="cubic_ac":
        b,db=u-u**3,1-3*u*u
    else:
        assert reaction=="tanh_diff"
        b,db=np.zeros_like(u),np.zeros_like(u)
    f=np.tanh(alpha*(m@u)+beta*b+gamma*x)
    return (1-f*f)[:,None]*(alpha*m + beta*np.diag(db))


def stress():
    """A known unstable linearisation and a near-limit but stable one."""
    for n in (2,4,8,16,32,64):
        for alpha in (.95,1.01):
            m=.96*np.eye(n)+.04/n
            for i in range(8):
                # Put the graph at batch position i to vary the parent's power seed.
                # Upstream returns only aggregate flags. Measure the per-position
                # estimate by calling the exact helper for this known Jacobian.
                from unified_ir import estimate_spectral_norm_power_iter as estimate
                norm=estimate(alpha*m,n_iters=12,rng_seed=i)
                flags=norm<.985 or alpha<.985
                if i==0:
                    sol=solve(m,np.zeros(n),alpha=alpha,reaction="tanh_diff")
                    assert sol.converged and sol.certified_contractive==flags
                cert=verify(m,np.zeros(n),np.zeros(n),alpha=alpha,beta=0.,gamma=.7,reaction="tanh_diff")
                assert cert.accepted==(alpha<.985)
                yield [n,alpha,i,norm,int(flags),cert.scope,float(cert.q)]


def experiment(seed,reaction,centred):
    rng=np.random.default_rng(seed)
    a,x=generate(rng,1,True)
    m=a[0]/a[0].sum(1,keepdims=True)
    z=ir.execute_program(GRAMMAR["x?*diff"],packed(a,x)).value
    d=np.zeros_like(z) if centred else x[0].copy()
    pars=dict(alpha=.55,beta=.25,gamma=.75,reaction=reaction)
    u=[]
    rows=[]
    for sign in (0,1,-1):
        drive=d+sign*.9*z
        sol=solve(m,drive,**pars)
        state=sol.state[0,0]
        J=jacobian(m,state,drive,**pars)
        sv=np.linalg.norm(J,2)
        rad=np.max(np.abs(np.linalg.eigvals(J)))
        now=perf_counter()
        cert=verify(m,drive,state,**pars)
        seconds=perf_counter()-now
        rows.append([seed,reaction,int(centred),sign,int(sol.converged),
                     int(sol.certified_contractive),sol.max_jacobian_norm,sv,rad,
                     sol.max_residual,cert.scope,float(cert.q),float(cert.residual),
                     float(cert.state_error) if cert.accepted else ""])
        u.append((state,seconds,cert))
    b,p,n=[z[0] for z in u]
    delta=(p+n)/2-b
    benefit=np.mean(delta**2)
    base=.5*(np.mean((p-b)**2)+np.mean((n-b)**2))
    risk=.25*np.mean((p-n)**2)
    np.testing.assert_allclose(base-risk,benefit,atol=1.e-13)
    # Local convergence does not establish unique global semantics. Count separately.
    same=all(e[2].accepted for e in u)
    global_all=all(e[2].scope=="global" for e in u)
    return rows,[seed,reaction,int(centred),np.count_nonzero(z),int(same),
                 int(global_all),base,risk,benefit],sum(e[1] for e in u)


if __name__=="__main__":
    dest=Path("results")
    start=perf_counter()
    def output(f,columns):
        w=csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow(columns.split())
        return w
    with (dest/"loop_stress.tsv").open("w",newline="") as f:
        w=output(f,"nodes true_norm index power accepted_parent scope q_bound")
        w.writerows(stress())
    check_s=0.
    with (dest/"loop.tsv").open("w",newline="") as f,(dest/"nonlinear.tsv").open("w",newline="") as h:
        w=output(f,"seed family zero_drive sign converged parent reported norm rho estimate_res scope q resid error")
        t=output(h,"seed family zero_drive nonzero accepted all_global rollback midpoint benefit")
        for family in ("tanh_diff","cubic_ac","fisher_kpp"):
            for centre in (True,False):
                for seed in range(52101,52165):
                    rows,delta,duration=experiment(seed,family,centre)
                    w.writerows(rows)
                    t.writerow(delta)
                    check_s+=duration
    print("elapsed",perf_counter()-start,"verification",check_s)
