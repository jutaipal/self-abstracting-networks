# Model size, search barriers and regularisation

[Mission](MISSION.md) · [Experiments](README.md) · [Sources](SOURCES.md)

## Four questions that give different answers

For a fixed decoder let $s(a)$ count all bits in a deployable algorithm $a$. Record nonnegative losses $\pi(a,D)$ in each relevant context. For a subset $J$ of requirements define

$$
F_J=\{a:\pi_j(a,D)\le e_j\ \text{for each }j\in J\},\qquad
s_J^*=\min_{a\in F_J}s(a),\qquad
\Delta_J(f)=\min_{a\in F_J,\ \neg f(a)}s(a)-s_J^* .
$$

One algorithm must satisfy every constraint. If the unrestricted problem is infeasible the difference is undefined. If only the exclusion is infeasible report infinity in the declared language. For a finite optimum, $\Delta_J(f)\ge d$ precisely when every feasible candidate shorter than $s_J^*+d$ uses $f$. See [forced_iff](Cutoff.lean). As requirements are added, each minimum can only rise, but their difference need not. A feature may save bits and later become dispensable.

1. **Representation.** A hard size cap below $s_J^*$ excludes every acceptable answer. A search shortcut alone cannot repair that.
2. **Objective.** A linear price selects supporting lines of the lower convex envelope. Some efficient sizes are never selected, even with perfect optimisation. Sweep constraints as well as prices.
3. **Reachability.** An affordable global winner can require temporary loss along every allowed path. Specify the neighbourhood. A permitted composite edit can remove that barrier.
4. **Discovery.** Even with the right size and an allowed jump, the search still has to choose which terms to try. Size information can narrow this choice but cannot generally determine it.

Local Pareto optimality for a set of named objectives means that no neighbour weakly improves each and strictly improves at least one. A minimum for a weighted sum is another question. In the exact population test the local and global nondominated sets of all five objectives coincide at both tested radii, despite a barrier to a better scalar score.

## A size that every linear price skips

In [the finite population](README.md), fix the common prediction and denote the rare mean squared error by $R$. These are the efficient pairs in the primary code.

| Choice | Model bits | Rare MSE | Rare catastrophe probability |
|---|---:|---:|---:|
| A. Omit the rare effect | 6 | 4 | 0 |
| B. Use the short proxy | 11 | 3 | 1/4 |
| C. Use the exact triple | 17 | 0 | 0 |

For $J_\lambda=R+\lambda s$, B beats or ties A only if $\lambda\le1/5$ and beats or ties C only if $\lambda\ge1/2$. These conditions cannot coincide. [skipped](Cutoff.lean) checks the integer-weight form, including either weight zero. Nevertheless B is the shortest model meeting both mean and rare error limits. A hard budget of 11 bits also lets us select B by minimising mean error. This is an example of the established nonconvex-front limitation.

## Which shortcut earns its cost?

Define the barrier between two models as the smallest possible peak excess over the starting cost across paths of allowed edits,

$$
H(a,b)=\min_{P:a\leadsto b}\ \max_{v\in P}(J(v)-J(a)).
$$

Include the starting model. Report infinity for a disconnected target. An extra edge to $b$ makes the new barrier $\max(0,J(b)-J(a))$. Computing the edge or knowing that it exists still costs resources.

Hold the common predictor fixed. One move toggles one rare input and may freely refit its amplitude. The final support has three inputs. Every single-edit path from A to C must first visit two inputs. At such a pair the best amplitude is zero, costing 14 total bits and retaining error 4. The path through one true input, two true inputs, then the full triple attains this lower bound on peak cost when C wins. Thus when $11\lambda<4$, the barrier is exactly $8\lambda$. If zero-amplitude intermediate structures are forbidden the pair has error 5 and the barrier is $1+8\lambda$.

At $\lambda=1/4$, A costs 5.5, the cheapest two-input stage 7.5 and C costs 4.25. A direct proposal removes the 2-unit barrier. If its deployed expression needs $c$ **additional** bits, it still improves on A only for $c<5$. Five bits tie. A useful temporary hint can cost zero extra deployment bits if discarded after fitting an already encodable expression. Its search bill still applies. [Gates.lean](Gates.lean) checks these comparisons conditional on the stated costs. [barrier.py](barrier.py) independently solves the minimax path problem for two encodings and two policies on inactive parameters.

## Injection as a proposal under a fixed budget

In a restricted experiment there are $N$ equally likely targets. Each test reveals only whether its candidate is the target. Fix the random coins. Before the first hit every query is on the same all-miss path. With $b$ probes a blind method can hit at most $b$ distinct targets. [blind_bound](Cutoff.lean) proves the count. Averaging gives probability at most $b/N$ for $b\le N$, attained by sampling without replacement. This bound concerns a hit, with no free final guess. A method seeing gradients, partial scores, raw training examples or correlated side information can do better.

A screen proposes $k$ distinct candidates with probability $h$ of including the target. It costs $q$ evaluation units. Test all $k$, then allow $b-q-k$ uniform probes without replacement from the rest. Assume $0<k<N$ and $k+q\le b<N$. The exact probability of hitting the target is

$$
P_\mathrm{inj}=h+(1-h)\frac{b-q-k}{N-k}.
$$

It beats blind coverage exactly when

$$
\boxed{h>\frac{k(N-b)+Nq}{N(N-b+q)}} .
$$

[injection_iff](Cutoff.lean) checks the cross-multiplied comparison with $f=b-q-k$ fallback probes and $r=N-k-f$ untested candidates. For $N=56,b=12,k=4$, the threshold for $q=0,4,8$ is respectively 7.14%, 14.88%, 21.43%. At $q=4$ a random four-candidate injection hurts. If $q+k>b$ the whole shortlist policy is infeasible. The coverage theorem does not describe noisy ranking or confirmation. Those have separate experiments.

For an application define a value $V$ for a correct recovery and a loss $W$ for a wrong deployment. With changes relative to the same baseline, inject if

$$
V\,\Delta P(\text{correct}) - W\,\Delta P(\text{wrong})
> \Delta C_\mathrm{search}+\Delta C_\mathrm{data}+\Delta C_\mathrm{deployment}.
$$

Price all terms in common units or keep them as separate constraints. Count acquisition, rejected proposals, extra validation and any retained feature definitions. Amortise a reusable screen only over tasks on which reuse is justified. The fixed-budget calculation above already pays the screening fee in foregone trials. Avoid charging it twice.

## A smooth model with a stiff spring

This **separate** control supplies the right unit-magnitude feature $z$ to both solvers. A rare case of frequency $p>0$ has target $2z$. Other cases contribute no error. Each of the three scalar weights multiplies the previous output. Consider the population objective

$$
F(u,v,w)=p(2-uvw)^2+\ell(u^2+v^2+w^2),\qquad \ell\ge0 .
$$

A negative product cannot improve on zero. For a fixed positive product, equal magnitudes minimise the penalty by the arithmetic-geometric mean inequality, so it suffices to take $u=v=w=t\ge0$. Then

$$
F(t,t,t)-F(0,0,0)
=t^2\left[p(t-1)^2(t^2+2t+3)+3(\ell-p)\right].
$$

Consequently a strict improvement exists **if and only if** $\ell<p$. At equality $t=1$ ties zero. For every positive penalty the origin is a strict local minimum since the beneficial product is cubic while the penalty is quadratic. [Spring.lean](Spring.lean) proves the identity, threshold and a punctured neighbourhood on the balanced rational line. The real-valued reduction and gradient analysis here are analytic arguments.

Writing $\rho=\ell/p$, a balanced coordinate's gradient divided by $p$ is $2t(\rho-2t+t^4)$. The maximum of $2t-t^4$ on the nonnegative line is $3/2^{4/3}$, about 1.191. Between 1 and that value a nonzero local minimum survives but is worse than zero. Above it no positive stationary point survives. Temporarily boosting rare cases can escape a local trap, yet returning to the original weights can erase the gain.

With the same supplied $z$ and a single coefficient $a$, ridge fitting gives $a=2/(1+\rho)$. This changes the induced penalty on the realised coefficient from $3\ell |a|^{2/3}$ to $\ell a^2$. Thus this shortcut changes the objective in function space. Matching only the numerical weight decay across architectures is insufficient. An analytic unpenalised refit can realise $a=2$ in either parameterisation. Parameter norm is not model description length.
