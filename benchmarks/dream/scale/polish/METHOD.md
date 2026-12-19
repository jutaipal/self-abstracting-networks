# Testing how much a feature may change

## The reference model

The input for each column is its probability vector after a learned
positive power alpha, normalised to sum to one. Call it $p$. The shape
update $d$ gives $q=\operatorname{softmax}(\log p+d)$. A fixed leash
interpolates between $p$ and $q$ until each column obeys
$\frac12\sum_b|q_b-p_b|\le L$. The limits in the study are 0.1 and 0.2.
The readout and alpha can change in every arm. Even a stuck shape can
therefore have a changing effective probability vector.

We reimplemented the parent scan and Adam update in C++ and NumPy to
make repeated comparisons feasible on CPU. A scan takes the maximum
over all legal placements on both strands, breaking ties by first site.
The exponential activation, clipping, short-word background and training
feature scalings match the parent. Scans accumulate in float32 and
optimisation uses float64. This is a matched rerun of the 10% rule.
It is not bitwise identical to PyTorch. The alpha-only validation MSE
replays at 3.439531 and the two-epoch leash at 3.377882 compared with
3.37711 in the original run. All reported comparisons use the same engine.

## Repeated evidence

For a fixed feature with $w$ columns define a local norm

$$
\|v\|_p^2=\frac1w\sum_c\left(\sum_b p_{cb}v_{cb}^2
-\left(\sum_b p_{cb}v_{cb}\right)^2\right).
$$

Adding a constant to a column's logits has no effect. On the quotient
by these constants this is the Fisher norm. Expanding the log partition
function shows that the mean column KL divergence of a small displacement
is $\|v\|_p^2/2$ to second order.

At the initial checkpoint average the shape gradients in four disjoint
training blocks. Use the dual norm, averaging squared gradient entries
divided by $p$ over columns (the gradient sums to zero in each column).
Let $A$ be squared norm of the mean and $V$ the sum of squared deviations
from the mean divided by 12. Use $r=\max(0,1-V/A)$ with a numerical
floor on $A$. This is a heuristic for agreement. The starting checkpoint
was itself trained on these rows. Reuse of training inputs makes these
scores unsuitable as independent statistical certificates.

Divide the mean gradient by $p$ to define one common direction per motif.
Keep an Adam step along it and multiply the perpendicular component by
$0.25+0.75r$. The direction stays fixed during training. This procedure
can suppress real changes that become visible later. It also performs an
extra training-only gradient pass for the methods using agreement.

## Spring and friction

Let $x$ be the previous displacement and $z$ the proposed Adam displacement.
For spring stiffness $k$ and friction $f$ minimise

$$
\tfrac12\|y-z\|_p^2+\tfrac{k}{2}\|y\|_p^2+f\|y-x\|_p.
$$

Set $F=z-(1+k)x$. Completing the square in $y-x$ reduces the problem to
radial shrinkage. For $\|F\|_p\le f$ take $y=x$. Otherwise take

$$
y=x+\frac{1-f/\|F\|_p}{1+k} F.
$$

Friction resists motion from the previous state. The spring pulls towards
the original shape. The closed form is exact for this proximal step.
Adam moments still update while displacement is stuck. A separate static-only
ablation releases to $z/(1+k)$ once the threshold is crossed, so it has no
sliding resistance. Neither update is a full mechanical simulation.

## Information budgets

Replace the column cap by an average KL budget for each motif. For rays
$q_s=\operatorname{softmax}(\log p+s d)$, the derivative of
$D_{KL}(q_s\Vert p)$ is $s\operatorname{Var}_{q_s}(d)$. A common ray
factor for all columns of a motif can therefore be found by bisection.
Use 14 iterations and return the feasible endpoint. The KL constraint
can allow an individual column to move considerably farther than the TV
leash. A lower prediction error could come from that extra freedom alone.

| Method | Bound | Spring k | Friction f |
|---|---|---|---|
| leash, wide_tv | TV 0.10 or 0.20 | 0 | 0 |
| free | None on shape | 0 | 0 |
| spring, spring_drag | TV 0.10 | .001 | 0 or .00008 |
| polish, polish_drag | TV 0.10 | .00010 + .002(1−r) | 0 or .00008 |
| kl_fixed, kl_constant | Mean KL .01 or .04 nats | 0 | 0 |
| kl_adaptive | .001 + .015r⁴ nats | 0 | 0 |
| kl_wide | .002 + .05r⁴ nats | 0 | 0 |
| kl_wide_polish, kl_wide_drag | .002 + .05r⁴ nats | .00005 + .0007(1−r) | 0 or .00004 |

The TV variants use the initial metric for the spring. The KL variants
use the current alpha-adjusted anchor and apply the budget after the
proximal step. A binding budget can override sticking. For the fast
KL drag fits the threshold produced very few fully stuck
steps, so their comparison tests mostly sliding resistance. The
static-only runs test actual stopping at two thresholds.
