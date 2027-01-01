# What geometry can a decimal expansion identify?

**A circle can be recovered conditionally. The observations do not select a unique geometry.** Five differential equations in the tested family generated the same value of π. After removing exponential growth or decay, all five shared one circular orbit. The extra measurement needed to identify a distance rule changed when I widened the family of rules.

[Mission assessment](MISSION_AUDIT.md) · [Protocol](PROTOCOL.md) · [Primary results](results.json) · [Adversarial tests](challenge.json) · [Invariants](invariants.json) · [Cross-checks](transfer.json)

## What went in

The constants were named in the question. The analyst supplied base 10, the decimal point, the families of programs, the meaning of a crossing, and later the geometric interpretations. Each solver saw only a truncated prefix, including the integer and 32 fractional places. The next 16 places checked the frozen forecast. Positions 49–148 were scored separately. Later sections are explicitly exploratory follow-ups.

The pilot used the unmodified H-ASA [math projector](../../san/hasa/math_graph_projector.py), [finite ambiguity resolver](../../san/hasa/finitist_graph_mdl.py) and [node codec](../../san/hasa/mdl_node_codec.py). The new [adapter](inverse.py) generated candidate numbers, performed interval arithmetic, encoded continued fractions and defined probes. This was a component experiment. The full orchestrator and SemanticComposer were outside the calculation.

## Results on the two requested constants

| Input or method | √2 | π |
|---|---:|---:|
| H-ASA position to digit, exact hits out of 100 | 11 | 9 |
| Causal H-ASA codec, bits per test digit | 3.402 | 3.443 |
| Uniform benchmark, bits per digit | 3.322 | 3.322 |
| Constant continued-fraction tail | 100/100 | Abstained |
| Positive linear or quadratic root | 100/100 | Abstained |
| First positive zero of a linear differential equation | Abstained | 100/100 |
| Programs matching 32 places, including integer | 1 | 5 |
| Programs matching only the fractional places | 5 | 5 |

Both raw regressions selected constants. The codec updated on past test tokens only. The exact forecasts passed all 16 confirmation places. The finite catalog held 1,256 programs giving 961 different truncated numbers. Plain enumeration yielded exactly the same candidate sets as H-ASA. Much of the predictive information came from choosing a suitable representation. No comparative advantage over enumeration follows.

- The decimal interval for √2 fixed the integer 1 followed by 41 partial quotients equal to 2. The projector fit a constant 2. Continuing this pattern gives $y=2+1/y$ and $x=1+1/y$, hence $x^2=2$. The polynomial search gave the same root. Removing the integer also permits four integer shifts in the catalog.
- The π prefix identified five programs and a single numeric continuation. Even two fractional places with the integer already gave the same five in this small catalog. This illustrates how much prior information a bounded search can encode.
- The catalog returned no match in 256 independent random fraction trials or 256 four-place block permutations, keeping each integer fixed. These controls only test this catalog. Shuffling the blocks preserves their contents and changes their order. Neither source number is a random sample of constants. No claims about normality follow.
- A deliberately changed first test digit passed every earlier check and broke exact prediction for both constants. Additional tests recovered √3 and the golden ratio and abstained on $e$. All precision blocks of one number have a common origin.

## How the circle appears

Search integer $a,b$ from −8 through 8 for the first positive zero of

$$
f''=af'+bf,\qquad f(0)=0,\quad f'(0)=1.
$$

Let $D=-a^2-4b$ and $u(t)=e^{-at/2}f(t)$. Substitution gives $u''=-(D/4)u$. Values $D\le0$ have no positive zero. The five matches were $(a,b)=(-4,-5),(-2,-2),(0,-1),(2,-2),(4,-5)$. They all give $D=4$. Thus

$$
\frac{d}{dt}\big[u^2+(u')^2\big]=2u'(u+u'')=0,\qquad u^2+(u')^2=1.
$$

The simplest program by $|a|+|b|$ was already undamped. Given simulated position and squared velocity on $0\le t\le3$, the projector returned $1-u^2$. On $3.1\le t\le6.5$, maximum error was $5.34\times10^{-14}$ compared with 2.395 for affine regression. As a follow-up I applied the analytic change of variables to all five programs, evaluated the series at higher precision and checked the same fit. Each returned the same expression with maximum error $2.23\times 10^{-16}$ or less. The uncorrected energy varied substantially in four of five cases. These are numerical checks on generated trajectories. The normalization came from the derivation above.

**Precision check.** To avoid calling a π or trigonometric routine to produce the candidate numbers, the adapter uses

$$
u(t)=t g(Dt^2/4),\qquad g(z)=\sum_{j\ge0}\frac{(-z)^j}{(2j+1)!}.
$$

On $[0,16]$, the alternating derivative tail gives $g'(z)\le -1/6+z/60-z^2/1680+z^3/90720<0$. The cubic is increasing and negative at 16. Opposite signs of $g(0)$ and $g(16)$ therefore bracket the first root. Integer bisection uses outward error checks. The first term ratio is at most $16/6$ and all subsequent ratios are at most $0.8$. With exact initial magnitude, each rounded magnitude incurs less than five working units of cumulative error. When a computed magnitude reaches zero the omitted alternating remainder also fits within five units. Both root endpoints give the same 148-place truncation after scaling. The separate evaluator checks against Machin's arctangent identity using rational bounds and against a decimal square root verified by squaring integer endpoints.

## Can one constant predict the other?

In a post hoc cross-check I took the recovered positive quadratic root as the diagonal of a Euclidean unit square. Inscribed and circumscribed polygons, starting at four sides and using 246 side-count doublings with outward rounding, enclosed the same **148 decimal places of π**. Conversely the normalized phase orbit runs from $(0,1)$ to $(1,0)$ in a quarter turn. Under Euclidean distance, its chord reproduced **148 places of √2**. Each routine received only its source program set. These are consistency checks. The geometric conventions alone suffice to calculate both numbers, so the exercise cannot establish that the digits supplied those conventions.

## Why further digits cannot settle the geometry

Give the observations concrete roles. In fixed coordinates let the first number measure the length of $(1,1)$ for a positive quadratic form $G$ with first diagonal entry 1. Let the second be the first return to the horizontal axis from $(1,0)$ under $\dot z=JGz$ with $J(x,y)=(-y,x)$. These assumptions tie time units to the chosen form.

$$
G=\begin{pmatrix}1&h\\h&k\end{pmatrix},\qquad
\|(1,1)\|_G^2=1+2h+k,\qquad (JG)^2=-(k-h^2)I.
$$

The return time is $\pi/\sqrt{k-h^2}$. Matching the two constants requires $k=1-2h$ and $k-h^2=1$, so $h(h+2)=0$. Even over unrestricted real coefficients there are exactly two solutions.

| Form | Diagonal length | Return time | Squared length of second axis |
|---|---:|---:|---:|
| $x^2+y^2$ | √2 | π | 1 |
| $(x-2y)^2+y^2$ | √2 | π | 5 |

These are two coordinate assignments of Euclidean geometry, related by a shear. The calibrated coordinate directions give their difference empirical meaning. Among 120 integer forms, three survived the diagonal alone, nine the crossing alone and two both. H-ASA chose the second-axis measurement in a tie with the other diagonal. Both simulated answers identified the corresponding form. Assuming both axes are unit already fixes $h=0$ within this family.

## A genuinely nonquadratic challenge

Allow a centrally symmetric unit ball with squared polar radius $s(\theta)=1+\epsilon\sin(8\theta)$, $0<|\epsilon|<1/33$. Define $F(r,\theta)^2=r^2/s(\theta)$ and let $\dot z=J\nabla(F^2/2)$. This extends exactly the same dynamics. The curvature numerator for $r=\sqrt s$ is $s-s''/2+3(s')^2/(4s)>0$. Hence the ball is strictly convex and defines a norm. Fourfold symmetry forces any quadratic form with this symmetry to be circular, whereas this radius varies.

Both axes still have length 1 and both diagonals length √2. On the unit orbit, homogeneity gives $\dot\theta=1/s(\theta)$, so the half-turn time is $\int_0^\pi s(\theta)\,d\theta=\pi$. The area is also π. Thus the two measurements and even the added axis measurement miss this departure from Euclidean geometry. The observation is a crossing time, with no assumption that π was measured as a circumference-to-diameter ratio.

In [the follow-up](challenge.py), each round compared the two quadratic survivors and a new pair of opposite perturbations. Each perturbation vanished in every direction previously checked. The probe generator enumerated primitive integer directions up to $|x|+|y|=8$. H-ASA minimized the largest remaining set, breaking ties in enumeration order. All four possible simulated outcomes were tested. Squared lengths were rounded to 0.0001.

| Round | Largest group with the old probes | Selected direction | Largest group after the new probe |
|---|---:|---:|---:|
| 1 | 3 | (2, 1) | 1 |
| 2 | 3 | (4, 1) | 1 |
| 3 | 3 | (3, 2) | 1 |

**General construction.** Given any finite list of additional directions $\theta_j$, multiply the sine by $\prod_{j=1}^m(\cos(8\theta)-\cos(8\theta_j))$. Its half-turn integral is zero by reflection. The product vanishes on the old directions and is nonzero elsewhere. Its absolute value is at most $2^m$ and its second derivative at most $2^m[8(m+1)]^2$ by the product rule. The code uses $|\epsilon|=1/[2^{m+1}(1+32(m+1)^2)]$, preserving positive curvature. Any finite directional checklist therefore admits smooth alternatives in this family. Detectability at fixed precision can disappear as the perturbations shrink. A useful stopping condition concerns disagreement on a specified prediction at a specified tolerance.

## Reproduction

Run from the research branch root with Python and NumPy. The initial two pilot runs used Python 3.12.16 and NumPy 2.3.5, took 0.84–0.87 s each inside the evaluator and reached under 31 MiB peak RSS. Timings exclude imports and follow-ups. The run used the four Git-blob-verified modules `math_graph_projector`, `frame_consolidator`, `finitist_graph_mdl` and `mdl_node_codec` under `san/hasa`, materialized as a namespace package. Full-package initialization and the full repository suite were outside this test.

```bash
nohup env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 bash -eu -c '
for task in evaluate challenge invariants transfer locus_audit
do
    python3 "experiments/decimal_geometry/$task.py"
done
' > decimal_geometry.log 2>&1
```

The five scripts replayed with byte-identical JSON and control CSV outputs. [Resource observations](resources.jsonl) are separate. The primary code uses seed 270101 plus source and replicate offsets. Numeric projector splits are deterministic in the pinned SAN code. [Controls](controls.csv) retain all 512 trials. Catalog tags are `[0,A,B,C,sign]` for $Ax^2+Bx+C=0$ and `[1,a,b]` for differential equations. No training data or model weights were downloaded.

The [protocol](https://github.com/jutaipal/self-abstracting-networks/commit/6751634a148be0a8f5850f5a5bafa45ac7102974) preceded the [initial evaluation](https://github.com/jutaipal/self-abstracting-networks/commit/d1066ecd240a10a307d6df788068ed0c9e4c400f). The [challenge, transfer and sensitivity analyses](https://github.com/jutaipal/self-abstracting-networks/commit/4e063b20354491ce3d2f93a793cd8ce1e6387dad) followed inspection of those results.
