# Joint prediction after exploration

The shared operator in joint.py takes centred supplied features H, responses Y
and an n by q by T tensor of alternatives. It can also take non-angular
proposals. Residualise against supplied H, then compute the earlier Gaussian
integral using prior precision λ = marginal energy / g, so that the log
evidence for each alternative is

    ½ [A Σ⁻¹ Aᵀ / (d+λ) − p log(1+d/λ)].

Equivalently integrate the response coefficient with covariance Σ/λ.
Within each group W is the posterior over alternatives given presence,
P the probability of presence given an inactive state with prior odds q:1
against the group. The predictor takes the conditional mean direction
and projects its column against H to produce U. Its joint coefficient is

    B = (UᵀU + diag((λ + (1−P)d)/P))⁻¹ UᵀZ.

Here λ and d are recomputed on the compressed direction. Small numerical
floors are in code. With mutually orthogonal U this gives precisely the
shrinkage P d/(d+λ) times least squares. For a block of s identical unit
columns with common penalty η and shared correlation a, each coefficient
is a/(s+η). Aggregate amplitude s a/(s+η) is bounded for every s.
Individual true effects remain unidentifiable within that block.
For general U, the regularised squared loss at the solution cannot exceed
the loss at zero. These bounds concern the exact head with fixed inputs,
not the generalisation of arbitrary unrolled dynamics.

Test against a single fixed proposal (point), multiplication of angle by P
(attenuated), direct solves (joint_dense), use of conditional rather than
marginal energy in the amplitude prior (conditional), and one conditional
rescore (feedback) using exact matrix deletion of the candidate's current
mixture from the Gram of competing mixtures. Same eight development seeds.
Separate rotation accuracy from test prediction.
