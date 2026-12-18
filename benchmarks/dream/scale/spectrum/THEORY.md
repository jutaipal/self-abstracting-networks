# The value of a distinction

Take a noisy estimate Z=theta+epsilon in orthogonal coordinates. In a
block g of dimension d_g, write E_g for squared signal length and V_g
for expected squared noise length. Assume mean-zero noise and fixed
blocks. Shrink the estimate in each block by a scalar a_g.

    R_g(a) = (1-a)^2 E_g + a^2 V_g
           = E_g V_g / (E_g+V_g) + (E_g+V_g)(a-a_g*)^2
    a_g*   = E_g / (E_g+V_g).

Drop zero-mass blocks. Pooling forces the same multiplier a* on all
children, the weighted mean of the a_g* with weights W_g=E_g+V_g.
The exact excess risk of the best shared multiplier over separate
oracle multipliers is therefore

    gain = sum_g W_g (a_g* - a*)^2
         = sum_{g<h} W_g W_h (a_g* - a_h*)^2 / sum_g W_g.

The first equality follows by completing the square. Expand the
weighted variance to obtain the second. The identity telescopes down
any refinement tree. Two blocks with equal signal-to-noise ratio can
share a shrinkage rule without loss, even if their coefficient vectors
look unrelated. Small blocks with different reliability can be worth
preserving. This is a criterion for sharing estimation strength, not
a criterion for equating coefficients or identifying causal mechanisms.

There is an exact price for learning the partition as well. For
multipliers estimated independently of the final noisy Z, subtract
the expected fine estimation penalty sum W_g E[(estimated a_g-a_g*)^2]
from the gain and add back the coarse estimation penalty. A positive
difference favours splitting. For correlated fitting and selection
this formula needs additional terms. The benchmark uses the same
training observations for discovery and fitting, so measures net value
by held-out losses. No priority claim for quadratic shrinkage.

## A basis with no repeated translations

Assign A,C,G,T to 00,01,10,11. For a two-bit label u let h_u(x) be
(-1) to the binary dot product of u and x. The four letter functions
have identity Gram matrix under a uniform letter. The zero label
is the constant. Products across distinct positions are orthonormal
under the uniform product distribution.

Index a pattern by its labels from first through last nonconstant
position. Both ends must be nonzero. Interior labels may be zero.
For each possible placement t, let H_t be the corresponding product.
No two distinct (pattern, placement) pairs give the same nonconstant
full-length label string. Hence pooled features

    F = sum_t w_t H_t

are orthonormal across patterns whenever sum w_t^2=1. For any one
pattern a second orthogonal placement weight vector adds a new
orthogonal feature. We use a constant and a centred linear trend.
This is an exact identity even for overlapping placements. It follows
from orthogonality of the full label strings, not independence of
overlapping windows. The product-law extension in adapt.py whitens
the four columns while keeping the constant one fixed.

At maximum span K use the first nonzero label as anchor and pad
shorter patterns on the right with zeros. This gives 3 times 4^(K-1)
coordinates. A Walsh transform turns the whole coefficient vector
into one table of window effects. For a short suffix, only coefficients
with absent labels equal to zero contribute. This gives an exact
finite-length boundary rule. The transpose aggregates window
histograms then applies the same symmetric transform. No dense
sequence-by-feature matrix is required.

## The two strand subspaces

Reverse complementation acts on each pattern by reversing its unpadded
labels and multiplying by the product of signs of h_u(11). The linear
placement trend introduces one additional minus sign. This signed
permutation J obeys J^2=I and is symmetric. Its orthogonal projectors
are (I+J)/2 and (I-J)/2. Within span and degree we can thus share
evidence across strands while estimating the strength of each departure
from symmetry. The split gain above applies exactly in the ideal normal
means experiment. It motivates, but does not establish, a gain on real
promoters.

## How evidence is estimated

For a fixed response residual and independent rows, compute centred
sample covariances between features and response in two halves, dividing
each by its sample size minus one. Within each fixed subspace the
expected inner product of the two estimates equals squared population
covariance norm, by independence. In the orthonormal case this equals
squared projection energy. Under correlated design it need not equal
coefficient energy. Dividing by rank and truncating below at zero gives
a heuristic variance per direction. The shared base was fit on the
whole training split, so residual cross-products are also dependent
and are not unbiased certificates. Negative values and zeroed bins
are kept in the exported diagnostics. Cross-fitting is a useful control.

For variance t use ridge penalty noise/t, eliminating zero-t coordinates.
The implementation solves the actual centred regression equations by
conjugate gradients, preconditioning by sqrt(t/(N t + noise)). The
scalar noise setting is a validation-selected regularizer. The empirical
Gram is not assumed to be the identity during the solve. The algebra
tests enumerate the 1024 length-five words and compare with dense ridge.
