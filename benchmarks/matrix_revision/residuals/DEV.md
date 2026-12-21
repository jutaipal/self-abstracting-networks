# First test of the matrix representation

[560 fits](dev/results.zip) at a474b56 on seeds 9101–9108. In the
n=1024 deep case, mean net intervention skill was .986 for ungated
exploration with orthogonal readout shrinkage versus .088 when every
ancestor had to approve a refinement. But root-residualised raw scoring
(.994) and conventional ridge (.990) were competitive or better. The
orthogonal arm had clean MSE .00263, versus .00123 for raw gating.
At n=256 the same three net scores were .940, .979 and .940. Every
method with unrestricted access except the merged model recovered all
three deep private interventions at n=1024 using the half-error criterion.
The null and whole-row permutation are retained. The unpenalised
baseline has identical clean MSE across active cases because the design
is correctly specified and the same noise is used in matched conditions.

## Next test, frozen before fresh seeds

Orthogonalisation gives nicely separated prediction components but
can rotate one true sparse effect into multiple components. Test a
different quantity for deciding which feature to suppress. Compute the
conditional evidence against **all other raw columns**, from the dual
basis, preserving orthogonal storage for prediction. It should be
independent of ordering among peers. Include the same soft gate with
a final joint ridge refit. Use all previous controls. Retain the same
noise level and test both the original unit signals and a harder .3
effect scale at depth three. Fresh paired seeds 9301–9324 at n=256 and
1024. Primary comparison is deep .3 at 1024 against root-residualised
raw gating and ordinary ridge on clean error, net skill and private
recoveries. Also keep the whole-row permutation and weak-null controls.
Test learning a split separately on previously unseen rows with a
misaligned initial direction and a fixed number of gradient steps.
