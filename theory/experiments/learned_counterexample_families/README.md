# Numerical check of learned counterexample families

Run OPENBLAS_NUM_THREADS=1 python simulate.py. Executed locally using NumPy and SciPy, RNG seed 24017, 300 repetitions per size. Eight prior contexts, three latent groups of sizes 3,3,2, randomly sampled sign vectors, fixed unknown-to-learner context assignments and orientations, unknown random baseline per prior context (SD 10). Two independent halves of m variant identities each; first half learns grouping by centered covariance and threshold rho²/2, second constructs mean-centered signed templates. New context uses random group, baseline zero, d=m^(-5/16), rho=m^(-1/8). Energy comparator receives the correct zero baseline. Bonferroni two-sided threshold across all eight possible templates; nominal alpha .05. Same noise used for paired shared, null, and private evaluations, so those outcomes are not independent. The private vector is drawn independently of earlier groups. Group recovery includes correct edge orientations. A successful shared detection must choose exactly the correct group and pass the threshold. When a group is incorrectly merged, the representative edge sign heuristic is still applied, and the result counts accordingly. Alignment reported conditional on complete group recovery, squared cosine to true sign direction.

| m per half | group recovery | correct shared detection | energy-only power | null rejection | private declaration | alignment |
|---:|---:|---:|---:|---:|---:|---:|
|256|.070|.047|.103|.007|.017|.399|
|1024|.687|.213|.093|.013|.013|.319|
|4096|.983|.387|.083|.010|.010|.248|
|16384|1.000|.470|.067|.027|.027|.192|

Finite-size results agree qualitatively with the theorem: group recovery becomes reliable; detection improves even while each individual effect and template alignment shrink. Absolute power remains modest, not near one at the largest simulated dimension. Null and private rates are below nominal .05 in these trials; these rates are not proofs of calibration. The energy test is a specified comparator, not a finite-sample lower bound against every possible local test. The theory supplies an asymptotic mixture lower bound. No comparison against a joint latent-factor solver; grouping uses supplied common rho, fixed eight contexts, independent variants, exact disjoint groups, no continuous overlapping affinity or biological data. The private test is asymptotic at Gaussian threshold (or use the finite-sample inflated sub-Gaussian threshold in the analytical note).

The raw aggregate TSV is saved. No per-replicate dataset archive; generation is seeded and source retained. The simulation illustrates but does not verify the mathematical proof.
