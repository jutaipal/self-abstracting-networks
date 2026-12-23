# Limiting drift alone can damage prediction

Synthetic Gaussian input scores, three output contexts and ten paired
seeds per stage. Each seed uses 768 fitting, 768 selection and 768 test
examples. A seed is the replication unit. These tests use the same family
of simulators across stages. No measured TF, expression or sequencing
data entered these experiments.

## Fresh fixed-angle comparison

[Raw results](confirmation.tsv) · seeds 701–710 · [Design](FOLLOWUP.md)

In the main stress case the teacher has a dominant component of magnitude
12 and a related omitted component of magnitude 7. The weak component
has magnitude 1. Its observed score is correlated with the dominant input
and a direction along which the dominant feature can change. All models
start with the same three anchors. The discovery models construct their
own alternatives from the training matrices.

| Model | Test excess MSE ↓ | Weak effect skill ↑ | Crossings /10 | Additions /10 |
|---|---:|---:|---:|---:|
| Free, three channels | .02603 | .451 | 9 | – |
| Free, four from start | .02275 | .628 | 8 | – |
| Fixed limit, three | .10872 | −.552 | 0 | – |
| Fixed + random proposals | .04641 | .555 | 0 | 9 |
| Fixed + spectral proposals | .01512 | .904 | 0 | 10 |
| Same, ordinary residual screening | .01512 | .909 | 0 | 10 |

- Test excess MSE is squared prediction error against the noiseless
  teacher, averaged over samples and contexts. Weak skill is one minus
  squared error in the predicted effect of increasing the weak score by
  one, divided by the squared true effect, summed over matched test
  backgrounds and contexts before division. Zero corresponds to predicting
  no change. Negative means worse. This is a functional test in score space.
- A crossing means that the weak channel ends closer in preactivation
  correlation to the original dominant anchor than to its own. A network
  could swap channels while preserving function. This is why weak skill
  is measured separately.
- Compared with matched random proposals, spectral proposals reduced
  excess MSE by .03130 (paired SE .00818) and increased weak skill by
  .349 (SE .142). Both improved in 10/10 seeds. Against the wider model,
  the gains were .00764 (SE .00216) and .276 (SE .093), each in 7/10
  seeds. These are exploratory paired estimates without multiplicity
  adjustments. The wider model has a different optimisation path and
  no selection step.
- The additional projection against possible revisions was unnecessary
  here. Ordinary screening differed by only .0000064 in mean MSE.
  The candidate direction matters more in these tests.

## Attempts to falsify the explanation

| Case | Free MSE | Spectral MSE | Free skill | Spectral skill | Spectral additions /10 |
|---|---:|---:|---:|---:|---:|
| Omitted feature, aligned activities | .03231 | .01117 | .573 | .950 | 10 |
| Complete, slightly wrong anchors | .00937 | .00937 | .970 | .970 | 0 |
| Badly wrong dominant anchor | .01587 | .01133 | .716 | .954 | 10 |
| Permuted fitting and selection labels | 6.221 | 5.786 | −8.800 | −2.083 | 0 |

A small error in a strong feature alone did not reliably induce drift.
A missing large component created competition for an existing channel.
When the dominant prior was badly wrong, the algorithm added a feature
in every run even though the teacher required only three. A successful
addition therefore cannot identify a new physical mechanism. In that
condition the MSE advantage over unrestricted fitting occurred in only
4/10 seeds. Whole-output-row permutation preserved correlations across
contexts. The negative control gives no useful weak-effect recovery.
Ten null runs are too few to establish a low false-addition rate.

## Earlier stages and model selection

1. [Pilot](results.tsv), seeds 501–510. With a supplied nearby candidate,
   the unrestricted three-channel model crossed in 8/10 stress runs.
   The adaptive limit reduced crossings to zero but increased MSE from
   .020 to .065. Allowing expansion reduced it to .010. Both screening
   rules gave identical test errors across all 80 paired cases.
2. [Independent candidate search](replication.tsv), seeds 601–610.
   Without a candidate bank, the adaptive spectral model improved stress
   skill from .452 to .696 but had MSE .03539 versus .03462 for free
   fitting. The fixed-angle control gave .02650 and .916. This motivated
   the final fixed-angle comparison. The ordinary adaptive residual screen
   accepted one addition in ten permuted runs.
3. The final comparison was specified in commit a3f2f8a before evaluation.
   The subsequent command-line options preserved all 300 output records
   byte for byte on rerun. Eight unit tests passed on Python 3.12.16
   and NumPy 2.3.5.

## What to test next

Test on independent quantitative expression measurements with training-only
Autoseed scores and separately sourced priors. Include correlated feature
families and sequences where the weak feature varies independently of the
strong one. Compare a tuned unrestricted neural model, a wider model, a
fixed radius and the adaptive bound under equal validation and compute
budgets. Measure held-out prediction and response to independent
perturbations separately. A spectral proposal may exploit the Gaussian
design or the shared threshold used by the teacher and the learner.
