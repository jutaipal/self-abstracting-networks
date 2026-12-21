# Separating exploratory motion from predictive support

21 December 2026. Parent matrix-predictive-credit at d94b02cdfa20334084ffa0a3d5bda47dde4ba5fb. Preserve all existing files.

## Audit before development

The original credit_results.zip is retained in the user's Library. Run
`nohup python audit.py /path/to/credit_results.zip` with one BLAS thread.
The audit recomputes means, checks exact case/arm coverage and hashes, then
replays all six requested controls at n=256 and 1024 for seed 5101.
Columns in audit.txt after case and mode are clean MSE, hidden skill, net
skill, decoy MSE per column, noisy R² and archived seconds. Parent tests
(5 fog, 8 credit) passed after retrieving all imports.

The diagnostic (diagnose.py, seeds 5101–5108) varies only the joint-stage
base ridge, retaining the original warm-up. Columns after ridge in
diagnose.txt are MSE, mean absolute hidden angle error, average hidden and
decoy output norm, and mean absolute parent angle error. Lowering ridge
from 1e-5 to 1e-9 dropped edge MSE from .01409 to .000878. This is a
diagnostic on old seeds. It motivates a stronger baseline and a hypothesis
that global ridge on large coefficients distorts the representation.

## Development plan

* Dev seeds 6101–6108, original rare 120:1 with rho=.97 and n=256 and 1024.
  Include whole-output training and validation row permutations, retain
  independent test rows, and check a weak-signal null with main effects intact.
  Use elapsed fit seconds separately from evaluation. No test labels,
  latent family indices or true effects in fitting. Fit all requested controls.
  Legacy soft_gate and all_gate see 512 extra validation rows to select ridge.
* First separate the role of shrinkage on supplied vs unknown features
  from the role of motion. Include a joint-stage lower ridge control and
  fixed candidates. Test evidence from a candidate projected against
  alternative predictions, with its own penalty removed. Use its conditional
  direction to revise it continuously, with independently shrunk prediction.
  Include frozen and coupled movement matched to the new readout.
* Use held-out hidden-only and decoy-charged net skill separately, hidden
  response error, decoy MSE, clean MSE, noisy R², and the number of private
  responses with error below half of their own power. A tiny response with
  the right sign can pass the older recovery measure. Also measure true
  angle error to disambiguate coefficient compensation from feature repair.
* A strong result for the motion hypothesis requires simultaneous improvement
  in hidden and net skill and clean MSE over the improved simpler control,
  and better features than fixing candidates or tying motion to support.
  Separate feasibility of multiplication-only updates from any speed claim.
  Use fresh paired seeds for confirmation. Treat repeated conditions on one
  seed as dependent. Expand training sizes, masking, misspecification and
  null controls only after the first pilot. Preserve failures and outliers.
