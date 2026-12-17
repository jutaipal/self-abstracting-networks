# Mechanism recovery, overfitting and executed cost: PWM CNN pilot

17 Dec 2026. Motivation: CNNs already provide position-tolerant motif
filters; test the learning process rather than primarily the final
IID error. Use existing MR004 generator and intervention sequences
from revisable_pooling/retest.py, fresh seed 42006. Set gamma=0 for
this first pilot (main-effect-only truth, still degenerate PWM
motifs and context gates; pair implantation unchanged). 96 motifs,
84 nonzero main effects, 12 null controls, Gaussian noise SD2.
D=4500 for explicit discovery; train=6000, validation=1500,
test=2000 for all predictive fits. Compare conventional random-init
96-filter reverse-complement max-pooled sigmoid CNN, same architecture
initialized by recursive exact-word discovery, frozen seed filters
with joint ridge, supported pooled 96-family ridge, and oracle
true PWM ridge. Random and seeded CNN share architecture, trainable
shape/heads, AdamW, fixed 24 epochs, batch128, lr .003, weight decay
.01, select best validation checkpoint; fixed random seed. Report
6/12/24 epoch checkpoints and best epoch, not assume convergence.
One seed, one CNN initialization, modest CPU budget: no claim of
inherent architecture failure or converged best CNN. Final ridge
alpha 1/5/20/80 by validation; exact/pooled discovery uses D only.
Seeded filters: 9 positions, matched seed base score0, mismatches
-4.5, bias4.5, sigmoid of best window on either strand. Other
filters random Conv1d initialization with bias -1. Same two
context heads, linear output. No explicit pair model.
Evaluate IID excess risk (true signal) and noisy MSE; train excess
risk and train/noisy/test noise tracking E[(pred-truth)*noise];
matched insertion interventions with true collateral effects
accounted by true model, active context-specific quartile skill
and recovery (mean signed effect ratio in [.5,1.5], report counts
and ratios; recovery is functional, not proof of physical motif
identity or absence of an internal detector). Null intervention
MSE, final parameter/feature counts, timed end-to-end fit (include
discovery in seeded/frozen/pooled; exclude common data generation),
CPU inference on batch256 of identical raw sequences with warmup,
same threads, median of seven repeats; for pooled use actual
canonical 9mer sparse scan and ridge, for frozen/seeded/random use
actual convolution. Include measured training learning curve and
time to checkpoints; no inference speed claim from parameter
count alone. CPU wall time single environment, no matched compute,
no architecture sweep. Report time and accuracy together, no
retrospective tuning. The oracle receives true identities and is
not a fair discovery method. Next extend to full epistasis,
more seeds and optimized CNN controls, then larger real expression
data with motif-level perturbation tests and transfer.
