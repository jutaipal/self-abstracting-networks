# DREAM PWM shape test, 19 December 2026

Start at the archived 50-motif alpha-only checkpoint with short-word
background. The 300,000 original training rows and 20,000 validation rows
are unchanged. All arms use eight Adam epochs, identical batch order within
seed, the same activation and the same trainable readout and alpha. Select
each epoch by validation MSE only. The 75,000 evaluation rows were reserved
from the validation shard before scoring, removing exact and reverse
complements of 2,501,207 inputs reconstructed by exclusions.py. No wider
homology filter. This is one yeast assay.

The first series (seed 1729, step .001) tests the existing TV leash, no
shape cap, fixed and adaptive KL budgets, and two spring designs each
with and without friction. The second series was added after seeing
continued learning and slow spring updates on validation. It triples
only the shape step. Its primary contrast is fast_kl_wide_polish versus
fast_leash at the same rate, averaged over the two shuffle seeds 1729
and 9071. Use mean loss per example across orders, then a paired normal
95% interval over examples. Do not average predictions. These seeds
change order only. Compare with the matched adaptive KL cap alone,
the same spring with friction, 20% TV, and no cap. The wider KL
budgets and 20% TV permit larger changes than 10% TV. Include a 0.04
fixed KL control for seed 1729. Hyperparameters are exploratory choices
made before scoring the confirmation set. No assumption of convergence.

Secondary outcomes are Pearson squared on the reserved rows, validation
movement, rare strong matches, and retrospective DREAM weighted metrics.
Rare means at least one peak of 100 or more in an archived leashed motif
with event frequency in (0,1%] on the 300,000 original training rows.
No test-based model selection. No challenge submission. Approximate
intervals condition on fits. Other comparisons are exploratory.
