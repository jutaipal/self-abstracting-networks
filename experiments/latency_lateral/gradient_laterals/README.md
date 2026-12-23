# Latency x wiring x lateral pilot (exploratory, 2026-12-23)
Prompts: (1) "natural neural networks are good at self-abstracting because the neurons are slow, so shorter paths win. is there an equivalent in anns?" (2) "consider also lateral effects, as in natural neurons, would weak connections within layer help in self-abstraction?"  Model: Claude Opus 5.6.
Run: `nohup /path/to/run.sh > run.log 2>&1 &` (about 35 min on 2 cores; overwrites tables). Python 3.13.18, torch 2.16.0+cu132 numpy 2.5.3 pandas 3.0.5.
Dev seeds 900-902 set lambda and steps. Test seeds: shared 1000-1015, private 2000-2007, perm 3000-3007.
Test MSE is against noiseless targets on unseen item pairs; predicting the mean gives about 1.
PRIMARY: fine_contrasts_*.tsv (error interpolated at training loss 0.2, sampled every 2 steps).
CAUTION: test20 in contrasts.tsv/res_*.tsv was sampled every 20 steps; small lateral effects there were rounding artefacts. Added after seeing the coarse results. test_end is not matched on training loss.
Limits: one tiny task; abstraction route is longer than the direct route by construction; backprop-trained laterals only, no Hebbian rule; the strength sweep has no random-lateral control at 0.1 or 0.9 and no fine re-measurement.
