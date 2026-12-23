# Recursive surgery pilot
32 seeds 51000–51031, 1024 training, 4096 test, 128 supplied noisy detectors, 12 active. Fixed ridge penalty 1. Top 12 is a privileged evaluation budget, not verified discoveries. Recursive selection is matching pursuit with joint ridge refitting, not a new algorithm.
Mean clean MSE / true top12 / weak top12:
```
base onepass 4.56008213 4.59375 2.59375
base recursive 4.60765685 5.875 3.875
base joint 4.94176755 5.59375 3.59375
permutation onepass 11.95257624 1 0.875
permutation recursive 12.00838972 1 0.875
permutation joint 12.84146067 1.03125 0.90625
```
No de novo discovery, no CNN training in this pilot, no independent acceptance gate, no matched compute or tuned ridge. Next: alternate gradient discovery and analytical refits with held-out evidence, compare against matching pursuit and joint regression. Reproduce with OPENBLAS_NUM_THREADS=1 python pilot.py.
Previous CNN surgery pilot (8 seeds, 512 train, 4096 test): mean MSE / conditional MSE: original 15.24177558 / 4.6731305; refit 13.1985194 / 7.90157798; insert 15.24018775 / 4.72496354; replace 13.31620127 / 9.41773273. Top5 genuine remaining candidates 1.375 before vs 4.625 after privileged subtraction. No autonomous discovery established.
