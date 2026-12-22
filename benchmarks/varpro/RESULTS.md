# Variable projection pilots
Hypothesis: random downstream weights damage supplied detectors; conditional analytical fitting protects and refines them.
Original pilot: seeds 0–7, 512 train, 4096 test, 300 steps. Mean clean MSE / signed weakest cosine: random .89820/.36647; ridge init .00122/.99993; varpro .00164/.99992; frozen .00028/1.
Extension: seeds 16–31, 1000 steps, same sample sizes. Mean clean MSE / absolute weakest slot cosine / best absolute weakest cosine:
```
imperfect random .22498777 .26627939 .30804099
imperfect ridge_init .06682616 .56702441 .58910818
imperfect varpro .01400746 .92639647 .92639647
imperfect frozen 9.97562574 .90454806 .90454806
missing random .22170912 .07370238 .13604578
missing ridge_init .08509585 .24324246 .28830461
missing varpro .02739901 .31843856 .33185997
missing frozen 8.77919170 .29120206 .33375136
permutation random 44.05968596 .53047572 .61791466
permutation ridge_init 43.90539876 .68321458 .70438509
permutation varpro 47.60857746 .51068405 .56169963
permutation frozen 42.30773959 .85399161 .85399161
```
Repeated projection helps refine imperfect detectors, but missing weak detector remains poorly recovered. Permutation does not yield good prediction; cosine alone is not evidence because initial detectors contain truth. Toy Gaussian tanh model, not CNN; steps matched, compute not matched. Missing case uses a different perturbation draw. No mechanism-specific effect calibration yet. Run scripts with OPENBLAS_NUM_THREADS=1 to regenerate raw TSVs. Next test CNN with supplied PWMs and missing features.
