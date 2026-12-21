# Independent reconstruction: predictive tradeoffs

Three exploratory panels of four seeds each (35001–35004, 35101–35104, 35201–35204), 256 inputs, 2048 training examples, independent and nested rules equally weighted. Run from this directory after copying ../ratio/ratio_run.py alongside the runners: `OPENBLAS_NUM_THREADS=1 nohup python independent_run.py --first 35201 --seeds 4 --out independent_third.jsonl > independent_third.log 2>&1 &`.

| Panel | Original MSE | Independent MSE | Original rare MSE | Independent rare MSE | Original guarded MSE | Independent guarded MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pilot | .38746811 | .40157057 | 3.27965762 | 3.07018015 | .38746811 | .40157057 |
| Replication | .36577237 | .37912660 | 3.44792557 | 3.20927508 | .54475448 | .48574142 |
| Third | .38061008 | .35898783 | 3.47258538 | 3.45651588 | .46717371 | .43687895 |

Third panel executed on CPU. All 48 pure-noise model evaluations across panels rejected by guard. Rare error improved in panel averages but overall error changed sign; no universal tradeoff or superiority established. Guard compares against constant using reserved half of validation; not a calibrated multiple-testing procedure. Rare MSE is unguarded; not direct mechanism identification. Independent half reconstructions share incoming proposals. Equal candidate counts do not imply equal FLOPs. Raw first two panels and runner archived here; third raw panel not yet uploaded. User request: redo and commit this as result that shows tradeoffs.
