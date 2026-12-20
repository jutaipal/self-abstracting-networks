# Complementary feedback pilot

Baseline: ../ratio/ratio_run.py at 2b6ac193b3b0a04f75125fa7090dd6c5fd7196c9 (copy alongside runner). Run `python complement_run.py --first 33001 --seeds 4 --out pilot.jsonl` and `python complement_run.py --first 33101 --seeds 4 --out fresh.jsonl`.

Fresh CPU replication (PyTorch 2.10.0, OPENBLAS_NUM_THREADS=1): overall/rare MSE original .383578/3.508325; ridge .378249/3.370461; damped .370815/3.208767; complement .387971/3.241317. All pure noise models rejected by guard in both pilots. Four seeds per panel, exploratory only. Guard reuses selection validation, so not a calibrated independent test. Next: independent confirmation of damping and matched random projector control.
