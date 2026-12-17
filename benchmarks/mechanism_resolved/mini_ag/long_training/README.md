# MR001 mini AG: long training control

Question: is the 36k-parameter CNN's poor MR001 result caused by too few epochs?

Runs: `../run.py` unchanged, `python3 run.py SEED 150`, seeds 41001 and 41002 (the original 6000-sequence datasets).
Second arm: identical except cosine learning-rate decay over the 150 epochs (`cosine_lr.patch`, 2 lines).
CPU, PyTorch 2.16. Epoch 1 reproduces the stored trace exactly; later epochs differ slightly (CPU numerics).

| arm | seed | best epoch | functional /40 | rarest-quartile ratio | excess MSE |
|---|---|---|---|---|---|
| constant LR | 41001 | 12 | 5 | 0.11 | 6.42 |
| constant LR | 41002 | 13 | 3 | 0.06 | 7.41 |
| cosine LR | 41001 | 10 | 4 | 0.06 | 6.27 |
| cosine LR | 41002 | 14 | 4 | 0.06 | 7.38 |

Validation MSE is lowest at epochs 10 to 14 and rises to about 13 by epoch 150: the CNN overfits 6000 sequences.
Longer training does not close the gap. See `../learning_curve/` for the effect of more data.

Files: `mini_ag_150ep_summary.tsv` (all methods, both arms), `mini_ag_150ep_val_traces.json` (per-epoch validation MSE).
