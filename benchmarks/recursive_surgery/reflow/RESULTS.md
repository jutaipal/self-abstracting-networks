16 paired seeds. Lower is better. Projection adds no clear benefit over separate penalties. The old bank alone transfers best on average. Reflow retains some exceptions but strongly attenuates them. Permuted labels give no rare contrast benefit. Seed 61001 unpermuted reproduced within floating point tolerance.

For old O and new N, iterate T += Oᵀ(N−OT)/trace(OᵀO), then R=N−OT. For any b,c, Ob+Nc=O(b+Tc)+Rc. Thus projection changes the ridge penalty geometry while preserving the prediction space. Split uses [O,N] and reflow uses [O,R], both tuning two penalties. The grid selection is discrete. Only frozen synthetic representations and their linear readouts are tested here.

Rare and null are paired subtype 0 versus 1 effect MSE in families with and without exceptions. Nuisance is mean squared half-change under nuisance sign reversal. Transfer tests unseen subtype 7.

```
perm 0 iid transfer rare null nuisance
old [0.098166 0.040661 1.       0.       0.      ]
new [1.123421 7.888628 0.817653 0.592402 0.426462]
concat [0.420005 0.458687 0.52262  0.311492 0.189956]
project [0.408371 0.26363  0.513195 0.307282 0.187213]
split [0.094528 0.044908 0.826481 0.009979 0.004128]
reflow [0.094434 0.044584 0.82535  0.00979  0.004145]
reflow minus split [-9.41645063e-05 -3.24283822e-04 -1.13063964e-03 -1.88573452e-04
  1.72012376e-05] paired SE [1.37551441e-04 4.69800250e-04 1.08637913e-03 1.82749358e-04
 1.71242045e-05]
perm 1 iid transfer rare null nuisance
old [7.652105 7.473723 1.       0.       0.      ]
new [7.71597  7.476042 1.057284 0.05014  0.021529]
concat [7.657429 7.456225 1.061314 0.03914  0.015922]
project [7.61988  7.431382 1.045261 0.024529 0.007861]
split [7.687153 7.484521 1.055567 0.036297 0.015908]
reflow [7.681989 7.484048 1.066619 0.039272 0.01563 ]
reflow minus split [-0.00516419 -0.00047338  0.01105248  0.00297441 -0.00027785] paired SE [0.00666715 0.0060254  0.01019948 0.00226753 0.00041951]
```