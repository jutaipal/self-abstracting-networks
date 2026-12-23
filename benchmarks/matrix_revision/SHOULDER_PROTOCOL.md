# Can a local comparison stabilise a shoulder?

20 December 2026. Exploratory protocol following the 801–830 Linux results.
The [earlier shoulder work](https://github.com/jutaipal/self-abstracting-networks/blob/research-integration/workstreams/self_abstracting/analysis/shard_shoulders.md)
asks whether a second component exists. Here the starting dictionary already
contains two distinct features. Can both move during fitting without a
strong component appropriating its neighbour?

Use fixed original anchors. For each proposed centre compare its squared
distance to every competing anchor with the distance to its own anchor.
Keep at least half the original gap, then refit the readout. Only
violations trigger a correction along the corresponding pair difference.
The main comparison is against limiting all directions by the distance
to the nearest neighbour. Include unconstrained updates and frozen centres.

1. Fit a 2D mixture with unequal amplitudes and equal Gaussian widths.
   Give the weak centre no peak of its own. Test a common displacement
   perpendicular to the difference of the two anchors, a nearby omitted
   component, an accurate prior, a deliberately wrong anchor geometry
   and a no-weak-effect control. Measure clean held-out error, displacement
   and recovery of the weak contribution. Use 30 paired seeds 901–930.
2. Test on the previous nonlinear score benchmark with and without
   spectral expansion. Compare against the fixed 0.35 radian baseline
   and free fitting. Use fresh paired seeds 941–950. Check near and
   distant missing components, severe prior error and permuted outcomes.
3. These are exploratory controls. Use independent rows and training-only
   coordinates. Retain unsuccessful cases. A geometric guarantee alone
   cannot demonstrate prediction, feature existence or biological utility.
   Initial debugging seeds outside these intervals are excluded.

Record assumptions and any additions after inspection. Keep old code
unchanged. No claim of discovery of a previously unknown mathematical
operation is implied.
