# Overnight extension screen, 19 December 2026

All 13 jobs completed, with 18 parent runs of 999 randomisations. The five-parent budget gives a within-job screening threshold of 0.01. Identical initial screens repeated at different depth limits are counted once below. The terminal six- and eight-node labels are size limits, not evidence of natural termination.

## Recursion

In whole worm, the six reciprocal four-cliques yielded one passing peak and three passing shoulders at six vertices. Only two shoulders produced passing eight-vertex children. Parent (3,3) produced two peaks and four shoulders, all containing AVAL, AVAR, PVCL and PVCR. Parent (7,96) produced two shoulders. One contained AVAL, AVAR and PVCL in every occurrence. No single neuron was obligatory for the other. The strongest initial peak (3,7) had minimum child p of 0.04. This is a within-run comparison of paths, not a prospective validation of shoulders.

The eight children collectively covered 20,224 distinct vertex sets. These sets overlap in neurons. Their multiplicity is not independent replication. The whole fly yielded six peaks and seven shoulders at six vertices covering 35,341 sets. All contain two mushroom body output neurons because all three starting cliques already contain them.

## Shared-input seed 602

The worm sensory screen had 16 seeds and no passing extension. The higher screen had 1,391 seeds. Peak (1,549) occurred 468 times against 45.85 expected, adjusted p 0.005. All 468 use AVAR in one role. Its best child scored p 0.015, missing the cutoff. In the six size- and edge-matched higher RNN layers, seed counts were 41, 91, 16, 11, 73 and 5. The same extension occurred 0, 0, 0, 0, 1 and 0 times respectively. Model 8101 alone passed with a different peak (32,96), 87 versus 12.96 expected, p 0.01. This pattern occurred 1,487 times versus 1,568.01 expected in worm interneurons.

These comparisons are descriptive. Seed availability, frozen dyads and power differ. No stage interaction, cross-network difference test or experiment-wide correction was performed. The fly and worm clique searches have no corresponding trained clique control here.

## Audit

Run python audit_night.py results.zip from connectome/run after source.py. The audit checks the positive whole-network counts against reconstructed sets using the incoming results archive. Local regenerated graph NPZ files differed in byte hashes from the workstation manifest. The loader matched after removing one trailing blank line, all six trained model hashes matched, and all passing whole-network counts reproduced. The analysis reads the two deepest whole-network jobs and uses zero-based indices.
