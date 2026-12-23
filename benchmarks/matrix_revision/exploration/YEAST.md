# Small transfer test on yeast expression

[Protocol](CONFIRM.md) and [out-of-fold scores](yeast/scores.tsv).
Fivefold group-disjoint mean squared error was 3.582 with positional
mixtures, 3.572 with the same operator on totals alone, 3.532 for tuned
ridge on totals, 3.654 for tuned binned ridge, 3.886 on mono- and
dinucleotide counts alone. The mixture lost to ridge on totals in every
fold. No improvement in this transfer. This tests the same group attention
operator over count proposals with dense linear algebra, without the
synthetic angle or anchor model. It cannot validate mechanisms or discovery.

One grouped training permutation gave small positive R² (.00304 for
mixture). To check whether this is material, add a separate 99-draw
randomisation test of overall prediction by mixture, seed 7511. Permute
equal-size groups within each fold, fixing each permutation across all
five fits. Refit and evaluate on the corresponding permuted outcomes.
No original label can cross an outer fold in this test. Use the upper
tail of out-of-fold R². Check batched and independent predictions against
each other on each fold for the observed and first null columns.
This control tests global association under block exchangeability, not
superiority to ridge or a biological interpretation.
