# Fresh replication with mixed seeds and longer joint controls

Fresh seed IDs 81600–81611, same 3 conditions and protocol as the initial pilot. A 32-bit integer mixer before initializing the LCG ensures neighboring seed IDs do not start with nearly identical consensus draws; initial pilot had this limitation. Increased one-pass and broad joint coordinate-cycle caps from 5 to 9 to strengthen the controls. The interleaved schedule and 3-start random control unchanged; total cost still unmatched. Other parameters identical. Source directly executed and archived, with all 396 model evaluations. See replication_summary.tsv and replication_paired.tsv. Results are a separate fresh replication, not pooled with pilot. A single predictive confirmation does not establish a second motif's identity. All data synthetic, gates and aligned product family supplied.

## Findings

Fresh replication, mean population excess risk:

| Method | One-position overlap | Three-position separation | No second motif |
|---|---:|---:|---:|
| Polished old motif only | .008779 | .007866 | .001993 |
| One-pass + joint fitting | .004333 | .006366 | .003488 |
| Broad one-pass + joint fitting | .003778 | .006809 | .003758 |
| Residual proposal, polish new only | .007766 | .004338 | .003477 |
| Reversible joint polishing | .005823 | .004153 | .003631 |
| Best of three random-start local fits | .029781 | .032809 | .042717 |
| Independently validated reversible model | .005605 | .004469 | .001993 |
| Oracle affinity shapes | .000558 | .000610 | .000462 |

Overlap: revising the old motif after learning the new one improves on keeping the old motif frozen in 9/12 fresh paired seeds in both exact population risk and held-out C MSE. Initial pilot 10/12 in both. Fresh mean old affinity correlation increases .97429 to .98462, new correlation .57689 to .61997. But broad one-pass with longer joint fitting has lower mean risk and better new affinity correlation (.86021); reversible wins only 4/12 in population risk. Initial pilot's slight advantage over broad fitting does not replicate. Thus editing is beneficial relative to freezing, not demonstrably superior to strong joint fitting. Broad fitting has a larger cycle cap; total cost is unmatched. Separated case: residual proposal and new-motif polishing outperform both raw-bank controls, and revisiting old shape adds little; reversible beats broad joint 10/12 in population risk and C MSE. Random-start control is weak in this nonconvex product family; its poor performance is not evidence against all holistic optimizers. Confirmation accepts 7/12 overlapping and 11/12 separated two-motif models, rejecting all 12 no-second-motif controls. Pilot accepted 8/12 and 10/12 and rejected all 12 null controls. These are predictive comparisons against an estimated single-motif model, not a calibrated motif-identity test, nor proof of power in natural data. Pure-null cases here mean no second motif, not no expression signal.

The old feature is an aligned product of five position-specific affinity factors. Varying a single base weight at fixed heads gives an exact linear change in prediction, hence a quadratic conditional squared-loss objective; all other positions and the other motif enter the conditional residual. This can guide targeted polishing instead of rediscovering every weight. Joint refitting is needed when motifs overlap. The experiment uses grid-based coordinate edits with joint head fitting, not explicit deletions or splitting of a neural graph, no learned motif length/spacing/position, and no protection of exact old predictions. Next use unaligned sequences, motifscan shoulder proposals, cross-fitted residuals, multiple independent biological contexts, and compare to strong convolutional/joint affinity fitting. Distinguish an edit to shape from an independently supported new motif and from changes to TF gate labels (which are given). Both full runs are retained; no selection of favorable seed subsets.
