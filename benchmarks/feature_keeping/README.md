## Feature keeping and ground truth

**Experimental prediction is the goal.** We use three kinds of data to find out whether a model learns the right mechanisms.

| Data | What we control | Ground truth |
|---|---|---|
| Simple synthetic | Generate features, backgrounds and effects from explicit rules. | Known ground truth. We can isolate one failure at a time. |
| Feature-kept | Start with real sequences. Preserve selected sites in place, including their actual counts, spacing and co-occurrence. Redraw the remaining bases under a background model we can change. Assign outcomes using a recorded rule. | Known ground truth for the constructed task. The feature distribution follows the real data. |
| Experimental | Predict measured outcomes from the original sequences. | No mechanistic ground truth. We observe the experimental outcome. |

Feature keeping bridges simple simulations and experiments. For example, a rare site that occurs in seven original sequences can stay in those same seven sequences as we change the background. Its assigned effect is known. This lets us test whether a model recovers it and whether the recovery depends on background correlations. Check the resulting distribution against the original data.

Keeping experimental labels while changing the background answers a separate robustness question. Those labels were measured on the original sequences. They do not establish the true effects of the edits.

## Pilot with real sequence backgrounds

With motifscan 1.10.4 installed, run

    nohup python ground_truth.py a_signal.seq demo_train.txt out > summary.jsonl
    nohup python check.py out > observed.tsv

Use the [Sahu discovery sequences](https://github.com/jutaipal/self-abstracting-networks/blob/sahu-residual-power/workstreams/self_abstracting/experiments/sahu_sequence_map/sahu_r011/a_signal.seq) only. [Source and credits](https://github.com/jutaipal/self-abstracting-networks/blob/sahu-residual-power/workstreams/self_abstracting/experiments/sahu_sequence_map/DATA_SOURCE.md) include Sahu et al. (2022). The [yeast DREAM demo](https://github.com/de-Boer-Lab/random-promoter-dream-challenge-2022/blob/f7b2e197f673319aaae3ef460b7f9980f74304af/data/demo_train.txt) uses only intact 80-base variable regions. Both inputs are checksum-verified. This pilot does not use measured labels.

The first design with 24 five-base and 24 seven-base words exhausted the 500-attempt background redraw limit. The successful pilot uses six five-base and 42 seven-base words spanning empirical count ranks selected only from training sequences. These exact words test the generator. They are not claimed to be functional motifs.

Uniform and training-estimated first-order Markov backgrounds preserved every selected occurrence at the same position, orientation and multiplicity, including overlapping occurrences. The clean ground truth is the count matrix times a known vector of 32 signed effects with 16 nulls. The same observation noise is added in both background conditions. Split IDs 0–5, 6–7, 8–9 denote training, validation and test. Keep all background versions of a source in its split. Exact repeats and reverse complements are checked. More distant sequence similarity and shared experimental origins remain possible.

The pilot recovered the same 21,194 selected sites across 15,000 Sahu sequences and 6,910 across 5,197 DREAM sequences under both redraws. The distributions of unselected features may change. See observed.tsv for assigned effects, carrier counts and occurrence counts. These data establish a generator check, not a model performance result.
