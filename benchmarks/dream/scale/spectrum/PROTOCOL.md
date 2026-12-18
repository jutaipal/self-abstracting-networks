# DREAM evaluation checkpoint

Primary prediction is the frozen positional model plus its split-energy
correction on spans through eight, with a linear position correction through
six. Use the original 300000 training and 20000 validation allocation.
Primary endpoint is the paired difference in mean squared error against
the frozen positional model on 50000 new sequences from the unused
Hugging Face validation shard. Use seed 9067 and remove exact matches
and reverse complements against all previous train, validation and test
data in this allocation. The first selection used validation MSE only.
Archive both frozen validation choices and the test results.

Report all candidate comparisons, including the simpler residual count
model. Secondary endpoints are Pearson squared on the fresh data and
the prior random holdout, and the two archived DREAM weighted scores
with per-subset diagnostics. Designed sequences are exploratory because
other models in the repository have already used them for assessment.
No official submission. Flat equal-coordinate regularisation is tuned
over 1,4,16,64,256 in the residual control. The standalone flat baseline
uses 1,4,16. The original 1–5 baseline uses its archived choice.
