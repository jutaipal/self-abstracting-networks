# Fresh evaluation after development

Freeze the model `warm` (four anchor updates followed by four joint updates
with repeated PRESS penalties) before evaluating any seeds from 4501 onward.
Use no validation-dependent changes or retries of failed seeds.

First run [check.py](check.py) locally. Use 16 paired seeds 4501–4516.
The primary comparison is `warm` against `soft_gate` for rare 48 to 1
with 1,024 fitting examples and overlap .90. Report the paired differences
in clean excess MSE and net skill. Inspect the primary common setting and
rare 120 to 1 at .97 overlap with 256 and 1,024 rows. Include `all_gate`
and `warm_once`. Apply the same interpretation to all conditions, retaining
negative outcomes. This check is independent of the development seeds.

The larger [Linux search](search.py) uses 60 paired seeds 5101–5160, 39
conditions and 21 fits per cell. All methods get eight angle updates.
The same primary comparison applies. To separate feedback from the
initial score, compare `warm` to `warm_once` within each condition.
Check the advantage over in-sample evidence via `warm_train`, candidate
motion via `warm_fixed`, inhibition via `warm_scalar`, and prior knowledge
via `symmetric` versus `recur`. Report paired means, standard errors,
win counts, and distribution tails for severe masking. Require lower
mean clean error and higher mean net skill for a joint improvement.
Always inspect hidden-only skill and noisy R². Whole-grid summaries
are exploratory. The same seeds appear across correlated conditions.

The 30 rare conditions cross 256, 512, 1,024, 2,048 or 4,096 rows with
.90 or .97 correlation and 4, 48 or 120 strength ratios. Also include
the original common primary setting, an intermediate threshold, accurate
anchors, separated features, one missing live direction, two all-null
and two permuted controls. Leave the omitted effect in the target and
score zero predicted direct effect for its absent column. Keep all 42
decoys. Preserve the three-output dependence by shuffling whole rows
independently in training and validation. There is no test-label tuning.
