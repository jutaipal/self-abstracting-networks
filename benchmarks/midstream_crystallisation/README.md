# Midstream growth and weak interactions

**Pilot, 27 December 2026.** A noisy related example helped a matrix network recover a rare interaction. The largest durable gain came from choosing a useful direction. Briefly pulling both factors towards the source accelerated learning and also copied some wrong edges. Suppressing the dominant path during discovery hurt. These results concern interpolation across unseen pairs of familiar entities in a deliberately favourable simulation.

[Component checks and long-run results](COMPONENTS.md) extend this pilot across 88 additional worlds. Checking individual rows and columns reduced false transfers at a cost to rare recovery. A single scale on the prediction change accounted for most of the reduction.

## Fresh follow-up

Each entry is a mean of 24 world-level RMSEs on unseen pairs in the rare block. Lower is better. The null column measures error in that same region with the interaction switched off. Every method finishes at the indicated total step. Insertions here occur at 178 unless specified.

| Method | Weak 316 | Weak 1000 | Strong 316 | Strong 1000 | Null 316 |
|---|---:|---:|---:|---:|---:|
| Continue rank two | .586 | .578 | 1.656 | 1.646 | .241 |
| Extra random factor from step 0 | .619 | .630 | 1.028 | .633 | .282 |
| Suppress dominant path for discovery | .586 | .582 | 1.573 | .588 | .242 |
| Residual SVD | .540 | .547 | .880 | .564 | .290 |
| Shuffled prior with temporary pull | .545 | .537 | 1.068 | .563 | .282 |
| Related prior, initialise only | .420 | .443 | .665 | .528 | .272 |
| Related prior, temporary pull at 56 | .521 | .515 | .624 | .532 | .272 |
| Related prior, temporary pull at 178 | .376 | .438 | .541 | .526 | .301 |
| Same with stricter confirmation | .456 | .489 | .592 | .588 | .251 |

- **Timing and mechanism.** On weak interactions, late pull beat residual SVD in 20/24 worlds at 316, with one tie. Mean paired difference −.164, descriptive 95% bootstrap interval [−.235, −.097]. At 1000 the difference was −.109 [−.170, −.054]. Against the same prior used only at initialisation, differences were −.044 [−.102, .003] and −.005 [−.011, .002]. The evidence for a durable advantage from the pull itself is weak. The benefit over insertion at 56 was clearest for the weak signal, where the correct source ranked first in 22/24 worlds at 178 versus 11/24 at 56.
- **Confirmation trades sensitivity for protection.** A sign check accepted 13/24 proposals in the null world, the stricter rule accepted 1/24. The stricter rule also accepted only 13/24 weak and 23/24 strong proposals. With shuffled templates it accepted 4/24 null proposals. These counts do not establish a calibrated false discovery rate. Without stricter confirmation, null error rose over continued training, even though mean signed null amplitude stayed close to zero.
- **Copying versus abstraction.** A post hoc split by the clean source support exposes the trade-off. For weak effects at 316, residual SVD → temporary pull changed error on shared edges from .550 to .362, on target-only edges from .436 to .376 (17/24 improved) and on source-only edges from .288 to .427 (20/24 worse). At 1000 those last two comparisons were .434 → .418 and .313 → .341. Most lasting benefit was on shared edges. A useful next test would allow a template to suggest a group while withholding each unsupported component from prediction. The source-only slice would be a primary safety check.
- **Why the shaker may fail.** Removing a fitted component from the prediction adds that same component, masked to observed cells, to the discovery residual. The leading direction can point back to the suppressed feature. Projecting out the two learned subspaces without shaking gave .540 weak error at 316, essentially matching SVD. We tested a transient discovery perturbation, leaving other forms of exploration open.

## Initial screen

The first 24 worlds used insertion at 56, with timing controls at 0, 18 and 178. The primary readout was rare RMSE at 316, with 1000 as the long check. At 512 training pairs, temporary pull gave .562 versus .805 for SVD, .731 with the prior from step 0, 1.052 with a fixed template, and 1.016 with shuffled templates. Shaking plus the prior gave .563. At 162 pairs, the .154 advantage over SVD at 316 came with worse nonrare error (1.753 versus 1.711). The rare advantage at 1000 had an interval spanning zero. With shuffled labels the 316 difference versus SVD was −.020 [−.221, .143]. The follow-up used new seeds after inspecting the screen, added a weaker signal and stricter confirmation, and matched the late insertion time across controls.

## Design and limits

- A 32 by 32 table contains random row and column offsets, two centred dense factors, and a signed 7 by 7 interaction with magnitude 1.6, .5 or zero. Independent observation noise has SD .3. Each world supplies nested training sets (162 or 512), 192 confirmation pairs and 320 test pairs. Unused cells stay hidden. The permutation control separately shuffles training and confirmation labels. This destroys dependence, so the intact bulk with no rare effect is the more relevant null.
- The network learns offsets and two bilinear factors by full-batch gradient descent. A third factor starts with a nonzero left vector and a zero right vector. Each fork checks identical predictions before the update. The observed residual is the interaction gradient up to scale in these one-hot coordinates. SVD takes its leading left direction. The shaker subtracts the strongest fitted singular component only when computing this direction. The projection control removes fitted row and column subspaces from the gradient.
- Sixteen full noisy source matrices yield rank-one SVD templates. One source shares six of seven signed positions per axis with the target by construction. Source observations and target observations are separate. Decoys have independently drawn support and shuffled controls scramble coordinate correspondence. This is strong side information with known alignment. No evidence here establishes automatic discovery of a useful source library, novel entity transfer, statistical subthreshold status, or a result in a deep network.
- Template selection ranks training residuals by Gaussian log marginal likelihood gain for a signed scalar with zero-mean normal prior, SD 11.2. The fitted residual variance is a plug-in estimate, so scores are heuristic. The winning direction needs a matching sign on confirmation pairs. Failure falls back to SVD. The stricter gate requires signed projection above twice confirmation residual RMS times template norm on those pairs and otherwise continues the original model. The gated SVD control applies the same confirmation and pull to the residual template. Ordinary SVD uses no confirmation labels. Comparisons match update counts, not computation or information supplied.
- Pull acts for 36 updates, ending at step 214 for the late branch. Both factors then train freely. The fixed comparator confines learning to a scalar along the template when confirmed. No test scores enter training or checkpoint selection within a run. Seeds, rather than cells or checkpoints, are the independent units. Intervals resample paired worlds 10,000 times and are unadjusted for multiple exploratory comparisons.

## Reproduce

From this directory with Python 3.12.16 and NumPy 2.3.5, run the following in a clean checkout. The scripts regenerate the tracked tables.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nohup bash -ec 'python run.py && python run.py --follow && python summarise.py && python verify.py && python regions.py' > pilot.log 2>&1 &
```

[Initial worlds](results/) use seeds 72101–72124 and [follow-up worlds](follow/) use 73101–73124. [Means](means.tsv) reports equal-weight world averages and [contrasts](contrasts.tsv) reports paired differences (arm minus reference). [Region diagnostics](regions.tsv) give separate contributions of shared, novel and spurious edges. The replay checked all 48 follow-up signal trajectories against archived values. [Verification](verify.py) checked exact replay with unavailable labels replaced by NaNs for one seed per condition plus nested split consistency for all 24 initial seeds. Exact numerical replay may depend on the BLAS implementation.

Raw tables omit identical pre-fork rows. The base supplies them. Columns hit and pass indicate related-template selection and confirmation, with −1 for inapplicable fields. RMSE, rare and other score clean targets on all test pairs, rare-block pairs and remaining pairs. Within measures the rare fraction with absolute error at most half the planted effect (.8 on null). Large counts the fraction of all test errors above 1.6 in magnitude. Amplitude is mean predicted excess over the true bulk along the planted signs. It can hide compensating errors and is reported alongside RMSE.
