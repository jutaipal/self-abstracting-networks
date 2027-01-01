# The Theory of Almost Everything across physics

**Can an internal observer detect the split?** [First principles in Lean 4](theory_gaps/README.md) · [Complexity gaps and numerical controls](theory_gaps/Numerics.md)

**Follow-up** · [Two readings without a phase anchor](precision_bridge/source_superposition/graph_origin/unanchored/README.md) · [Can an observer see hidden dynamics through the projection?](precision_bridge/source_superposition/graph_origin/unanchored/observer/README.md)

**Does the graph supply a shorter joint theory?** [urHASA reverse search](precision_bridge/source_superposition/graph_origin/README.md) tests unseen cycles, a phase calibration ablation and decodable math, graph and mixed programs.

**What fixes the two-mass prediction?** [Weak-field H-ASA study](precision_bridge/source_superposition/README.md) reports a failed absolute rubidium-phase check and derives a conditional four-fringe test with explicit counterexamples.

**Can the separate rules predict a combined signal?** [Precision test](precision_bridge/README.md) checks a quantum clock in a prescribed metric alongside nine observational summaries. [Contradictory predictions](precision_bridge/CONFLICT.md) shows how a partial intervention separates two perfect endpoint fits.

**How many bits could a unification save?** [Nested fields and the self](nested_fields/README.md) encodes the two actions and free inputs at published tolerances, proves the finite module-count criterion in Lean and tests a shared rule with personal memory against separate rules in two clinics.

**Does two emerge without a size cap?** [Total description length and continuous parameters](total_mdl/README.md) compares one, two and freely chosen numbers of programs on the existing measurements. The 29-table spectroscopy and gravity optimum shifts from six programs to three under a change in spectral notation. Two come within one byte. The five separate laboratory measurements favour the fixed physical predictions under the Gaussian measurement model.

**Follow-up on 42 tasks** · [Quantum matter and gravity](expansion/README.md) adds 1,083 measurements, tests whether a common calibration creates an apparent conflict and compares specialised models with a single polynomial carrying the same information. The original 27-task results below remain fixed.

[Four-page report](Across_Physics.pdf) · [Study protocol](PROTOCOL.md) · [Full numerical checks](results/verification.txt) · [Separate spectroscopy experiment](../README.md)

**Result.** A shared interpreter can describe 11,580 recorded target values in 27 tasks within a chosen tolerance. The smallest archive we produced at the primary limit was 3,400 bytes given 65,866 bytes of input data and the decoder. Of those 3,400 bytes, 2,671 pay for residuals and encoding flags. Only 5 of 17 evaluation tasks passed both validation and test without those stored answers. H-ASA tied a supplied formula library on this endpoint. This is a bounded search over selected data products. It leaves the shortest possible physical theory unknown.

## What was compressed?

For task j set the native error allowance to e times the population standard deviation of its discovery targets. The primary e was 0.10. A common tolerance in physical units would be meaningless across velocities, wavenumbers, counts and other quantities. The tolerance is neither relative error per datum nor a published measurement uncertainty.

1. Build a decoder from the supplied input columns X and a shared grammar. Candidate terms include Chebyshev polynomials, products, logs, inverse powers and explicit physical features. Among the priors are differences of inverse powers at atomic levels, baryonic velocity terms, liquid-drop binding-energy terms and periodic functions of time. Many different laws could fit these finite samples. [language.py](language.py) specifies every term.
2. Graph features are incidence weights on atomic states, piecewise linear interpolation weights between adjacent knots, or edges to three nearby landmarks with inverse squared distance weights. Galaxy membership is an additional indicator for the free graph. Input coordinates use the complete unlabelled design, including test locations. This is conditional completion given X. The model cannot infer missing classifications or generate X from scratch.
3. [experiment.py](experiment.py) fits nested linear models by greedy pursuit with up to 20 nonconstant terms, transmitting a 16-bit term identifier and a 32-bit coefficient for each term. Hybrid paths begin with a formula and then a graph term. The mean and generic-only alternatives provide additional checks. The original H-ASA [director and critic](https://github.com/jutaipal/self-abstracting-networks/blob/193c2b07de6fbcbedda903d23b53f975a0735b89/san/hasa/director.py) learn two separate policies from 180 experiences each, seeds 88601–88606 and two critic rounds. One routes prediction, the other coding. Both are frozen before evaluation. We materialise alternatives to audit the routing decision. This design cannot demonstrate a runtime advantage.
4. **Coding** sees all target values. It pays to encode residuals when the model misses. The step is 1.99999 times the native tolerance, so nearest-integer rounding has maximum absolute error below tolerance in exact arithmetic. We check the actual decoded numbers too. Signed integer residuals use either direct values or first differences, with or without zlib. A shorter direct representation can always veto a larger specialist file. Each task pays four bytes for length, eight for the step, one for term count, six per term and at least one for residual mode. The fixed decoder and training procedure are outside this cost.
5. **Prediction** has no residual channel. Models fit discovery rows only. Each routed family offers its shortest validation-qualified model, breaking ties by validation error then bytes. If none passes, the lowest-validation-error fallback is reported and counted as a failure. Success requires both validation and unseen-test RMS within the same limit. All test observations are scored, including rejected fallbacks. Accuracy-first is a separate diagnostic.

## A cost for every unexplained value

| Conditional archive across all 27 tasks | e = 0.03 | e = 0.10 | e = 0.30 |
|---|---:|---:|---:|
| Rounded direct values with compression | 6,404 | 3,970 | 2,646 |
| Generic formula | 5,761 | 3,739 | 2,278 |
| Formula including domain priors | 5,439 | 3,482 | 2,108 |
| Graph | 6,150 | 3,962 | 2,582 |
| Hybrid | 5,890 | 3,853 | 2,380 |
| H-ASA | 5,439 | 3,482 | 2,108 |
| Full emitted menu | 5,439 | 3,481 | 2,091 |

Every specialist includes the direct fallback. At 0.10 H-ASA retained 11 formulas and 16 direct packets. In 19 tasks some model along its route met the weaker full-data RMS bound unaided. The priority of saving bytes can make direct storage cheaper even when a satisfactory fit exists. [All sizes, terms, coefficients and packets](results/compression.tsv.gz).

**Exploratory follow-up.** After seeing the above comparison we added a lossless transform on the frozen integer discrepancies. Each point connects to its nearest earlier point in scaled X, with a categorical penalty for changing galaxy. Store a root and integer differences along edges. The existing mode byte identifies the transform. This is a coding graph, distinct from the graph specialist predicting measurements. [edges.py](edges.py) takes only the design and the existing streams. Every recoded alternative reproduced its original decoded values exactly.

- Direct with the new tree option cost 3,650 bytes, H-ASA with the same option 3,436 bytes. Reapplying the direct fallback per task gives [combined.bin](results/combined.bin) at 3,400 bytes. Replacing H-ASA with the full menu before the same fallback would give the same size, since its one-byte improvement on Be II is superseded by direct coding. This last comparison is conditional on emitted packets. We did not reoptimise the coefficients for the new code.
- Eight tasks used formulas, eleven used the new tree with a zero base and eight used neither. No task retained both a fitted formula and this tree at e = 0.10. The code includes 405 model bytes, 324 framing bytes and 2,671 bytes of residual data and flags. Only four packets have an empty residual vector. [Per-task comparisons](results/trees.tsv).
- The 250-byte advantage against the graph-enabled direct baseline is 6.85% of the target archive. AME supplied 111 of those 250 bytes. Counting [design.bin](results/design.bin), the comparison is 69,266 vs 69,516 bytes, a 0.36% difference. The fixed grammar, including the cost of programming the physical priors, is shared. A different charge could reverse this result.
- The [additional 0.05 query](results/query05.json) required [4,476 bytes](results/combined05.bin). These post-hoc measurements provide no separate predictive evidence.

## What generalised?

The ten director development tasks were H I, Li I, Na I, K I, Be II, Bennett5, Chwirut1, Nelson, Misra1a and Roszman1. Six evaluation spectra overlap the [earlier pilot](../README.md). Eleven evaluation tasks were new to this exercise. Each has its own discovery sample. No claim of completely unseen physical regimes is warranted.

| Joint passes on 17 evaluation tasks | e = 0.03 | e = 0.10 | e = 0.30 |
|---|---:|---:|---:|
| Mean | 0 | 0 | 0 |
| Generic formula | 1 | 4 | 5 |
| Formula with priors | 1 | 5 | 6 |
| Graph | 0 | 0 | 2 |
| Hybrid | 1 | 2 | 3 |
| H-ASA | 1 | 5 | 5 |
| Full emitted menu | 1 | 5 | 6 |
| Accuracy first | 2 | 5 | 8 |
| H-ASA refitted on block signs | 0 | 0 | 0 |

At 0.10 the H-ASA successes were Ba II, electron mobility, copper thermal expansion, microscopy calibration and supernova distance moduli. This is 4/11 on new tasks. Seven passed validation. The missed test predictions include failed extrapolation on atmospheric CO₂ (6.22 standard deviations) and optical transmittance (4.55). A wider tolerance can select a simpler, less accurate program. Of 2,282 test values including fallbacks, 1,223 were individually within 0.10 and 120 missed by more than three training standard deviations. These pooled counts are dominated by large tasks.

The sign perturbation centres on the discovery mean and flips whole groups independently in train and validation, using 12-bin blocks within each CMS run. Test values stay real. It retains within-block dependence but may leave useful structure. A single refit per task is a negative control, not a false discovery estimate. Groups and seeds are reused across limits. The evidence cannot justify a significance claim. [Splits and targets](results/splits.tsv.gz) · [Candidate paths](results/paths.tsv.gz) · [Test outcomes](results/predictions.tsv.gz) · [Director development](dev/development.tsv).

## Measurements and their limits

| Data source | Target and grouping |
|---|---|
| [NIST ASD](https://doi.org/10.18434/T4W30F) | 1,591 observed transition wavenumbers. Assigned states are supplied. Keep multiplets and identical wavelengths together. The original absolute-error pilot used a different, more specific language. |
| [NIST StRD](https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml) | Nine measured lab tables. In addition to the four lab evaluations, include magnetisation, ultrasound, dielectric strength, adsorption and iodine quantum defects. Group identical settings. Ignore reference fits. |
| [SPARC](https://astroweb.cwru.edu/SPARC/) | Lelli, McGaugh and Schombert (2016), [master paper](https://doi.org/10.3847/0004-6256/152/6/157) and original rotation-curve references in Table 1. Observed speeds on 3,391 radii across all 175 galaxies. Hold out whole galaxies. Gas, disk and bulge contributions are model-assisted inputs. This differs from the earlier restricted acceleration sample. |
| [Pantheon+ and SH0ES](https://github.com/PantheonPlusSH0ES/DataRelease) | Brout et al. (2022). Average qualifying distance moduli and Hubble-diagram redshifts per CID after zHD ≥ 0.01 and positive modulus and diagonal error. 1,473 objects. Common calibration and survey covariance remain. |
| [AME2020](https://www-nds.iaea.org/amdc/ame2020/mass_1.mas20.txt) | Huang et al. and Wang et al. (2021), Chinese Physics C 45, 030002 and 030003. Evaluated binding energy per nucleon, 2,548 nuclei with N and Z positive and no extrapolation marker in the target. Hold out whole elements. Mass evaluations can share constraints. |
| [Planck Legacy Archive](https://pla.esac.esa.int/) | Planck Collaboration, 2018 TT binned Dℓ. Group four adjacent bins, 83 total bins. Only multipole and measured power enter, with no best-fit column. This is interpolation on one sky. |
| [CERN Open Data](https://doi.org/10.7483/OPENDATA.CMS.4M97.3SQ9) | Thomas McCauley (2014), *Events with two muons from 2010*, CMS educational subset. Deduplicate run/event. For three separate runs use 216 bins over 2–110 GeV and log(1 + counts per 10,000 in range). Only bin centre is a predictor. These are 648 histogram cells, not 100,000 independent tests. |
| [NOAA Global Monitoring Laboratory](https://gml.noaa.gov/ccgg/trends/) | NOAA GML, Lan and colleagues. Mauna Loa monthly averages, 1975–2021, positive day counts, 563 months. Hold out later years. The upstream archive changes, so use the saved snapshot for exact replay. |
| [R sunspot.year](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/sunspot.year.html) | Annual sunspot counts 1700–1988, via Rdatasets. Hold out future groups of 11 years. |

The [earlier multi-domain experiments](https://github.com/jutaipal/self-abstracting-networks/blob/193c2b07de6fbcbedda903d23b53f975a0735b89/experiments/galileo_cosmology/run_mdl_tribunal.py) inspired the astronomy tasks. Their simulated mechanics and sky observations are excluded. The cross-domain code shares a decoder and a routing rule. It still pays for independent parameters per task, and no across-task physical constant was discovered.

## Reconstruct and repeat

Use this directory with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and pandas 2.2.3. ReportLab 4.4.10 is optional. Decoding requires only NumPy and SciPy. To train from snapshot, obtain the two upstream director files in [the parent manifest](../INPUTS.sha256). The commands below fetch and verify them without requiring any raw data download.

```bash
nohup python edges.py results/combined.bin >decoded.tsv 2>decoded.log
nohup bash -eu -c '
mkdir -p ../deps/san/{hasa,guards}
for path in san/hasa/director.py san/guards/kraft.py; do
    curl -fsSL "https://raw.githubusercontent.com/jutaipal/self-abstracting-networks/193c2b07de6fbcbedda903d23b53f975a0735b89/$path" -o "../deps/$path"
done
touch ../deps/san/{,hasa/,guards/}__init__.py
bash replay.sh snapshot
' >snapshot.log 2>&1
nohup env PYTHONPATH="$PWD/..:$PWD/../deps" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python budget.py --e 0.05 --output new05.bin >new05.json 2>new05.log
```

Use a fresh output name. The budget command checks the frozen directors and returns native tolerances and prediction errors. It accepts an error fraction, with the original training grid unchanged. Queries outside that grid extrapolate. For a fresh download and replay run `nohup bash replay.sh >replay.log 2>&1`. The [source list](prepare.sh) and [SHA-256 digests](INPUTS.sha256) pin the data. The two temporary-directory replays matched the archive from raw inputs and the snapshot respectively, including all reported scores, 648 validation selections and 1,296 test scores. The 0.10 query also matched the combined stream byte for byte.

**Goal** — share physical regularities across domains and still predict withheld measurements. **Where I stopped** — the shared dictionary and graph encoding are useful for storage, with limited evidence of transfer. **Clues toward a solution** — SH0ES distances and several laboratory curves passed while the thermal time series and rotation curves missed. **Likely unlock** — learn reusable subexpressions on development tasks and make the shared interpreter pay for them once. **Smallest discriminating experiment** — freeze the code and test on independently selected new instruments, with an accuracy-first comparator, a source-held-out calibration set and a separately charged decoder.
