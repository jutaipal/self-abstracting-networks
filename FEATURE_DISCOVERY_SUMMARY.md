# Rare-feature discovery and representational abstraction — research summary

Updated 2026-12-15. Exploratory research; not a claim of priority, formal error control, or superiority over all feature-discovery methods.

## Central objective

Discover multiple independently supported, potentially overlapping features, including rare mechanisms that contribute little to the global prediction objective. Preserve genuine particulars while removing unsupported distinctions and sampling noise. The biological starting point is Autoseed/motifscan: local maxima in sequence space, conditional multinomial counting, and noise-aware shard extension. The broader question is whether a learning system can discover representations in which useful knowledge is compact without permanently restricting its capacity to learn.

The most promising current direction is non-destructive local discovery of peaks and shoulders, followed by simultaneous estimation of their contributions and statistical abstraction of redundant candidate features. Discovery should not be dominated by abundance; final prediction should nevertheless use all supported features. Do not equate failure to reject a difference with evidence of equivalence.

## Method and mathematical basis

- For independent Poisson signal and background counts, excess E=S-lambda B has estimated variance S+lambda²B for fixed scaling lambda. For fixed weighted events accumulate sum(w) and sum(w²); propagate covariance through normalisation, nested counts, and fitted background parameters. Real reads may be dependent.
- Shard extension tests E_child-q E_parent, where q is the conditional null share. Parent/child covariance is essential. For nested unweighted Poisson counts with fixed q and lambda, variance is (1-q)² V_child + q²(V_parent-V_child).
- For a product landscape, a candidate and its two uphill neighbours obey E0 Eij=Ei Ej. A pooled local prediction is F=sum(Ei Ej)/sum(Eij). Test E0-F using its delta-method variance, accounting for shared upstream counts. Pool identical outward contexts to improve power. This can reveal shoulders without a globally fitted dominant template. The identity assumes local multiplicativity; a violation is not proof of a separate mechanism.
- Discover candidates without deleting observations, independently confirm them, and jointly fit an additive intensity model on the original counts. Sequential proposal generation followed by joint refitting is a legitimate competitor; irreversible masking or freezing is not equivalent to it. Test flexible within-feature dependencies before calling an additional mode.
- Future split/merge operations should compare a flexible merged representation with separate components using independently evaluated loss contrasts and explicit tolerable loss margins. Control multiplicity across candidate comparisons; repeated adaptive use of validation data requires additional safeguards. Count structural description length, not only parameters.

For two equally shaped unsmoothed binary product kernels with per-coordinate error e<1/2, centre separation h, and abundance ratio R, the rare centre remains a strict local maximum precisely when R<((1-e)/e)^(h-1), for h>=1. This elementary population identity illustrates why local mode discovery tolerates large abundance differences; finite-sample power, smoothing, overlap and search budgets remain limiting.

## Evidence so far

All results below are exploratory simulations or small standard-data pilots, as reported in the linked experiment records. Recovery means centre within one Hamming step unless otherwise specified; it is not necessarily accurate parameter recovery or causal identification.

| Experiment | Main finding | Limitation |
|---|---|---|
| [Feature selection](experiments/FEATURE_ABSTRACTION.md) | Repeated split confirmation recovered all planted mixed and pure three-way features in 30 runs each without false features; zero false selections in 30 pure-noise runs. | Known polynomial dictionary; weak interactions lost power; no general advantage over sparse regression demonstrated. |
| [Future learning](experiments/ADAPTATION_SUBSPACE.md) | Fixed low-rank abstraction can lose future learning capacity. Protected subspace did not beat pooled reduced-rank regression; full ridge won on unseen digit classes (AUC .949 vs .693 protected). | Linear pilot; distinction between compressing current knowledge and restricting future updates is important. |
| [Rare local modes](experiments/RARE_LOCAL_MODES.md) | At 10,000:1 and well-separated centres, local maxima recovered rare modes in 90/90 enrichment-confirmed runs; global ranking failed. | Large-radius non-maximum suppression and correct-template subtraction also succeeded; overlapping modes defeated local maxima. |
| [Shoulder shards](experiments/SHOULDER_SHARD.md) | At 10,000:1, 100 expected rare counts/split and separation five, pooled shoulders recovered 26/30 independently confirmed rare centres vs 0/30 strict local maxima; at 300 counts and separation four, 30/30 vs 0/30. No confirmed shoulders in 60 single-product controls. | Local product null can be false; normal approximation, known background and synthetic data; fitted templates sometimes better. |
| [Joint fitting](experiments/PEAK_JOINT_FITTING.md) | In 84 correctly specified two-mode trials, shoulder+joint recovered 82/84 (KL .087 per rare count), matched+joint 84/84 (.079), hard masking 19/84 (.372). Both shoulder and matched recovered both minor modes in 36 three-mode trials. | True K supplied; matched filtering at least competitive. Both failed under rigid dominant-model misspecification. |
| [Flexible modes](experiments/FLEXIBLE_MODE_DISCOVERY.md) | Unknown K: flexible shoulder+matched recovered 24/24 rare modes, extra modes in 4/24 signal and 2/24 null runs; flexible matched alone 24/24, 5/24 and 1/24; flexible shoulder alone 21/24, 0/24 and 2/24. | Six repeats per condition; broad anisotropic modes often split (combined extra modes in 21/24). No unique overall superiority of shoulders. |

Joint quantification has strong practical justification. At 10:1 with two-bit separation, freezing the first feature estimated rare abundance at 63.2% of truth and KL .181; joint shoulder or matched fitting estimated 89.7%, with shoulder KL .014. These support joint estimation, not a proof that all discovery must precede fitting.

## Theory and prior art

See [THEORY.md](THEORY.md). MDL, structural risk minimisation, statistical pattern mining, model-selection confidence sets, hierarchical feature selection, mixture fitting, and DreamCoder-style library learning establish much of the general framework. Nitta et al. (eLife 2015, doi:10.7554/eLife.04837) already introduced Autoseed local maxima/Huddinge-space discovery. Conditional counting also predates this work. Published multi-mode motif methods, including ProBound, MODER and coMOTIF, are essential comparators; masking failures are discussed in DIVERSITY (see the joint-fitting note).

The strongest candidate contribution is **local, abundance-robust, statistically calibrated discovery of peaks and shoulders without destructive subtraction or a prespecified global template**, combined with joint fitting and reversible abstraction. Its originality relative to existing mode seeking, local log-linear interaction tests, residual detection and motif-discovery methods still requires a focused literature review. Neither the local product identity nor joint EM is new by itself. The broader self-abstracting-network theory remains a research programme, not an established new theory.

## Publication and release priorities

1. Implement DNA shoulder detection in motifscan with variance-aware counts and dependency-aware validation; benchmark real multi-specificity HT-SELEX datasets on independent sequence/experiment splits. Include rare-mode recovery, calibration, held-out prediction and abundance/shape estimation, not only global likelihood.
2. Run published methods directly (original Autoseed, ProBound, MODER and other feasible multi-mode tools), with fair tuning, unknown component counts and matched compute/candidate budgets. Compare local shoulders, matched filters, non-destructive iterative proposal generation and joint fitting in ablations.
3. Solve broad-feature fragmentation with joint split/merge tests, flexible merged models and independent confirmation. Test misspecified dominant shapes, heterogeneous backgrounds, overlapping sites, low counts, multiple candidate families, and reproducibility on new seeds.
4. Generalise to a genuinely different nonbiological feature-extraction problem; avoid enumerating all high-dimensional states. Preserve multiple supported generalisations and residuals. In neural networks, distinguish compact storage from the space of possible future updates.
5. Archive executable code, raw outputs, exact commands, software versions, seeds and data provenance; audit reported numbers and reproduce them from a clean checkout. Some later experiment executables and raw outputs were supplied as conversation downloads but are not yet tracked in this repository. Do not present this snapshot as a fully reproducible release.

Potential first paper: *Non-destructive discovery of rare and overlapping features in high-dimensional data*. A later paper on autonomous statistically supported representational abstraction would need stronger theoretical or empirical advances. Keep the existing repository private for now; prepare a coherent public research release after checking licensing, institutional ownership, unpublished data and reproducibility. Retain negative results as part of the scientific record. No public visibility change is requested by this note.
