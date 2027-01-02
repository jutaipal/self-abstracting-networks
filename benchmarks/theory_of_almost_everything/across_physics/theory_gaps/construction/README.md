# What does it cost to make observations comparable?

2 January 2027 · [Gemini review and experiments](REVIEW.md) · [Plan](PLAN.md) · [Frozen conventions](Lock.md) · [Verification](verification.log) · [Prompts](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-02-construction.md)

**Two instruments may share useful information without revealing which physical implementation produced it.** The missing resource in the spectral replay is a correspondence between state names. In the clock replay it is a relative alignment on a common time grid. Either representation can use both resources. No delay, bit count or operation count measured here identifies a discrete substrate.

## How can things communicate?

In a finite model, fix the receiver's initial state and the remaining background. Vary one sender. If the receiver changes later, some state crossing every complete cut between them must change. A retained state, the timing or absence of a message, and indirect routes all count. If updates depend only on specified neighbours, two evolutions initially differing only at the sender can differ at the receiver after n steps only along a route of n dependencies. Persistent memory supplies a self-edge. In a coordinate with maximum advance v per update, the change travels at most nv. This is a conditional speed limit. Neither the locality rule nor its scale was derived from spectra. A Boolean broadcast realizes reachability. A particular update can also erase the message.

With no other free side information, n possible target records pairwise separated by more than 2e in some coordinate require

$$
 n \leq 2^{s+t},
$$

where s counts target-dependent bits already available and t counts distinguishable incoming transcript bits, including timing. Otherwise two records share a representation but demand disjoint outputs. This is a worst-case bound. It does not imply that each particle stores a literal copy of the laws.

**Three questions about information**

1. Does X help predict Y given known history T? Measure predictive improvement, or the conditional mutual information I(X;Y | T) under a stated distribution.
2. Does changing X while holding the background fixed change Y? This is the causal question. Shared history can produce perfect agreement even without such an effect. A message masked by an independent shared bit can also have zero marginal information and be recovered exactly with that bit.
3. Does an additional observation Z change the odds of graph versus continuous implementation H given T? The relevant quantity is I(H;Z | T). For each prior record let a,b be the two row counts and u,v the counts with the new symbol. Cross multiplication gives no posterior update exactly when ub = av. Test every symbol and each stratum. This is the finite conditional independence criterion for zero Shannon information on positive support. Partial information can leave both explanations possible. No distribution over physical universes is estimated here.

[Propagation.lean](Propagation.lean) proves the route and bound. [Channel.lean](Channel.lean) proves the conditional count identity, information cut, masking, and passive versus interventional examples using the earlier [finite packing lemma](../carriers/Information.lean). Entropies in bits below are numerical. Lean uses exact finite arithmetic and does not formalize logarithms or an empirical causal claim.

## What can a finite observer distinguish?

[Account.lean](Account.lean) treats a candidate as a bill for rule, constants, correction bits, memory, work and worst error. Minimize total code length among candidates meeting memory S, work B and error e. A compiler with overhead (a,u,v) transports a k-bit feasible description to at most k+a bits at S+u and B+v. At fixed caps a zero-work, zero-memory-overhead compiler bounds the MDL gap by a in its direction. Cost-preserving compilation both ways makes every feasible threshold identical. A header h is recovered after n uses only when h is less than n times the saving per use. A one-way cheaper code under one vocabulary cannot decide a physical ontology.

For actual identification restrict both families to feasible implementations, including calibration and hidden-state variants. On the finite menu let f(w,q) be the **visible** reading under implementation w on query q, with independent closed integer meter bounds r(q). A guaranteed decision exists exactly when every opposite pair has some accessible query with

$$
 |f(w,q)-f(w',q)|>2r(q).
$$

Otherwise a common admissible table defeats every decoder, including an adaptive observer with persistent readings as in [the earlier result](../roles/Observer.lean). This criterion quantifies over the feasible sets. If one is empty the exclusion depends on externally justified resource limits. A metered implementation and a privately cheaper process padded to deliver the same readings are indistinguishable. The internal observer needs relative time against an independent reference, actual storage occupancy, a deadline failure or some other observable consequence. MDL is a code length chosen by the analyst unless the observer can actually inspect the code.

The [earlier continuous additive rival](../roles/README.md) can reuse the same shared values. At sampled knots, linear interpolation agrees exactly. Between two knots a graph with weights q−a and a implements the same numerator as qx+a(y−x), with the same final division. We allow compiled copies. Restricting one side to whole ticks alone tests that extra restriction. This is an explicit counterexample to a necessary resource gap, without asserting all continuous models are cheap to evaluate.

## Tests on real measurements

We used the unchanged [ExperimentalUrHASA](../../../../../san/hasa/urhasa/experiment.py) to enumerate distinct training predictions and design separating probes. The wrapper supplies signed expressions, gains, candidate delays, meter configurations and interventions. It scores training accuracy, encodes and verifies the held-out data independently. These hypotheses were supplied. The tests are conditional coding experiments on existing physical measurements, without access to the universe's execution or memory counters.

### Spectral identities

[Script](lines.py) · [Costs](results/lines.json) · [Per-panel values](results/panels.json) · [Order-free control](results/unlabelled.json)

The earlier [NIST analysis](../roles/README.md) fixes observed wavelengths and endpoints. We fit all eight sign choices on 237 earlier diamonds, predicting the fourth line from three, and evaluated the selected (+,−,+) on 66 disjoint-state panels from the second group of eight neutral spectra. The panels themselves were already known. This is a replay with disjoint elements across fit and evaluation, conditional on catalogue assignments and with possible common sources. The 66 do not constitute 66 independent experiments.

At maximum error **0.01 cm⁻¹** the following complete conditional codes fit a fixed budget of 48 units per line and a 1,024-bit scratch cap. Graph and additive predictions, encoded lengths, execution and memory agree. The common inputs include the first three values per panel, in the order specified for each row.

| Decoder | Retained bits | Work units | Scratch bits |
|---|---:|---:|---:|
| Literal fourth values | 2,642 | 2,708 | 128 |
| Shared order | 257 | 851 | 448 |
| Random order, original rule, seed 842021 | 1,871 | 2,465 | 448 |
| Random order, original rule, seed 842057 | 1,423 | 2,017 | 448 |
| Canonical sorted values, signs relearned on old data | 1,223 | 1,817 | 448 |
| Transmit the negative-term index on each panel | 386 | 1,046 | 448 |

Only 35/66 predictions met this tolerance before transmitting corrections. There is no claim of exact closure. Paying 132 bits for the correspondence replaces a three-bit shared signed instruction, a net increase of 129 bits. Sorting is provided free to a stronger exploratory comparator. The observed total absolute error ranked first in each set of 999 within-panel randomized assignments plus the actual one. This checks the slot-exchangeability null only. Reference clusters, input magnitudes and assignments are structured. A source of the saving could be the catalogue construction itself.

[Unlabelled packing](unlabelled.py) uses the three possible choices of negative term for each observed triple, allowing any simultaneous assignment. Greedily retain scalar outputs more than 2e apart, then take their Cartesian product across panels. The lower bound at e = 0.01 is 103 fixed bits for **arbitrary** role choices given those triples, without further side information. It is a bound for this constructed choice problem. The actual world need not realize every combination. [Raw rows](results/panels.json) list seed, panel, three original inputs, target, shuffled minus index, assigned prediction and uncorrected shuffled prediction. All numbers are integral millionths of a reciprocal centimetre.

### Relative clocks

[GWOSC event and data source](https://gwosc.org/eventapi/html/GWTC-1-confident/GW150914/v3/) · [URLs](sources.json) · [Delay replay](clock.py) · [History check](History.md)

Condition on L1 in the two 4,096 Hz GW150914 records. Use the preceding 768 samples to choose signed gain and relative delay, then predict a separate 256-sample H1 block around GPS 1126259462.4. Compare with the same search on 23 other blocks. All share the first four seconds of filter calibration. The raw training and evaluation supports are disjoint even after the filter and lag margins. The symmetric filters and available L1 context make this offline compression, with no inference of signal direction. Evaluate 385 quarter-sample lags times four nonzero gains, plus zero as a separate baseline. Every weighted graph prediction equals its interpolating rival, including for off-grid lags.

**The original filter failed as a sign detector.** Its residual L1 baseline made the event sign score zero. The original positive-control assertion also mistook a quantization tie for unique identification. Three fractional delays gave exactly the same injected trace on each seed. [All ties](results/primary_clock.json) and the [original digest](PILOT.sha256) are retained. The replay checks the original full 24-window output against that digest. A [separate filter](filter.patch) removes the baseline using second differences and the same 129-sample total support. Both injected delays [became unique](results/dc_clock.json). The second analysis is exploratory.

At e = 1 quantized unit (1/16 of the off-source scale) and 24 work units per sample, the second filter's best zero-lag or no-side-input code used 1,696 bits. Allowing a fitted delay used 1,635. Seven controls saved at least as much. The whole-sample and quarter-sample menus selected the same −41 sample shift and half gain. This fitted shift is a coding parameter. No physical propagation time is inferred. At e = 0, tightening the cap from 24 to 16 changed the best length from 2,373 to 2,456 bits for both representations.

The sign information at the training-selected lag was 0.04305 bits per sample. The separately maximized sign diagnostic ranked 23rd of 24. With the previous H1 sign supplied, empirical conditional information was 0.01256 bits per sample, seventh of 24. [A stronger history baseline](history.py) sends first differences of quantized residual indices. At e = 1 and budget 24, lengths fell from 867 to 806 with the fitted delay, fourth-largest saving. At e = 3 the 51-bit saving ranked first. This is one cell in a post-hoc sweep over budgets, tolerances and filters. Estimates use correlated samples and are not bias-corrected. Ranks are descriptive. One event gives no independent replication. [Primary history](results/primary_history.json) · [Baseline-rejecting history](results/dc_history.json).

## Intervention and meter tests

[Controlled replays](meter.py) · [Results](results/meter.json)

* For each of 66 actual panel errors create a background bit from its sign. In one simulated world the receiver copies the sender. In the other it copies the common background. Passive records agree and give 0.98938 bits of mutual information in both. The designer finds a one-command intervention for the first fixed context. Fully crossing both sender choices with every background produces 1 bit versus 0. Only the background comes from measurements.
* Use actual spectral code costs for prefixes. Impose a hypothetical extra two ticks per line on one interpreter, start-up in 0–96 common to the pair, and ±1 tick per raw measurement. The smallest maximum prefix in the supplied menu is four. Compare four lines to one. The predicted time differences are 34–38 versus 40–44 ticks. Three versus one can still tie. We tested all start-up and error combinations. At the same e and work allowance both restricted machines fit. The timing response, not the predicted spectrum, distinguishes them.
* With a fair label prior and independent uniform integer meter errors, the thresholded contrast adds 1 bit for the restricted slow implementation and 0 for hidden, equally padded or compiled implementations. Let the continuous rival compile half the time. The same contrast then adds 0.31128 bits but cannot guarantee a decision. This value is calculated under explicit synthetic priors. It is not an estimate for nature.

## Accounting and reproduction

[Codec](codec.py) uses a shared prefix language. Block length, input streams, e, unit conversions, machine instructions and the detector time grid are common side information. The two-bit tag chooses literal, zero prediction, or one of two side-information programs. Literal values use 40 bits per line or 16 bits per strain sample. Charge either three signs or two bits per correspondence. Gain and lag cost 2 and 7 or 9 bits. Send the signed nearest residual index in steps of 2e+1 by zigzag plus one and Elias gamma. Every complete code is decoded and checked pointwise. The history extension adds a flag and a register. The minimum is among the listed candidates after training selection, with the selected family encoded. It is neither Kolmogorov complexity nor a minimum over all programs.

The fixed decoder charges one tick per bit plus 1 instruction per literal, 4 for residual reconstruction from zero, 7 or 11 for whole or fractional lag, 9 or 10 for known or transmitted identity, and 1 extra for history differencing. Scratch registers are 64 bits each. These are declared virtual-machine prices, independent of Python array allocations. Retained storage includes code and corrections. Archive `costs` tuples are length, ticks, scratch bits and worst absolute error. `frontiers` report the cheapest feasible code by budget. Training, public inputs and apparatus construction are outside the execution cap. Any claim comparing different primitive sets must also price those shared assumptions. The ranking of two implementations that compile to the identical program is invariant to a common price change.

Run `nohup sh verify.sh > /tmp/construction.log 2>&1` here with Lean 4.16.0, Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and h5py 3.16.0. Use an absolute LEAN path if needed. Set DATA_DIR to an existing cache or allow the verifier to fetch the two hash-pinned GWOSC files. Spectral inputs are versioned in the prior study. Two clean runs reproduced [21 theorem reports](proof.log) and all result files byte for byte. The propagation proof required an explicit conversion of the successor index. No physical inference is inside the Lean kernel.

**Goal** — find an internal observable that excludes a physical implementation family.

**Where I stopped** — both families can implement the same prices and outputs on the tested menu. The recorded instruments do not meter the underlying computation.

**Clues toward a solution** — correspondence, reset and relative timing can have measurable costs. Readout agreement alone cannot locate those costs.

**Likely unlock** — independently constrain what each proposed mechanism must store or transfer, then measure a relative effect that survives calibration and changes of apparatus.

**Smallest discriminating experiment** — for the restricted timing rival, one four-versus-one paired comparison suffices. For a physical follow-up see the [address novelty by simultaneous load experiment](REVIEW.md). No finite test separates two exact copies on the entire accessible interface.
