# Inferring a past and reading a clock

1 January 2027 · [Finite H-ASA solver](../../../san/hasa/backward_forward.py) · [Lean 4](Time.lean) · [Proof checks](verification.txt) · [Experiments](out/results.json) · [Plan](PLAN.md)

**A directed transition graph can supply a clock without time labels.** It has to distinguish the histories that imply different readings. Consider the allowed transitions A → B → C and A → C, starting at A. C is later than A in both cases, yet the state C alone cannot tell whether one or two steps elapsed. The missing information is which path was taken. A second observation may supply it.

We assume a notion of succession. The result explains when that relationship admits a numerical reading and when observations can distinguish the two orders of a recording. It gives no origin for physical succession, calibrated duration, spacetime or thermodynamic irreversibility.

## Code

~~~python
from san.hasa import BackwardForwardSolver, derive_clock

s = BackwardForwardSolver(range(7), lambda x: (x + 1) % 7, lambda x: x)
a = s.solve([3, 4, 5], starts=[0], max_elapsed=6)
assert a.identified_time == 3
assert s.solve([3, 4, 5], max_elapsed=6).times == set(range(7))
assert s.orient([3, 4, 5], max_elapsed=6).status == "recorded"

cert = s.time_separation(3, starts=[0], max_elapsed=6)
assert cert.distance == 3 and cert.tolerates(1)
assert not cert.tolerates(2)
ambiguous = s.solve(cert.overlap_witness, starts=[0], max_elapsed=6, error=2)
assert len(ambiguous.times) >= 2

clock = derive_clock(["A"], [("A", "B"), ("B", "C"), ("A", "C")])
assert clock.rank["C"] == 2 and clock.ticks is None
~~~

Given a closed finite carrier, deterministic step F, sensor P, starts A, horizon T and trace y, solve for every pair (s,t) with s in A, 0 ≤ t ≤ T and

$$\sum_{i=0}^{|y|-1}\ell(y_i,P(F^{t+i}(s)))\le e.$$

The inputs are consecutive readings. Time t counts steps before the first reading. The solver builds a predecessor index once, starts at the last reading, adds observation losses in reverse order and drops over-budget suffixes. It pulls the surviving states back through up to T unobserved steps and checks each candidate again with the original forward callbacks. Determinism gives each starting state one continuation even when many different states share a successor. No inverse function is assumed.

- **Identification** depends on the full feasible set. A single elapsed time can coexist with several initial states. Empty support, ambiguous support and a unique history are different outcomes.
- **Compression** selects all candidates minimising seed bits plus time bits within the tolerance. Fixed-width codes are the default. Optional length tables are checked for binary prefix feasibility. Shared law, clock unit, sensor, codebooks, allowed starts and horizon are conditional information. Lossy encoding here does not pay to reconstruct the error pattern. A shorter feasible description need not give the actual past. One test changes the winning time from 0 to 2 by changing only code lengths.
- **Orientation** runs the solver on both recording orders with identical assumptions. A direction is identified only if exactly one order fits. Feasibility alone does not compare probabilities of equally feasible paths.
- **Integration** is opt-in. The public H-ASA namespace exposes the solver and graph clock. The adapters use an executable unary urHASA term, or Semantic Composer measurements of a supplied finite program dynamics. Existing director, training and SC defaults are unchanged. No implicit historical dynamics are attributed to SC.

## What Lean proves

Thirty theorems check the specification. Python uses indexed search and graph traversal, while Lean computes by finite filtering and layer enumeration. Correctness of the optimised Python implementation is tested against independent forward and path enumerations.

| Question | Result | Theorems in [Time.lean](Time.lean) |
|---|---|---|
| Does the search keep exactly the compatible histories? | Backward accumulated cost equals forward replay. The minimum filter preserves every tie. | `backwards_correct`, `solve_iff`, `shortest_iff` |
| When is a monotone reading possible? | Rooted path lengths are bounded by B iff a nonnegative integer reading bounded by B can rise on every reachable edge. In a finite graph this excludes precisely reachable cycles. | `order_iff`, `rising_bounds_length` |
| When can every edge count as one tick? | With bounded paths, all paths from the allowed origins to each vertex must have the same length. The maximum path construction then recovers the unique readings on reachable vertices. | `ticks_iff`, `clock_reads_length` |
| When can data determine elapsed time? | Feasible sets from different times must be disjoint in observation space. With at most e substitutions, this holds for all records of fixed length exactly when every pair of predictions from different times differs in more than 2e positions. | `clock_iff`, `ham_triangle`, `common_word`, `robust_time_iff` |
| What is lost without an origin? | Moving the start k steps forward and decreasing elapsed time by k leaves every future reading unchanged when both starts are allowed. Recurrence defeats an unrestricted absolute clock. | `origin_shift`, `free_origin_impossible`, `recurrence_obstruction` |
| Can the unit be recovered? | One step of a coarser law can be k steps of the original. A sensor shifted by one update exactly mimics a one-tick time error. | `stride`, `shifted_sensor` |
| When is direction invisible? | For a hidden transformation R with F(R(F(x))) = R(x) and P(R(x)) = P(x), the reverse recording is generated from the transformed terminal state. This preserves admissibility if that start is allowed and the error criterion is reversal invariant. | `mirror_trace`, `mirror_admissible` |
| When can two frames reveal direction? | With full state and arbitrary starts, the pair x, F(x) is also valid in reverse precisely when F(F(x)) = x. Even a bijection may orient a pair. | `reverse_pair_iff` |

The graph construction assumes all concatenations of declared edges are allowed. Partial observations can create spurious paths by conflating distinct hidden states. For those problems use the generator on the hidden carrier and project at measurement time. A closed finite total dynamical system eventually revisits a state. Its useful clock therefore needs a restricted interval, an external record of cycles or a richer state. A rank can encode order without measuring duration. Related context includes [Lamport on logical clocks](https://lamport.azurewebsites.net/pubs/time-clocks.pdf) and [thermodynamic time asymmetry and boundary conditions](https://plato.stanford.edu/entries/time-thermo/).

## Checks and counterexamples

**All small systems.** The [tests](../../../tests/test_backward_forward.py) cover all 27 deterministic updates on three states, eight binary readouts, eight length-three binary records, two budgets and two initial sets. All 6,912 history sets agreed with direct forward scans. Across all 512 labelled directed graphs on three vertices, including self-loops, and seven nonempty sets of origins, 283 admitted unit clocks, 108 admitted only a rising rank and 3,193 had a reachable cycle. These are enumeration counts, without a prior over physical systems.

**Two actual software interfaces.** The learned urHASA translation of one step on a seven-cycle was four applications of a stride-two primitive. Both terms agreed on all seven states. Observing 3, 4, 5 from origin 0 gives t = 3 up to horizon 6 and t in {3,10} up to horizon 10. With all starts available every time from 0 through 6 fits, but the backwards recording is impossible. Measuring only distance from zero instead makes both orders of 0, 1, 2, 3 admissible with arbitrary starts. Fixing the initial boundary removes the ambiguity.

For SC, 24 ordered programs use four existing concepts and two modes. The supplied rule makes the injected concept the next base. In peel mode it swaps the two, while in nested mode it rotates the previous base among the other three concepts. SC supplies seven numerical blueprint coordinates per observation. With t pinned to zero, one reading left six possible programs in every case, two left two and three identified one. See [all candidate sets](out/programs.json). This demonstrates finite observability under a known artificial update. It says nothing about learning those dynamics or generalising to new concept libraries.

**Calibration matters.** Eight seeded, relabelled 31-cycles each used a random five-symbol sensor. Every phase provided a seven-reading query with a known starting state, within one period. The 31 queries per system are dependent. Neither parameters nor readouts were fitted. Every forward and reversed feasible set matched the baseline.

| Condition | Unique time | Ambiguous time | Infeasible | Wrong unique time |
|---|---:|---:|---:|---:|
| Correct sensor | 248 | 0 | 0 | 0 |
| One altered middle reading, one error allowed | 243 | 5 | 0 | 0 |
| Sensor table shuffled once per system | 0 | 0 | 248 | 0 |
| Constant sensor | 0 | 248 | 0 | 0 |
| Sensor one tick ahead, follow-up control | 248 | 0 | 0 | 248 |

All true times stayed feasible with one altered reading. Only four of eight systems guaranteed identification for **every** single substitution. The minimum distances were 2, 3, 1, 3, 3, 3, 2 and 2. The [certificates](out/results.json) store closest pairs and explicit ambiguous records at the first failing budget. For clean data, six queries admitted both orientations despite a unique elapsed time conditional on the recorded order. The follow-up phase shift preserves the entire trajectory but miscalibrates the time origin. It caused a one-tick error modulo the period in every case. Perfect replay checks internal consistency. It cannot validate a sensor against the world. See [all queries and counts](out/queries.tsv).

## Reproduction and cost

From this directory in the research branch with Lean 4.16.0 on PATH, Python 3.12.16, NumPy 2.3.5 and the SAN dependencies installed, run

~~~bash
nohup bash replay.sh > replay.log 2>&1
~~~

The script verifies the full Lean dependency listing, runs 13 backward-forward and 12 urHASA regression tests, then compares two fresh executions and the archived outputs byte for byte. On this shared CPU environment the full check took about 8.1 seconds, with peak child memory about 308 MiB. Seeds 270101–270108. All 30 theorems checked without admitted statements or Classical.choice. This is a finite algorithm audit. There is no fitted predictor, distributional calibration or biological benchmark claim.

For N states, horizon T, window W and C compatible histories, the index takes N step calls and O(N) storage. The worst-case reverse traversal costs O(N(W+T)), plus O(C(W+T)) forward verification. Unit-cost pure callbacks are assumed. The explicit pair-distance audit costs O(WK²) for K candidate start/time pairs. The graph clock uses linear graph traversal. Dense ambiguity can make scanning forward cheaper. In the blind control replay alone took 161,448 update calls. No speed advantage is claimed.

### Open test and related work

- **Goal** — Infer histories for large structured generators with observations and unknown calibration.
- **Where I stopped** — The current exact solver enumerates a finite carrier. It cannot invert a continuous physical universe or infer a correct physical sensor by itself.
- **Clues toward a solution** — A phase error survives perfect reconstruction, while a shuffled readout can fail immediately. Forward fit alone cannot decide between a shifted clock and shifted sensor.
- **Likely unlock** — Use symbolic predecessor constraints and independently timed anchor measurements. A bounded search must distinguish incomplete exploration from proved infeasibility.
- **Smallest discriminating experiment** — Supply a second independently calibrated reading and test whether it removes the wrong phases without excluding the true ones under the stated tolerance.

This branch extends the [urHASA translator](../README.md) and [SC pilot](../sc_hasa/README.md). [Earlier catalogue inversion and the genome replay bound](PLAN.md) are separate baselines. OpenAI Codex (GPT-6) · 1 January 2027.

[Succession from an unordered set](succession/README.md) removes the supplied order and tests when a compressed path can recover adjacency, direction and a midpoint.

[Common states and scale composition](common_present/README.md) allows different hidden routes through the same readings. Two unordered measurements can force a state at any position. Reversal-invariant constraints preserve the ambiguity of direction. The companion test measures when a Semantic Composer plan respects a deterministic projection.
