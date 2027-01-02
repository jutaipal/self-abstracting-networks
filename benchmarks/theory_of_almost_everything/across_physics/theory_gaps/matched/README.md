# Can a receiver see what it cost to agree on a map?

2 January 2027 · [Study plan](PLAN.md) · [Frozen experiments](Lock.md) · [Fresh live check](Live.md) · [Lean audit](proof.log) · [Request](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-02-matched.md)

**Yes, if the construction consumes a resource the observer can independently probe.** An observer confined to the actuator record cannot tell. In our finite experiment the actuator receives exactly the same commands at the same logical ticks. A second job competes for the controller's spare capacity. Its one-bit deadline result reveals whether the controller spent capacity learning a correspondence.

This measures an opportunity cost. It cannot say what the controller was doing without a matched control. Nor can it tell a graph from a continuous implementation with the same observable resource use.

## What has to be constructed?

A map chooses one of two orientations for each pair of physical addresses. In the ready arm that dictionary is already present. In the fresh arm some entries must be installed. A direct bypass gets decoded commands. The target is a separate device with one starting state and a fixed ordered sequence of addresses, times and payloads.

[Trace.lean](Trace.lean) proves equality of target records, including for different internal representations linked by an output-preserving simulation. If all physical operations everywhere, including preparation and all clocks, are identical, there is no contrasting experiment. Here only the specified downstream operations are fixed. The controllers may do different work.

There is a loophole in any fixed-tape demonstration. A receiver could simply replay the answer with no map-specific message. We require it also to answer arbitrary later requests. For n possible maps separated somewhere by more than twice the allowed answer error, s prior bits and t incoming bits must satisfy

$$
n \le 2^{s+t}.
$$

The proof handles a different distinguishing request for each pair of maps. With m arbitrary independent swaps and exact responses, flipping one orientation changes that pair's decoded address. There are 2^m possibilities, requiring at least m bits in the combined record. Sending the m orientation bits suffices. This is a worst-case requirement conditional on the specified side information. Shared seeds, deterministic schedules and prior calibration can reduce the unknown set. A fixed amount of time or energy per bit does not follow. Preloading also has a cost when the accounting window includes it.

## A clock-free decision

The observer does not read a clock or see the preparation stage. It submits an integer-sized auxiliary job k and gets a completion bit. Baseline spare work b is unknown but shared across probes and lies in [L,U]. The null gives both arms b. Under the rival, the fresh arm has b−h available, with h positive. An uncertainty of at most r integer slots can affect each answer. The job passes at equality. We reserve the target's release and allow no overruns into it in the finite model.

[Deadline.lean](Deadline.lean) proves that a perfect decision on the complete threshold menu exists exactly when

$$
h>4r\quad\text{or}\quad h>U-L+2r.
$$

Two worlds can have different fitted baselines. To share a transcript the ready capacities must be within 2r of each other and so must the fresh capacities. Solving those two inequalities over both baseline choices gives the boundary above. Equality alone does not separate. Thresholds outside the feasible range give constant answers. A **single** fresh probe suffices precisely under the second inequality. If the baseline can change arbitrarily between attempts, an extra charge can disappear into the change. Completely private work and equal padding are also invisible on this interface.

### Minimum experiments found by urH-ASA

[Search](search.py) uses the unchanged ExperimentalUrHASA probe writer to enumerate arm and job choices, with interval responses for every possible nuisance value. Its built-in designer covers up to two queries. The wrapper adds exact minimum set cover for larger fixed batches and minimax recursion over the surviving worlds for decision trees. It keeps every row consistent with an answer, including both branches when either bit is possible. The thresholds and tree are selected without timing data. We supplied the candidate mechanisms and the available operations. [Saved designs](results/search.json) · [Independent checks](results/audit.json)

| Specified menu | Minimum fixed probes | Minimum worst-case adaptive probes |
|---|---:|---:|
| Known b = 12, h = 2, r = 0 | 1 | 1 |
| b = 8…15, h = 2, r = 0 | 7 | 3 |
| Same, with a fee of 0 or 2 on fresh requests | Impossible | Impossible |
| Same fee, with a bypass that also pays it | 9 | 4 |
| Bypass exempt from that fee | Impossible | Impossible |
| b = 8…15, h = 4, r = 1 | Impossible | Impossible |
| b = 8…15, h = 6, r = 1 | 5 | 3 |

**The three-step strategy.** Ask whether 12 units fit in the ready arm. If they do, try 14 in the ready arm. Otherwise try 10. This identifies the pair {8,9}, {10,11}, {12,13} or {14,15} containing b. Try the lower member of that pair in the fresh arm. Failure indicates the two-unit charge. A probe means one independent preparation and one reported bit, with the same underlying b throughout. Calibration, replication and additional checks are separate costs.

[Minimum.lean](Minimum.lean) supplies both a working tree and a lower bound. On an ordered chain of eight feasible worlds the labels alternate, while each query switches from failure to success at most once. A fixed batch of k probes makes at most k+1 distinguishable intervals on that chain. A tree of depth d makes at most 2^d. Thus at least seven or three are needed. Independent exhaustive enumeration found exactly one minimum fixed set of distinct response columns. The full-menu formula also matched 192 finite parameter checks.

[Bypass.lean](Bypass.lean) adds the unknown fee. A fee alone can exactly mimic a charge for construction. Giving the observer a matched direct route creates a ten-world alternating chain and a four-decision upper bound. Nine fixed queries are necessary and sufficient. For the other finite menus the counts are computational certificates in the named search space. The earlier [eight-setting result](../sharing/README.md) prices analog measurements under arbitrary pair interactions, a different nuisance model and unit of cost.

## Controlled finite tests

The [simulator](vm.py) installs actual swaps in lists of two or six pairs. One lane pays an explicitly stipulated one slot per installed pair. The other explanation has access to independent work. A second job uses only the space left on the observed lane. The actuator always starts at logical tick 32. Every invocation checks its entire ordered command record and both requests of every pair. The controller sees the packet. The decision policy sees completion bits only.

Both policies classified all **2,048 cases** across seeds 862013 and 862041, comprising 512 basic, 512 noisy with h = 6 and 1,024 fee-crossed cases. These include different maps and input orders, not 2,048 independent physical experiments. In the adversarial fee control the basic policy falsely attributed a fee to construction for 8/8 capacities. The matched bypass reduced this to 0/8. An unmatched bypass restored 8/8 false calls. Under full padding all 256 checked pairs of answers coincided. [Replay summary](results/vm.json)

## Real CPU measurements under the same operation contract

[Controller](controller.c) · [Scoring](score.py) · [First and repeated measurements](measured)

For each of the two seeds we ran 24 randomized blocks of 16 settings, then repeated both schedules. The 1,536 trials each executed 262,144 commands. In every block all settings deliver the same addresses in the same order. At logical tick j the actuator adds j+1 to that address starting from zero. It runs the same C loop. Full decoded buffers and final states matched byte for byte against the reference. We also verified every dictionary entry. Absolute electrical timings, host scheduling and microarchitectural states cannot be fixed by this procedure.

The uncertain prefix contains 4,096 or 131,072 pair orientations. The suffix is common side information. Each arm consumes the same 16,384 packet bytes. Each mapped arm installs the variable prefix either before the online window or during it. The redundant controller always expands the packet online, even if the answer is known or unused. In an ordinary mapped arm, counting both stages gives exactly the same number of installations whether ready or fresh. The redundant arm can pay twice. Firmware construction, packet generation, common initialization, verification and the cost of supplying already decoded inputs are outside the recorded local bill.

The previous signed probe writer selects four settings at each size. Take fresh minus ready for the symbolic route and subtract the corresponding difference for direct commands. Subtract the small contrast from the large one, then subtract the redundant controller's corresponding change. The primary result is the median of these within-block differences. Here and below, durations are wall times on one host.

| Schedule | Ordinary large online contrast (µs) | Primary adjusted online (µs) | Positive blocks | Adjusted target-only (µs) |
|---|---:|---:|---:|---:|
| 862013 | 144.3 | 133.7 | 20/24 | −13.5 |
| 862041 | 144.3 | 150.8 | 22/24 | −39.1 |
| 862013 repeated | 145.2 | 262.8 | 21/24 | +737.4 |
| 862041 repeated | 144.3 | 172.6 | 22/24 | +115.6 |

All sixteen six-block medians of the adjusted online contrast were positive. The corresponding **ordinary** large-map preparation contrast including prepayment ranged from −0.145 to +0.062 µs across schedules. The ordinary online charge reflects *when* the dictionary was installed. An observation of this charge does not show an irreducible excess lifetime cost. Target-only times varied strongly, with 49/96 positive adjusted contrasts and 47 negative. They offer no reliable classification here. These are paired, correlated controls. A fixed setup cost on the mapped fresh route, or an unobserved timing artifact, would require its own control.

### Fresh one-bit hardware test

[Prospective protocol](Live.md) · [C service](deadline.c) · [Policy and replay](live.py) · [Bits and durations](live) · [Diagnostics](results/diagnostic.json)

The two frozen policies ran on fresh seeds 862103 and 862141. The deadline service measured actual CPU work, compared to five calibration passes per case. One nominal unit expands 65,536 pairs. The decision process receives a single comparison bit per request. It cannot inspect the elapsed times. The finite two-slot alternative becomes installing 131,072 pairs on the measured path instead of using a previously installed dictionary. The hardware timer reports whether the auxiliary job met its deadline. The target still runs on a logical clock after the job, even if the job was late. Thus only the simulator enforces an exact real-time-style release barrier.

| Protocol | Fixed correct | Fixed abstained | Adaptive correct |
|---|---:|---:|---:|
| Basic | 19/32 | 6 | 28/32 |
| Bypass, fee charged | 13/32 | 14 | 28/32 |
| Bypass, no fee | 15/32 | 14 | 24/32 |
| Matched total | 47/96 | 34 | 80/96 |
| Unmatched bypass, adverse control | 6/32 | 20 | 22/32 |

The matched cases cost 333 adaptive probes versus 800 fixed. The adaptive tree always returns a label, with nine false positives and seven false negatives. The strict fixed decoder had nine false positives, six false negatives and 34 impossible codewords. An exploratory nearest-codeword rule raised its score to 73/96, with 13 false positives. Adaptive choices do not have a proven statistical advantage under general hardware noise. The unmatched control gave nine adaptive false positives out of 16 nulls.

Of 48 hardware pairs matched by protocol, baseline and seed, 32 had both adaptive calls correct, 16 had the same call on both, none were reversed. An ideal within-pair label-swap reference gives 4.66 × 10⁻¹⁰ assuming independent exchangeable pairs. Scheduling drift, common calibration mechanisms and reused hardware limit that reference. Observed bits violated the ideal deterministic rule 72/333 times adaptively and 102/800 for fixed probes. The guaranteed minima apply to the mathematical model only.

## Reproduction

From this directory run `nohup sh verify.sh > /tmp/matched.log 2>&1`. Use an absolute LEAN executable if necessary. Two clean runs reproduced [all 27 theorems and the numerical results](verification.log) from the archived records. Use Lean 4.16.0, Python 3.12, NumPy 2.3.5 and GCC 14. Append `--measure /absolute/new/directory` to collect new samples separately. Timings and bits may change. The script confirms the replayed schedules and non-timing fields. Early Lean drafts needed a documentation marker change, a namespaced integer lemma and preservation of a parity assumption in simplification.

**Goal** — detect the physical cost of constructing shared information.

**Where I stopped** — the proofs identify observable shared-resource use under stated controls. A service that hides the work completely can remain indistinguishable. The experiment does not measure the universe's implementation.

**Clues toward a solution** — holding all commands fixed removes the output signal, but another task can reveal contention. A prior map moves the point of payment. A setup fee can produce the same bit pattern.

**Likely unlock** — independently calibrated shared and private routes with prepayment metered from the start, plus an independent reference for actual release times.

**Smallest discriminating experiment** — under the basic finite assumptions use two ready probes and one fresh probe. If a fee can mimic the charge, use the four-step matched bypass plan in the saved design. Without a visible cost channel or a bound on competing explanations, increasing the number of queries cannot resolve the ambiguity.
