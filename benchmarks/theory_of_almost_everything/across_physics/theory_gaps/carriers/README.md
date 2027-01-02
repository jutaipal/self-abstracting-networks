# Who carries the rule?

2 January 2027 · [Study plan](PLAN.md) · [Question archive](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-02-carriers.md) · [Lean and replay](proof.log)

**Where a rule is served can be visible. Where it originated can remain hidden.** All six machines give identical ordinary outputs. Under a specified resource interface and cold execution, five classes can be distinguished. An external processor and a protected internal processor stay together in one class. No adaptive choice of these probes breaks that tie. A privately populated cache can collapse all five classes into one.

The question here is about possible finite implementations. The two commands stand for two independently addressable operations. Nothing assigns either operation to QM or gravity. Exchanging their names and reversing the constant preserves the behavior. Identifying a physical split would require additional independently justified observables.

## The finite test

A particle issues A or B. On a w-bit ring A adds k and B subtracts k. Include every k from 0 to 2^w−1. For the main comparison choose w = 3. The controller can be copied to mobile particles, bound to graph sites, split, or served through a gateway. Each ordinary entry holds a direction bit and the w-bit constant. A protected reversible core uses a single copy of k and the phase bit already in the request. All schedules, word widths and decoders are shared background. System state, addresses and baseline hardware are common side information.

The [frozen search](planner.py) selected graph growth by three sites and two A calls. The observer gets only the difference between a busy and an idle meter reading for each probe. Here are the ideal differences in ticks.

| Implementation | A runs at | B runs at | Storage for three new sites | Traffic for two A calls |
|---|---|---|---:|---:|
| PP | Particle | Particle | 0 | 0 |
| GG | Site | Site | 12 | 7 |
| PG | Particle | Site | 6 | 0 |
| GP | Site | Particle | 6 | 7 |
| EE | External processor | External processor | 0 | 7 |
| H | Protected core | Protected core | 0 | 7 |

The two service architectures differ behind the metered gateway. EE forwards the request on a private link to two stored instructions. H uses a protected shared operation there. Their visible traffic and working storage are the same at every allowed workload. An implementation entirely outside the observer's world is just one interpretation of the EE interface. There is no assumption that an external entity must leave that trace. If it can reproduce all internal records, its location is unidentifiable.

Two units per tick, integer division, arbitrary baseline shared inside each pair and error up to one tick on each raw reading give ±2 ticks on each difference here. For odd charges allow both possible roundings as well. The smallest ideal separation in the selected pair is six ticks. The observer must be able to vary the number of particles or sites, distinguish the two commands and meter at least some form of resource use. Each listed zero is an exact **increment** in a specified public account. An external call still executes and pays for traffic.

### What can the observer do with less?

* With access to ordinary values alone, all six implementations agree. In the simulator all 8,160 traces agreed over every start and constant at widths 2 through 5. A separate 5,440 paired checks verified the command swap with k mapped to −k modulo the ring. Without phase anchoring, PG and GP merge, leaving four observable classes.
* The two storage counters together still merge PG with GP. Transfer alone merges GG with EE and H. Local execution alone distinguishes public from protected application. Transfer plus graph storage or transfer plus local execution can resolve the five classes with sufficiently large workloads. [All 16 sensor subsets](design/channels.json)
* With peak size two the minimum fixed batch uses **three** probes. Add two sites, issue AA separately and issue BB separately. With peak size three, **two** probes suffice as in the table. At peak one, even the full menu fails. Size counts additions or commands per probe, not the sum of deployment costs. A reading involves two underlying counter samples.
* **Exploratory one-bit test.** At peak two, compare each of the three measured differences to a reserve of three ticks. Return one bit indicating whether the difference reaches the reserve. Traffic bits 00, 01 and 10 identify PP, PG and GP. For 11, the storage bit separates GG from the common service. Every possible transcript in the controlled reset model was decoded correctly. Three bits are also necessary in the worst case even for adaptive questions with a binary answer and no extra timing channel. This assumes a circuit or quota test permitting the comparison. [Binary experiment](out/binary.json)

## What the Lean proofs establish

[Information.lean](Information.lean) proves a general information bound. If n targets are pairwise more than twice the allowed error apart, a receiver holding s bits and receiving a transcript of t bits must satisfy

\[
n \leq 2^{s+t}.
\]

The units are capacities. Timing, lengths and control flow must be charged if they carry information. Reading A at input zero identifies an arbitrary w-bit constant. **Exact recovery is possible if and only if s + t ≥ w** in the unrestricted fixed-width encoding model. The upper bound splits the word into quotient and remainder. Computing longer on the same retained state and transcript cannot supply a missing bit. A common algorithm may already be present, and any information about k that it encodes counts as prior storage. The packet protocol below need not attain this information bound.

[Resources.lean](Resources.lean) applies the previous [record criterion](../attribution/Attribution.lean) and [MDL criterion](../finite_composition/optimal/Criterion.lean) to four separate resource ceilings. An internal observer can guarantee a label exactly when **no two admissible machines with different labels can produce the same record**. By contrast, a label is shared by all optimal descriptions when an admissible fit is strictly shorter than every admissible fit carrying another label. Empty sets and tied shortest explanations are retained. The theorem allows arbitrary observational loss and error e.

[Observer.lean](Observer.lean) proves the interval construction for two-unit ticks. For a true debit m and per-reading error r, the exact integer interval is

\[
[\lfloor m/2\rfloor-2r,\ \lfloor(m+1)/2\rfloor+2r].
\]

With independent nuisance choices between probes, each pair of differently labelled machines needs disjoint intervals at some probe. Touching fails. An identical public response operator gives identical finite transcripts for every adaptive policy. The cache and label-swap theorems explicitly delimit this statement.

[Minimum.lean](Minimum.lean) proves the five-class criterion in the main model. A label is recoverable via the three probes exactly when it assigns EE and H the same value. It also proves the size and fixed-batch lower bounds above. [Binary.lean](Binary.lean) verifies the reserve decoder and the adaptive binary lower bound. All 29 new theorem declarations and 15 imported declarations were checked in Lean 4.16.0 with warnings fatal, with no admitted steps or custom axioms. The simulator and search are tested separately.

## MDL, storage, execution and transfer

Deployment example with two particles, three sites, word width three and commands AAAB. These are full accounts for the declared model, including private links. They are **not** assumed visible to the observer.

| Architecture | Description bits | Stored rule bits | Execution steps | Transferred bits |
|---|---:|---:|---:|---:|
| PP | 6 | 16 | 8 | 0 |
| GG | 6 | 24 | 16 | 28 |
| PG | 6 | 20 | 10 | 7 |
| GP | 6 | 20 | 14 | 21 |
| EE | 6 | 8 | 24 | 56 |
| H | 6 | 3 | 16 | 28 |

* Description length transmits a three-bit architecture identifier and k once. The six decoders, known inverse relation and board dimensions are common side information. This is a finite code comparison. It makes no claim of optimality over all possible description languages. The two alternative prefix codes give either EE or H a one-bit tag and the rest a four-bit tag. Across 2,232 packets parsing recovered every architecture and constant.
* Storage counts the deployed rule words, including repeated constants. Execution charges one launch and one application per command plus one step per directed packet send. A crossing carries a phase bit and w input bits, followed by w output bits. The internal execution meter counts only local applications. These are model units, with no proposed conversion to energy.
* With a loose cap and the service observation, fixed coding ties EE and H at six bits. Favoring either gives it four bits versus seven and reverses the shortest explanation without changing a reading. A **known global** limit of seven storage bits, 23 execution steps or 55 transmitted bits, imposed separately on this example with the other ceilings loose, eliminates EE while allowing H. The stronger assumption about the global budget does the work. An observer with no such knowledge cannot invoke it.
* [Cost audit](out/costs.json) includes all ceilings, e = 0 or 1 in circular distance for A(0) = 3, the candidate and shortest sets, and 284 checks of the storage–communication split. The rule encoding treats direction as part of a word. An interpreter could instead treat the same bit as data. No experiment here can resolve a purely representational change preserving both values and resource use.

## Search, controls and falsification

The unchanged [ExperimentalUrHASA engine](../../../../../san/hasa/urhasa/experiment.py) composed words and optimized one or two readings. An exact set-cover extension combined its probes when more were required. The objective first minimizes peak workload, then probe count, then maximizes minimum separation. The two-reading alternative minimizes peak subject to that restriction. The search sees the candidate laws and controls. It never receives simulated test answers. It does not learn the menu of possible architectures from scratch.

* The [independent executor](terrain.py) stores actual words in particle, site and private banks, transports binary packets and charges launches, sends and applications. It executed [59 designs](out/enclosures.json) across [36 settings](design/grid.json) with widths 3, 4 and 6, bin sizes 1 through 4 and errors 0 through 2. Every selected interval matched the enumerated answer range. All [900 primary records](out/support.tsv) gave exactly the correct class. An [additional control](controls.py) checked all channel subsets and minimum peaks by independent simulation of 7,344 workloads, including reversed word order and changed starting values. [Verified frontiers](out/controls.tsv)
* The [held-out run](out/holdout.tsv) used seed 270103 for 128 blocks with offsets, constants and raw meter errors shared across six machines. Only the readings entered the decoder. All **768/768** class decisions were correct. 512 machines were identified individually, and all 256 service cases retained both explanations. Shuffling labels within each complete matched block 999 times with seed 270104 gave mean 171.27/768, maximum 209, upper-tail p = 0.001. This is a software association check. The worlds share a simulator and assumptions. [Null scores](out/null.txt)
* **Falsification.** Preposition both instructions at every particle before measurement, and hide backing allocation. A decoder assuming cold execution called every machine PP, producing **640/768 false unique attributions**. Allowing the cache left all six feasible in all 768 cases. If site allocation was visible, the cold decoder rejected all 128 GG cases and misassigned some other cases. [Cache records](out/cache.tsv)
* The [follow-up search](binary.py) allowed an extra control that clears foreign copies before each probe, outside the accounting window. It chose to reset before all three binary readings. With that control effective, all 24 architecture, cache and response combinations passed. Refill before measurement reproduced the private alias. For visible backing, three refill records fell entirely outside the cold model. The expanded model retained truth. The original draft assertion demanded a cold match even on the refill challenge. It was corrected to check the rejection explicitly. A cleared cache is an independent assumption and clearing has no assigned physical cost here.

## Replay and limits

Run `nohup sh verify.sh > replay.log 2>&1` in this directory and compare to [proof.log](proof.log) with `cmp`. Lean 4.16.0 with Std, Python 3.12.16 and NumPy 2.3.5. The checker pins dependencies, recompiles the proofs and compares all output files byte for byte. Draft fixes included an explicit finite index type, elementary arithmetic reductions and explicit finite witnesses. [Plan commit](https://github.com/jutaipal/self-abstracting-networks/commit/c04820134976139bad8378dc6b01be40bcb1c6ac) · [Frozen design](https://github.com/jutaipal/self-abstracting-networks/commit/247af42fd36b34ef92f129635271f40bb93ac711) · [First replay](https://github.com/jutaipal/self-abstracting-networks/commit/0efef32b91aa1a9aeb291095d994a999410840a8)

* **Goal** — distinguish where information must reside from where the present execution obtained it.
* **Where I stopped** — no independently grounded physical storage meter, controlled invalidation or known total budget for the universe. The two hidden service machines are constructed to expose the same interface.
* **Clues toward a solution** — meter an independently conserved resource, change demand on one side and restrict replenishment across the boundary.
* **Likely unlock** — an experimentally justified local capacity or lower bound on unavoidable transit, including the time and bits needed to refill replicas.
* **Smallest discriminating experiment** — if the private link is accessible, count its messages during one uncached A call. EE uses it and H does not. If all private effects remain inaccessible, repeated public probes cannot distinguish those two implementations.
