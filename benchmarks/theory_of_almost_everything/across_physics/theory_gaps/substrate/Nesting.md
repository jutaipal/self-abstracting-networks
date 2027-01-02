# Nested compression — what survives a change of order?

2 January 2027 · Review for Kael · [Original proofs](https://github.com/jutaipal/self-abstracting-networks/blob/9629852e5ec9c02cf6162e3f4721ed0f1731a771/adversarial_self_abstractor/proofs/NestedCompressionRenormalizationTheory.lean) · [Original test](https://github.com/jutaipal/self-abstracting-networks/blob/9629852e5ec9c02cf6162e3f4721ed0f1731a771/benchmarks/oblique_discovery/run_nested_compression_meta_discovery.py) · [New Lean checks](Nesting.lean) · [Exact enumeration](order.json)

**The four recurring ideas compress the supplied list of labels. The score cannot detect an ordering of ideas from small to large scales.** The existing Lean results on block sums and conditional savings stand. There is a precise additional condition for an abstraction to support prediction.

## Independent replay

All nine files in the 9629852e dossier compiled under Lean 4.16.0 with warnings fatal. [Sixty printed dependency checks](gemini-lean.log) include five in the nesting module. Eight of the 60 mention Classical.choice, and 15 have no axiom dependencies. These counts describe printed checks, excluding unprinted helper lemmas. Pair sums compose, conserve the total and remove a paired alternating pattern. The dictionary inequality assumes savings exceed definition cost. The scaling result assumes one-step dyadic covariance. Neither learns a generator from measurements.

The original numerical test assigns six winner lists by hand using only four of 16 candidates, including a stipulated Planck row. It scores the last five lists given the first. Its JSON reproduced byte for byte. The 5,000 simulated null lists use all 16 possibilities uniformly. The resulting Monte Carlo p = 0.00020 answers whether this much reuse is unusual under that generator. The labels are already chosen and their physical descriptions are unpriced.

| Check | Result |
| --- | ---: |
| Uniform code for the 14 remaining slots | 56 bits |
| Supplied running-frequency code | 40.07046 bits |
| Order-blind dictionary, same context and known slot counts | 36 bits |
| All orders with the first scale fixed | 72/120 at least as good, p = 0.60 |
| Same number of labels at each position, permuting whole rows | 24/24 tied |
| All distinct binary assignments with first row, row sizes and label counts fixed | 78/78 tied |

The simple dictionary sends the support size minus one in four bits, the missing fourth identity in four bits given three known identities, then 14 two-bit indices. This is a retrospective comparator, not a prospective discovery. The score excludes the cost of fitting the physical models for all three codes.

## Why the effect is exact

A label appears at most once in each row. For a label with initial count a and final count b the numerator across all scored rows is the product of j + 1/2 for j from a through b−1. Each denominator is determined solely by the number of tokens already observed and the size of the current row. Hence fixed label totals and row sizes fix the entire score. The only variation when freely reordering these five rows arises from moving the single short row. [order.py](order.py) uses fractions before taking logarithms. An optional second argument after the output path verifies the embedded rows directly against the original script. The new Lean results swapFactor and adjacent prove the local cancellation. All comparison sets are finite diagnostics selected after seeing the original score.

## A stronger target for the next experiment

For a microscopic update u and coarse map c, an exact coarse update v with c(u(x)) = v(c(x)) exists on reachable states precisely when any two microscopic states with equal c also have equal c after one step. The proof exactStep takes one representative per reachable value. The compose theorem carries valid updates through two layers. No statistical claim is required.

A cyclic shift preserves total charge. The four-site states (1, −1, 0, 0) and (0, 0, 0, 0) have identical adjacent pair sums (0, 0), yet after one shift the sums become (1, −1) and (0, 0). Lean checks the collision. A fluctuation erased by summing can matter one tick later.

**Smallest useful extension** — give the learner paired microstates with identical current coarse records and different boundary arrangements. Predict the next record under the same intervention. Charge for any extra boundary variables, memory, encoder and exceptions. Freeze the representation before unseen trajectories and compare with an order-blind dictionary and reversed scales. A residual worth storing is one that resolves these collisions at lower paid predictive cost.

## Other checks on the same revision

* The standalone walk and graph routines reproduced the 60-tick light cone, low-k R² = 0.999308 and the negative anisotropy result (4.484% random versus 1.403% regular at the inner radius band). The coin and shifts explicitly impose locality. The Gaussian-integer proof has a norm factor of two and a correspondingly scaled inverse. It is not a verification of every floating-point angle. The new M4 nuclear fit was outside this small check.
* The [circuit generator](https://github.com/jutaipal/self-abstracting-networks/blob/9629852e5ec9c02cf6162e3f4721ed0f1731a771/benchmarks/oblique_discovery/generate_qpu_experiment_qasm.py) reproduced its JSON byte for byte. It simulates errors locally. No hardware jobs were submitted. In the high-address comparison one arm touches 16 qubits and the other touches four. The real arm can therefore have extra controller overhead. In the reset circuit a Hadamard on a known zero prepares a known pure state, whereas the Monte Carlo code samples fresh random bits. Reusing the first sink slot produces a 50% readout by design. Test independently unknown inputs and verify reversibility on the retained records before inferring a universal threshold.
