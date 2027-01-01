# When do two local laws save bits?

On 2027-01-01 the `subfield-symmetry-separation` branch extended `unified-self-abstractor-api` at `cdaf5aa20513e75980e064c9993f8dccb2436e12`. The [proof](SubfieldSymmetrySeparation.lean) and [checks](SubfieldSymmetrySeparationCheck.lean) are in `2603611b1b4b1921776a8e46175e5c4191106478`. See [the verification log](SubfieldSymmetrySeparation.txt) and [BUG-007-SYM](../../BUGS.md#bug-007-sym--the-finite-witness-describes-a-stronger-conclusion-than-its-formal-statement).

## What the comparison means

The unrestricted strict conjecture fails. A single theory can use predicates indexed by domain. In a common description language that admits such dispatch, a joint decoder can read the very same pair of local descriptions. On a universal prefix machine a fixed dispatcher adds at most a machine-dependent constant, given the same domain assignment. The count of axiom sets alone cannot force a growing penalty.

**The weaker unconditional result.** Fix any lossless joint code. For two independent choices of an n-bit table there are 2^(2n) pairs and only 2^(2n) − 1 shorter binary strings. Even if measurements repeat each table arbitrarily often, some pair needs at least 2n bits as long as the measurement map remains injective. Two raw tables suffice in 2n bits given n and the measurement rule. This proves existence of a case with no saving for each fixed code. The hard case can depend on the code. See `no_uniform_joint_saving`.

## A strict result with an explicit symmetry

Here the record comes first. Fix n paired observations with side A always 0 and side B always 1. Everyone knows n, the pairing and the side labels. Use a fixed binary convention for constants and a fallback for every other record.

| Code or constraint | Cost on this record | Reason |
| --- | --- | --- |
| Two sector laws | 3 bits | A zero tag followed by the two values. Other records start with a one tag and contain 2n raw bits. |
| Every lossless code invariant in length under independent swaps within pairs | At least n bits | All 2^n swapped records are distinct and have equal length. |
| A single equation using a sector bit s | 3 bits | The equation a XOR (s AND (a XOR b)) produces a and b with exactly the same tag and payload. |
| Invariance under exchanging the two entire sectors | 3 bits suffice | Swapping names globally preserves the compact mode and the literal mode. |

The same witness works for every member of the restricted class. Literal coding demonstrates that the class is populated. If any subset of swaps can increase total length by at most delta bits, the proof gives **L + delta ≥ n**. A strict separation follows whenever n > 3 + delta. This remains true for injective codes without a prefix condition. The two-mode code is prefix-free for fixed n because its first bit determines how many more bits to read.

The exact numbers are conditional description lengths under the stated conventions. Changing fixed interpreters can shift constants. Charging a fixed extra c bits to the separate decoder shifts the threshold to n > 3 + delta + c. Any data-dependent domain assignment would also need to be encoded. Independent local exchangeability is a strong physical hypothesis. Neither a single theory nor ordinary global relabelling requires it. The toy result gives no evidence that our universe obeys it.

## What the earlier proof establishes

[The original file](KolmogorovSubfieldIncompressibilityTheory.lean) proves a finite counting lemma used here. The second theorem defines a surcharge and assumes it is positive. The third takes the lower bound or equality involving a bridge cost as a premise. The fourth assumes a gap. The fifth checks numerical inequalities and a two-Boolean case split. No decoder lower bound of 45 bits follows from that witness. Treating P and its negation as assertions about different domains is consistent. An interesting follow-up would identify a comparably testable restriction motivated by the physics of a particular attempted unification.

## Reproduction

With Lean 4.16.0 on PATH, run from the repository root in a clean checkout. The expected output includes axiom reports for 15 public theorems without `sorryAx` or `Classical.choice`. The extra executable check exhausts all 87,380 binary records for n from 1 through 8. It checks tags, collisions, equal joint codewords, the global swap control, and all 510 local swap masks across those sizes. All checks passed twice. No sampling or random seeds are involved.

```bash
nohup bash -eu -o pipefail <<'LEAN_CHECK' >subfield-verification.log 2>&1
cd adversarial_self_abstractor/proofs
export LEAN_PATH=.
lean --version
lean -DwarningAsError=true -o KolmogorovSubfieldIncompressibilityTheory.olean KolmogorovSubfieldIncompressibilityTheory.lean
lean -DwarningAsError=true -o SubfieldSymmetrySeparation.olean SubfieldSymmetrySeparation.lean
lean -DwarningAsError=true SubfieldSymmetrySeparationCheck.lean
sha256sum KolmogorovSubfieldIncompressibilityTheory.lean SubfieldSymmetrySeparation.lean SubfieldSymmetrySeparationCheck.lean
LEAN_CHECK
```
