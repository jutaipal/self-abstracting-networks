# What the third frame establishes

Review of [ed531be5](https://github.com/jutaipal/self-abstracting-networks/tree/ed531be5804e42afc1ebfa4b327aa79b75e81906) on 2027-01-01. The subsequent [27ae52ec](https://github.com/jutaipal/self-abstracting-networks/commit/27ae52ecea4fae79dc43ba2ea41bb7d6563b6199) adds log1p_abs and leaves the portfolio construction and tier profiles unchanged. This is a source and proof audit. No fitted model, timing or Python test count was reproduced.

## Useful results

- [FrameRewritingHypergraphTheory.lean](https://github.com/jutaipal/self-abstracting-networks/blob/ed531be5804e42afc1ebfa4b327aa79b75e81906/adversarial_self_abstractor/proofs/FrameRewritingHypergraphTheory.lean#L66-L132) takes decidable joint support as a premise. Two admissible frames cover the items iff some two-coloring leaves no forbidden subset monochromatic. For the hard direction apply the premise to each entire color class. This extends the fixed binary conflict result in [FrameCover.lean](FrameCover.lean). A cross-frame budget requires additional accounting.
- [FatherSonAxiomDuality.lean](https://github.com/jutaipal/self-abstracting-networks/blob/ed531be5804e42afc1ebfa4b327aa79b75e81906/adversarial_self_abstractor/proofs/FatherSonAxiomDuality.lean#L41-L106) transports a chain of unary inference steps to a directed path and back. A rule needing two premises would require both derivations. Reachability of one premise cannot certify that.
- The projector now offers a parity proposal and bounded expression search. A short expression may be much easier to propose with a dedicated operator. That is a testable search advantage.

## What remains conditional

[The portfolio test](https://github.com/jutaipal/self-abstracting-networks/blob/ed531be5804e42afc1ebfa4b327aa79b75e81906/tests/test_universal_math_graph_projector.py#L274-L306) fits actual targets. The [tier profiles](https://github.com/jutaipal/self-abstracting-networks/blob/ed531be5804e42afc1ebfa4b327aa79b75e81906/san/hasa/math_graph_projector.py#L1991-L2003) assign the contradictions. Crystal forbids global parity, parity requires it, and smooth forbids discrete exactness while the other two require it. Hence a triangle follows immediately if those three routes are fixed. Conversely all listed profiles fit three frames by grouping the ordinary, implicit and lookup profiles, then taking parity and smooth separately. The ceiling also comes from the vocabulary. The optional lookup route is off by default. If every item has a checked affordable lookup, those profiles fit one frame.

[ScaleDrivenThreeAxiomsTheory.lean](https://github.com/jutaipal/self-abstracting-networks/blob/ed531be5804e42afc1ebfa4b327aa79b75e81906/adversarial_self_abstractor/proofs/ScaleDrivenThreeAxiomsTheory.lean#L108-L151) proves a crossover for linear versus exponential prices. It supplies no exponential lower bound for a compositional two-frame graph. On signed Boolean inputs a product of L signs takes L−1 binary products for L ≥ 1. A predictor forced to merge adjacent opposite labels is a narrower competitor. The triad theorem at lines 271–277 explicitly assumes three exclusive witnesses and coverage.

[FiniteOccamSolvabilityCapstone.lean](https://github.com/jutaipal/self-abstracting-networks/blob/ed531be5804e42afc1ebfa4b327aa79b75e81906/adversarial_self_abstractor/proofs/FiniteOccamSolvabilityCapstone.lean#L93-L146) proves an exhaustive comparison of three supplied costs. Failure to beat raw storage in two catalogs leaves unsearched codes and other catalogs open. It cannot diagnose noise. Its strict majority bound uses K=2. At K=4 and N=B+3 the counting upper bound is exactly half. Allowing error also requires bounding how many targets a single code can cover.

## Implications for SAN

[BUG-FRAME-01 and BUG-FRAME-02](../../../BUGS.md#bug-frame-01--infeasible-defaults-can-win-the-search) give finite counterexamples for the [consolidator](https://github.com/jutaipal/self-abstracting-networks/blob/ed531be5804e42afc1ebfa4b327aa79b75e81906/san/hasa/frame_consolidator.py#L307-L382). Preserve a checked witness, the budget, catalog identity, and separate bounds on the minimum count. A failed capped search leaves the question open. The checker flag is supplied by the caller. The projector uses empirical maximum error on the supplied domain and keeps selected candidates per tier. Completeness of that list and certification on new inputs require separate arguments.

**Goal** Determine when a specialist is indispensable under the declared resource contract.

**Where I stopped** The Python profiles encode compatibility by convention. The current search cannot prove that every cheaper admissible implementation has been excluded.

**Clues toward a solution** Try compiling the contested operator into the common graph vocabulary. For fixed candidate frames, independent rewrite costs can be minimized per item. Keep errors, description length and discovery time separate.

**Likely unlock** Use a checked compiler or an explicit restriction with a lower bound. Enumerate small frame catalogs exactly, and require certified bounds for omitted candidates before claiming necessity. For a genuine two-versus-three test, exclude all affordable pairs and exhibit an affordable triple on the same tasks.

## A finite rewrite removes the parity primitive

[SignCompilation.lean](SignCompilation.lean) gives a constructive counterexample to reading the exponential cost as a general representation bound. Use the [graph evaluator's sign convention](https://github.com/jutaipal/self-abstracting-networks/blob/27ae52ecea4fae79dc43ba2ea41bb7d6563b6199/san/hasa/math_graph_projector.py#L237-L281). Let every input be a rational p/q with 1 ≤ q ≤ Q, p an integer. Then

    sign(x) = clamp(1 + 2 Q x, −1, 1).

If x is negative, x ≤ −1/Q. Otherwise the argument is at least 1, including at zero. Lean proves the equality after clearing denominators and lifts it through every binary sign-product tree. Thus for L leaves, scale, add, clamp and multiply suffice in 4L−1 arithmetic gates, excluding inputs and shared literals. Balance the product tree for logarithmic depth. The claimed cost counts operations, not description bits. Charge for the coefficient 2Q, connections, exact arithmetic and the search separately. This result concerns expressibility in the graph vocabulary. A shallow or beam-limited search need never find this rewrite.

**A genuine boundary.** Suppose both 0 and −1/Q occur, target values are ±D and maximum absolute error is e < D. Any predictor with global gain bound M must satisfy M ≥ 2Q(D−e) by comparing just these two inputs. Lean proves this necessity in integer units. The scalar bound is sharp in exact arithmetic since (D−e) times the clipped ramp attains it. A gain cap can therefore force failure even with plenty of graph nodes. For a sign product fix other entries positive to obtain the same lower bound in that coordinate, if those two inputs are present.

This isolates a test for a third specialist. Declare the precision, error and gain contract before search. Compare a supplied compiled expression, blind search in the common operations, and the dedicated parity proposal. If only blind search fails, the specialist helped discovery. If the compiled challenger is disallowed, document exactly which constraint it violates and check other feasible challengers. The proof does not certify floating-point arithmetic, unbounded denominator grids or noisy samples.

## Reproduction and scope

[Verification](SignCompilation-verification.txt) records the new proof on Lean 4.37.1. No custom axiom, choice or admitted step is needed. This theory review makes no experimental claims.

I also checked the seven changed Lean sources from ed531be5 against Lean 4.37.1 with warnings treated as errors. FatherSonAxiomDuality passed unchanged. Six needed compatibility edits in temporary copies. All seven then passed. To replay, take the seven files listed below from the upstream proofs directory, run these edits on **scratch copies only**, then run `nohup lean -j1 -DwarningAsError=true FILE.lean` for each. No claim about a different toolchain or the whole suite.

```sh
mkdir -p compat
for f in BimodalGaugeTypeTheory FatherSonAxiomDuality FiniteOccamSolvabilityCapstone FrameRewritingHypergraphTheory NoUniqueAxiomSystemTheory ProbabilisticAxiomPairInequality ScaleDrivenThreeAxiomsTheory; do
sed -E 's/Nat.pos_pow_of_pos [kBnM] /Nat.pow_pos /g;s/List.mem_cons_self (_ _|a t)/List.mem_cons_self/g;s/List.not_mem_nil r3 nilm/List.not_mem_nil nilm/g;s/Int.ofNat_succ n/rfl/g' "$f.lean" > "compat/$f.lean"
done
sed -i '394s/simp \[Nat.mul_comm\]/simp/' compat/BimodalGaugeTypeTheory.lean
sed -i '338s/simp \[hi, h\]/simp [h]/' compat/NoUniqueAxiomSystemTheory.lean
```

## Deciding whether any affordable pair works

[BudgetCover.lean](BudgetCover.lean) gives a finite decision rule. [Verification](BudgetCover-verification.txt) records the Lean version, command and logical dependencies. The code is a reference specification. The production implementation remains unchanged.

Let P be an admissible bundle of frames, H(P) its fixed setup cost, and R_i the list of checked alternatives for obligation i. Retain only routes within the per-route resource and error contract, all evaluated by the same checker. Let c_ir be their nonnegative additive cost in integer ticks. For a budget B compute

    C(P) = H(P) + Σ_i min({B+1} ∪ {c_ir | r ∈ R_i, at least one frame in P accepts r}).

**Criterion.** An affordable assignment exists in the declared catalog iff some P has C(P) ≤ B. A feasible assignment pays at least each row minimum. Conversely, if the sum fits, no sentinel was needed and each minimum is attained by a compatible checked route. Pick one per row. This argument uses the independence of route choices once the bundle is fixed. The proof includes empty rows and unaffordable defaults. It does not require a choice axiom.

**Algorithm.** For two frames, scan singletons and unordered pairs when setup and acceptance ignore order. Include the empty bundle if admissible. With F available frames, the nonempty search then takes F(F+1)/2 bundle evaluations, each linear in the total number of offers at constant acceptance cost. For the five Boolean profile keys at ed531be5, even allowing every valuation gives 32 frames and 528 such bundles. This avoids the product of route-list sizes. For a larger vocabulary, enumerate or bound bundles adaptively. For success, publish the bundle, selected routes, costs and checker results. For failure, distinguish the following cases.

- A complete scan excludes affordable pairs **in that catalog**. To claim a minimum of three, also supply an affordable triple. Without the triple, the whole problem may be infeasible.
- A partial scan with no witness is unresolved. For an exclusion proof, every missing bundle must be ruled out and omitted routes must be unable to change the conclusion. A lower bound valid over all routes for each row can suffice. An odd cycle for one choice does not do this.
- If routes share modules, cause interference, or consume joint memory beyond H(P), account for these decisions in the bundle or solve a coupled problem. Do not apply the sum blindly. The formalization assumes integer prices. For approximate prices use conservative upper bounds on witnesses and lower bounds for exclusions, leaving ambiguous cases open.

**Exact example.** Obligations A and B each cost 1 and respectively require frames a and b. C costs 1 using c or 4 using a. Setup is free. At budget 3 all three frames are necessary and sufficient. At budget 6 two suffice, and one remains impossible. The Lean kernel checks both budgets and the exclusion at 5. The tasks, error allowance and available frames never changed. Only the cost of permitting the rewrite matters here.

**Scope for foundations.** Multiple witnesses for a theorem do not entail multiple axiom systems. A single common checker can accept them all. The result concerns finite admissible implementations and conditional assumptions. Deriving universal coverage in Martin-Löf type theory, HoTT or set theory would require additional hypotheses. The actionable SAN question is which additional language features reduce the total cost of solving new tasks under independently specified contracts.
