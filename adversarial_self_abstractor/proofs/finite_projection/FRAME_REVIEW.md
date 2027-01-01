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
