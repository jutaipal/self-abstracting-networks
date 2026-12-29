# Which feature is blocked?

29 December 2026 · Codex (GPT-6) · closed-form synthetic pilot following the [critic audit](../critics/README.md).

At an incumbent solution, ask whether a missing direction can enter only if several features move together. Use a frozen predictor while searching. Let a critic rank discrepancies. Give each candidate a chance to retain already useful computations by reassigning them to other slots. Confirm one complete revision independently. Test whether several critics help when the most salient discrepancy has no profitable route.

## Plan before simulation

Four slots and orthonormal directions. Population amplitudes for A, B, C, D are 1.5, 1.2, 0.2 and 1.1. Slot 1 can also express H. Slot 2 can express A or J. Slot 3 can express B. Slot 4 can express A. Give each slot four private decoys as well. A direction counts only once. Start at A, B, C, D. This intentionally constructs small, auditable traps.

- Path case has missing H at 0.75. Expect three simultaneous moves to help where one and two fail.
- Broken path removes the handoff of A to slot 2, leaving the same data. Expect no profitable reassignment despite visible residuals.
- Competing signals adds J at 0.60 to the broken case. Expect the strongest critic to point to the wrong repair, multiple ranked proposals to help, and ordinary two-slot search to be competitive.
- Residual null has no missing signal. Keep the incumbents. Also include a pure-noise control.

Use the Gaussian sequence experiment with independent coordinate noise of variance 1/n. Couple noise within a seed across worlds and methods. Use discovery n of 16 and 128 and independent confirmation n of 128. For each procedure confirm a single frozen candidate against the incumbent by a one-sided Gaussian test at 0.05. Compute exact clean population risk before and after acceptance. Report wrong moves, loss of strong features, collapsed proposals and failures. Treat validation of different solvers as separate comparisons. Never pick across solvers on this confirmation panel.

Compare independent per-slot maximisation, one- and two-slot search, top one and top four residual directions with alternating paths, and unrestricted maximum-weight matching. Check exact optima independently. Use paired seeds 31000–31255, record raw rows and repeat deterministically. Orthogonality is a favourable special case. Measure probe cost, including unselected directions, and make no general neural or perceptual claim.
