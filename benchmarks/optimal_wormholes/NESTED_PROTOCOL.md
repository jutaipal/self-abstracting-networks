# How many representations to construct and retain?

1 January 2027. Extend the single-template proof on this branch. No main or API changes.

**Objective.** For a known batch of byte-valued rows, minimise deployment bits plus a declared storage charge, under a hard work budget and maximum absolute error e. Report all optimal (constructed, retained) count pairs. Charge search separately from applying the selected program. Distinguish incomplete search and proved infeasibility.

**Language.** Preserve literal exceptions and the previous learned translation curves. Introduce ordered binary composition of previously constructed blocks, arbitrary nesting and reuse. A temporary definition is inlined. A retained one can reference an earlier retained definition. Charge once for shared bodies and every reference. Generate the choices of structure, use positions and storage from the data and legal operations. Do not supply a dictionary, number of levels or requested number of bodies.

**Proof obligations.** Bound enumeration by progress in covering the data. Justify the elimination of arbitrary curve parameters for each structure. Prove decoder consistency, feasibility, global optimality in the stated grammar and completeness of optimal count pairs, including ties. Audit assumptions and compile with warnings fatal.

**Checks.** Compare the Lean solver with an independent exhaustive implementation on a small domain. Include no useful pattern, temporary-only and shared representations, nested calls, storage and budget reversals, an error-tolerance change, reordering and a flat control. Record both gains and failures. Use deterministic enumeration. A full batch is available. No claim of future optimality or speed on real networks.
