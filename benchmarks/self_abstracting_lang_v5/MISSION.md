# Mission Prompt & Provenance (`self-abstracting-lang-v5`)

## Verbatim User Continuation Prompt
> OK, please give commit IDs and go on

## Mission Context
Continuation of the self-abstracting graph language lineage (`adaptive-recursive-sgl@77a4da4a` → `self-abstracting-lang-v2@5ae6aad3` → `self-abstracting-lang-v3@517edc9d` → `self-abstracting-lang-v4@4d0e91af` → `self-abstracting-lang-v5`), directly targeting all three open walls documented in `benchmarks/self_abstracting_lang_v4/OPEN_WALLS.md`:
1. Contractivity-certified compiler-synthesized continuous AST `FIXPOINT(body_ast)` via GPU Jacobian JVP power iteration (`||J_F||_2 < 0.985`).
2. Higher-order molecular graph language (GPU min-plus APSP topological distances + safe dimensionless ratio reductions) evaluated across three real MoleculeNet datasets (ESOL, FreeSolv, Lipophilicity — 5,968 molecules total) under balanced Bemis–Murcko scaffold splits with zero tabular descriptors and shuffled-label null controls.
3. Domain-polymorphic zero-setup (`F_setup = 0`) lifelong online agent operating across heterogeneous 60-task streams combining node, weighted/PDE, and real molecular graph tasks under a unified Anytime Telescoping Kraft-MDL guard.
