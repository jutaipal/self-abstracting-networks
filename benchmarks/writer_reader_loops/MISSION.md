# Mission: Debugging the Writer–Reader Loop (`Math ⇄ Graph` Iterated Dynamics, Wolfram-Style Confluence & Information Loss)

## Verbatim User Prompt
> can you debug the writer and reader with loops. from math to graph and back? play with it for a while, changing models, say 2 hours, then fix if you find bugs. Identify parts that are lost and think if they are relevant, and how the math relates to the initial math in that space. Is there a pattern, does it help the writer. it is bit like the Wolfram thing. if a piece is missing, write that first. commit in the end, regardless of success (negatives are good also to record)

## Branch & Provenance
- Branch: `writer-reader-math-graph-loops` (branched from `hypersphere-math-graph@d93e9c2f`; `main` and all earlier branches untouched).
- Scope: Build unified `MathGraphIR` + v1 Writer/Reader (`Math -> Graph -> Math` iterated $K=8$ hops) across a 12-model diverse mathematical zoo, empirically discover and classify every bug & lost component (Compiler Bugs vs. Gauge Redundancy vs. RG/Noise Contraction vs. Genuine Irreversible Walls), formalize loop idempotence/confluence/energy-drift theorems in Lean 4.16.0, build fixed v2 Canonical Writer/Reader, test whether the fixed-point pattern actually helps the Writer, preserve all negative findings honestly, and produce a 4-page visually verified PDF report.
