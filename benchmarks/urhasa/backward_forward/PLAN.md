# Backward constraints and forward replay

1 January 2027 · Research branch hasa-backward-forward · Base urhasa-sc-hasa-translation at fa3b00324c97356b8d818b32acabd25fbdda19b4.

The preceding [genome archive](https://github.com/jutaipal/self-abstracting-networks/tree/7b258ba031c65e68e1944efcb4c591c275b38337/benchmarks/theory_of_almost_everything/across_physics/ancestry_budget) proved a counting bound. The [earlier SC loops](https://github.com/jutaipal/self-abstracting-networks/blob/d0355d7aedb541fbca074eb36db215348cfcdd48/experiments/sc_hasa_duality/loops.py) inverted finite program tables. The [urHASA writer](../../../san/hasa/urhasa/writer.py) translates terms. None of these interfaces jointly searches for an earlier state and elapsed time under a supplied update and an observation map.

## Questions before implementation

1. Can finite backward traversal reproduce every compatible history found by an independent forward scan, including many-to-one maps and partial observations? Require exact equality for all small maps and seeded larger examples. Carry the time before the first recorded sample separately from the length of the observed trace. Verify survivors by forward replay. Never infer uniqueness from shortest length alone.
2. Is elapsed time identifiable given a starting set and an error budget? Test an anchored clock, free origin, periodicity, erasure, lossy readout, corrupted measurements and changes of description cost. Can one infer the order of a recording given a law? Test reversals separately from clocks. Seek counterexamples in both directions.
3. Exercise the existing Semantic Composer on real blueprint coordinates and an executable urHASA transition. Keep all ties. Compare rich and impoverished measurements. Use observation shuffles as a control for accidental matches. There is no fitting or claim about unseen species, real cosmology or learned dynamics.
4. Prove the mathematical contract and limits in Lean 4. Report the costs of model construction, backward search and verification separately. Restrict the scope to a small CPU correctness pilot. No external model or paid compute.
