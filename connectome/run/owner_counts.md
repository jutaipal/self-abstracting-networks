# Canonical ownership of graph extensions

20 December 2026. User direction: count extensions individually like k-mers, keep rare peaks and shoulders, avoid an occurrence-sized table. This is a separate engine. The original and partitioned reference counters remain unchanged.

## Exact rule

A parent is a sorted k-vertex set together with all compatible ordered embeddings. For each connected extension with one or two added vertices, let T be its entire vertex set. Every possible parent subset of T either is the current parent or differs by one or two replacements. Look these up in a hash table of **parent sets**; verify exact vertex equality on any matching hash.

For a child T, take the union of all valid extension signatures from all its parent subsets, and count that union exactly once, at its first valid subset in sorted parent order. This is equivalent to counting distinct (signature,T) pairs. If the parents are all weakly connected, every contained parent of a connected child is valid, which permits additional early rejection. For children with exactly one new vertex in the parent union, use the first parent of the k+1 set even if its own growth order is invalid; emit all valid signatures across the contained parents.

Complete symmetry orbits can be represented by one ordering and canonicalised under the supplied permutations. Incomplete orbits keep literal orderings and require the canonical signature to exist among those orderings, matching the original engine. No edge, neuron, seed or occurrence is discarded. A small direct-mapped canonicalisation cache stores full keys; collisions only trigger recomputation.

When two new vertices are outside the union of all parents, no other parent can occur in the child. For a single full orbit, group the new vertices by incident signature. Count pairs combinatorially, then correct for actual edges between them. For one new vertex inside the union, group the outside vertices by their incidence to the entire k+1 set; they have identical extension-signature sets. Use a small histogram and count each group at once. These shortcuts also preserve induced absent edges.

The final histogram grows with distinct signatures. Working memory includes the adjacency matrix/list, parent sets and symmetry representatives, bounded per-parent scratch arrays and a fixed-size signature cache. There is no table indexed by child occurrences. Counts are unsigned 64-bit in C, with checked addition. The existing screen uses signed 64-bit records; extraordinarily large counts could require a wider statistical accumulator. The current limit of 15 parent vertices follows the 64-bit signature encoding.

## Validation

Run from connectome/run on Linux. `python -m unittest test_owner test_owner_search` checks overlapping and incomplete orbits, recursive parents and agreement with the original Python and C counters. Search tests check the score rows and RNG replay across serial/parallel workers as well as exact ordered occurrence reconstruction. The original overnight screen and checkpoint hashing are unchanged except for an optional precomputed histogram input.

`python bench_owner_large.py` tests the closed-form count of a graph with four core vertices, 40 interchangeable parent leaves and 956 external vertices. The 780 six-node parents each contain the core and two leaves. The child pattern with two outside vertices occurs exactly C(40,2)*C(956,2)=356,062,200 times. This exceeds the user's prior 134,217,728-entry limit within a single signature. Other keys also have closed-form counts. The test does not establish real-connectome runtime.

`python bench_owner.py` runs one observed whole-worm parent. For fly, `python bench_owner.py --animal fly --width 1` tests the whole six-node parent with 20,716 ordered embeddings. `python bench_owner.py --animal fly --subset 40 --shuffled` compares the two-step counter on a small real-data subset; subset selection is only a benchmark and is never applied in discovery. Timings are exploratory wall-clock comparisons from this shared CPU environment, with other tests occasionally running. Full fly two-step counting remains more expensive and needs a workstation trial.

## Run

Wait until the previous fly process has stopped; do not write into the same checkpoint from two processes. The ownership runner computes observed counts without materialising occurrence lists. After screening, it queues passing paths and reconstructs ordered embeddings only when that parent is visited. This preserves the previous traversal order and exact RNG stream. It reports MNI when a queued pattern is reconstructed, and null for unvisited patterns (including terminal patterns). It checks reconstructed counts against the histogram. The previous cache is compatible if the graph, settings, parent order and seed are identical.

```bash
cd ~/connectome-extension/connectome/run
git pull --ff-only
python -m unittest test_owner test_owner_search
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u owner_search.py --animal fly --stage whole --motif 4095 --depth 8 --draws 1999 --workers 12 --max-tests 10 --stratified --grow-shoulders --checkpoint fly_deep_cache --output fly_owner8.json 2>&1 | tee -a fly_owner8.log
```

The eight-node cap is intentional for the next pilot. A failed or capped run is not evidence of natural motif termination. Candidate enumeration remains combinatorial; the new engine removes the occurrence-capacity limitation, but large numbers of parent sets, distinct signatures, or accepted descendants may still take substantial time/memory. Tests are exploratory and do not establish confirmatory p values for adaptive growth.

## Pilot results (2026-12-20)

The five regression test groups passed. Final two-node benchmarks recovered all
3,314,801 worm occurrences (7.93x speedup) and all 5,800,523 shuffled fly
subset occurrences (51.37x). The earlier one-node full fly benchmark recovered
2,235,243 occurrences (13.85x). The synthetic 356,062,200-occurrence signature
was counted exactly in 0.30 s. A full observed fly two-node pilot did not
finish within 120 s on this shared host; its count and speedup are unknown.
Raw completed timings and the timeout are preserved in owner_benchmarks.jsonl.
No new biological enrichment or significance result is claimed.
