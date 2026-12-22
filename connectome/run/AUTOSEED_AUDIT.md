# Fly extension audit, 22 December 2026

Question from Jussi Taipale: “OK, work on the algo. Carefully also check that it conforms to a generalisation of the autoseed paradigm.”

## Definitions and scope

The [AutoSeed graph definition](https://github.com/jutaipal/autoseed_graph#the-idea) compares equal-size connected induced patterns differing by a single node label or by replacement of one vertex with a connected common remainder. For directed labelled chains the only connected deletions are the ends (length at least two). Matching opposite ends gives shifts. Matching the same ends gives terminal substitutions. Marking one site and erasing only its label supplies all substitutions. The test compares every neighbour set for all 1,024 DNA 5-mers. It excludes reverse complement folding, gaps and smoothing. This establishes neighbourhood equivalence within that scope. No speed or optimality claim for 1D follows.

The original owner search uses a fixed seed, directed edge edits, cross-size deletion links and one representative per maximal plateau. These differ from the above. The new parallel replay uses strict positive maxima at each size, flags ties separately, and calls a shoulder only when its sole equal-or-higher neighbour is a strictly stronger peak. The original outputs remain available. The fast implementation fixes the role multiset (seed, previous extension, new extension). A single relabelling changes this multiset so only connected deletion keys are needed. The Python reference supports variable labels. The C index handles 5–8 vertices for the first two screens of a four-node clique. It checks every vertex deletion, including seed vertices. Roles are computational labels. Unlabelled discovery and cell-type-labelled discovery define different neighbourhoods.

Each connected deletion key defines a clique of competitors. Store the three highest scoring distinct candidates per key. Removing self leaves enough information to distinguish zero, one, or multiple blockers. Distinct keys are unioned by candidate identity. This avoids building all pairwise edges. Canonicalisation may still be factorial for symmetric inputs. Duplicate classes within a screen are rejected explicitly.

[SeedExtender](https://github.com/jutaipal/seedextender#the-shard-extension-default-since-v11) subtracts the excess inherited from a seed under random extension. For a uniform independent one-sided DNA flank with a fixed number of eligible seed matches, its inherited expectation is E0/4^a. Here the graph null freezes parent dyads and estimates total conditional child count directly. Replay uses observed minus mean conditional count with the same stratified maximum test. No further seed subtraction is applied. This is analogous only if the conditional expectation accounts for inherited support. Frozen masks can constrain large portions of a graph, and alternative matches can overlap. A stronger test would plant just a parent with random flanks and rerun the full adaptive pipeline on matched nulls. Adaptive selection, mixing, spatial structure, cell type and independent replication remain unresolved.

## Findings

Input fly_owner12_results.zip SHA256 d9c60dc153fed5852d8de8520e45a2017a09415e3415c15ea0ec130f5f7c781d. Snapshot covers 14 completed screens, 1,999 draws, seed 731, 30 proposals per edge, alpha 0.075 over 30 planned screens. Four-node seed 4095. No completed ten-node screen. The three seed cliques share rows 1464 and 1897 (zero-based), both MBON. These data give limited independent support for generalisation across the brain.

* fly_classes.json groups all passing paths under directed isomorphism with a second check preserving seed membership. 13/13 six-node classes, 38/43 eight-node classes, including 22 eight-node classes reported only as shoulders. Three pairs and one triple agree on observed count and seed-marked topology. The triple has 6,283,838 matches and conditional means 15,174.46, 1,856,461.76 and 191.32. Keep every conditional test and never select the smallest background. The audit groups reports only. It leaves the recursive queue intact.
* fly_bounds.json compares only reported competitors. Of the previously passing paths at most 2/13 and 8/43 can qualify as strict peaks or shoulders in their original screens. Adding omitted competitors cannot rescue a suppressed path. Only one previously passing eight-node path remains reachable via those two six-node candidates. New peaks may emerge among unreported rows. These are bounds on retention, not a full rerun.
* fly_neighbour_pilot.json compares all 396 observed root keys using 19 simulation draws from the same seed stream. Legacy 20 peaks and 20 shoulders, strict 2 peaks and 2 shoulders across sizes (one each at six nodes). C and Python agree. Counts are [path, observed, sum over null draws]. The index timing excludes counting and compilation. This pilot compares ranking only. The small simulation cannot resolve the original significance threshold. All one-node extensions share the same core, so a very broad shift rule can obscure distinct rare mechanisms. Use both views until rare-signal recovery is tested on planted graphs.

## Reproduce from connectome/run with Python 3.10+

    nohup python -m unittest -v test_graph_autoseed test_owner test_owner_search > auto_tests.log 2>&1
    nohup python graph_autoseed.py fly_owner12_results.zip classes.json > classes.log 2>&1
    nohup python audit_neighbours.py fly_owner12_results.zip > bounds.json 2> bounds.err
    nohup python pilot_graph_autoseed.py > pilot.json 2> pilot.err
    nohup python replay_autoseed.py fly_owner12.json fly_deep_cache > strict.jsonl 2> strict.err

Replay needs the complete scores.tsv for each corresponding cache key, absent from the uploaded ZIP. It reads all observed scores, reuses their existing adjusted p values, and reports both gains and losses per original parent. It does not simulate a revised adaptive traversal. The graph counter and checkpoint contents are unchanged.
