# Can unnamed circuits be recovered from wiring?

2 January 2027 • SAN • urHASA-connectome-mdl • OpenAI Codex • [Protocol](PROTOCOL.md) • [Secondary test](COMPLETION.md) • [30-file manifest and environment](audit.json) • [Route scores](results/walk.json) • [Global scores](results/report.json)

> OK, fix both and rerun. Can urH-ASA identify the distributed flight circuits for all 6 DOF from the connectome itself, without supplying the candidate neurons? Hide known circuits and test whether it recovers them.

**Partial anatomical recovery. No six-axis identification.** Withholding names and ranking the entire graph missed all five flight families in the top 100. An anonymous decomposition into output groups followed by searching for missing inputs recovered parts of two circuits. This was an exploratory second analysis after the initial test. The fly study used no spatial data, behavioural training labels, control equations or supplied list of middle neurons. All forward and reverse ranks are scores for anatomical links, without signs, delays or physiological gains.

## What was recovered?

The held-out set contains 38 connections with five or more contacts covering 60 two-edge paths. We removed all those edges together and also three reciprocal connections. The search worked back from **all 2,312 eligible terminals**, selecting up to 20 missing inputs per cell twice. The output included the following complete paths.

| Earlier cell | Next neuron | Motor targets | Rank of earlier cell | Ranks of next neuron | Paths |
|---|---|---|---:|---|---:|
| LPT49 L | DNa10 R | i2 R, i2 L | 13 | 6, 6 | 2 |
| LPT49 R | DNa10 L | i2 R, i2 L | 8 | 5, 5 | 2 |
| DNp03 L | DNa15 R | b3 R, i1 R | 3 | 8, 8 | 2 |
| DNp03 R | DNa15 L | b3 L, i1 L | 4 | 2, 7 | 2 |

The first and last two rows refer to a descent-associated branch and a rapid turn branch respectively. Labels L/R are soma sides. A rank is relative to all remaining unconnected partners of the next cell. These are overlapping paths, four shared upstream branches and twelve distinct predicted edges. We recovered 4/48 descent paths and 4/12 turn paths. The same two-forward-step rule at both stages gave zero full paths. The selected rule missed LPT27 and the DNb01 path, and missed DNa10 to b3 and i1 at 20. At the final motor step, it tied the baseline on the total, 8/24. It lost 4 to 8 in the descent branch and won 4 to 0 in the turn branch.

**Search cost matters.** There were 46,235 first-tier proposals, 9,197 distinct middle cells and 183,603 second-tier proposals. This makes 923,200 paths including 2,400 at the six reference terminals. All eight hits came from those 2,400. The remaining paths lack comprehensive adjudication. Neither precision for new discoveries nor selection of the right group by function has been established. Check [motor proposals](results/motor_proposals.csv), [all hidden links](results/reverse.csv) and every [descent](results/descent_paths.csv) and [turn](results/turn_paths.csv) combination. Reverse rank 101 is censored beyond 100.

In the easier experiment asking for the missing target **given a sender**, the preselected co-connectivity score ranked 32/38 in the first 20 and 35/38 in the first 100, compared with 0/38 in the first 100 by input strength. This is conditional retrieval. It does not count toward the eight recovered paths. See [source-conditional results](results/links.csv).

## Frozen evaluation and implementation

1. [Male CNS v0.9](https://github.com/flyconnectome/2025malecns/blob/2cee740c1e6e558df46875d2ca8e46fb0d03d297/README_RELEASE_BUCKET.md) is a whole CNS reconstruction. Pin inputs via [acquire.py](../acquire.py). Stream all 151,871,794 aggregate rows. Of 7,623,925 nonself rows at ≥5 contacts, retain 6,300,931 with both endpoints in the annotation index. There are 211,743 indexed bodies and 180,076 with retained edges. Unindexed fragments, weaker connections and self-links are outside this graph. Shuffle indices with seed 270702. No anatomical selection by connectivity radius.
2. The evaluator [removes links](withhold.py) using known patterns, never passing identities to the graph functions. Where a supplied field is used it is explicitly marked. The assisted condition supplies only visual projection and mechanosensory masks (14,959) and wing motor masks (67). It therefore cannot show discovery of wing outputs. Body IDs are lookup keys outside the solver. The strict condition infers source-like or sink-like cells by outgoing or incoming strength ≥30 and ≥8 times reverse strength.
3. Split by *unordered* index pair with seed 270703 into approximately 50%, 25%, 25% discovery, selection and final structural test. No reciprocal pair crosses splits. Training boundaries stay fixed through selection and test. For directed weights W, define u1 = Wᵀs, u2 = Wᵀ(u1/in), u3 = Wᵀ(u2/in) with input strength in and denominators floored at one. Form X = u1 + u2/2 + u3/4, and Y analogously from W and output seeds. The six terminals of the expression grammar are u1, X, X/√in and their output counterparts. Search 675 two-arm terms of one or two operations using native SAN urH-ASA _search over minimum, geometric mean and arithmetic mean. Require nonzero pooled mass on both arms. Contact counts here are dimensionless. Different scalings remain sensitive to cutoffs.
4. Select by conditional minimum description length of the second sample's top K = 500 vertices by √(XY). Given overlap a, code a with a fixed header, then the two subsets with ceil(log2 choose(K,a)) and ceil(log2 choose(N−K,K−a)) bits, plus the urH-ASA term code. The proxy, path grammar, MDL metric and search size were provided. This is a narrow test of combinatorial expression selection. The ranking is a proxy constructed from connectivity. It is circular as a test of physiological meaning. The final topology test compares independent pairs on the same nodes. It does not test new animals. Freeze the formula, replay its exact writer encoding, then rescore on the full or separately masked graph. Digest scores before revealing names. No updated methods in san/.
5. The graph-only formula √(XY) replicated 295/500 test vertices. In the assisted analysis the mean of X/√in and √(XY) obtained 340/500 versus 348 for √(XY). The graph-only score is identical to the pooled baseline. See [all terms](results/search.tsv.gz), eight run JSONs including [graph](results/graph.json) and [assisted](results/ports.json), [top 100](results/top100.csv), [all descending ranks](results/all_descending.csv.gz), [reference cells](results/reference.csv) and [ablation table](results/scorecard.csv). Zero-score ties are assigned their worst rank on the family test.
6. Of five families, graph only reached zero even after changing seed to 270704 or cutoff to ten. The top 100 assisted result was three at half-family recall, two if every member was required. The fixed pooled baseline reached four and two respectively. Assisted half-family recall reached four at the other seed and at ten contacts. DNg02 is a distributed 29-cell population and its best rank was 1,121 in the primary assisted run. Assisted DNa10 achieved ranks 5 and 7, shifting to 10 and 11 after deletions. DNp03 shifted from 8 and 10 to 7 and 9. DNa02, a walking comparator, reached rank 26 without labels. The global score favours large bridges over specific behaviour. The graph alone was insufficient in this test.
7. Ten thousand draws with seed 270705 sampled whole descending families without replacement. Doublets were stratified by decile of mean geometric strength. For DNg02 the sparse large-family stratum pooled families of ≥16, so size and strength matching there is incomplete. Family keys split at underscore. Equal or better half-family counts occurred in 100% of graph-only and 1.4% of assisted draws. These are descriptive checks, conditioned on one reconstruction and a retrospective panel. Neither an independent validation nor family-specific significance is claimed.

## Recovering local circuits without supplied output identity

Average-linkage clustering of normalised presynaptic columns at cosine distance 0.80 found 3,127 groups among 5,825 graph sinks. Of 242 groups with four or more members, seven were pure wing motor groups covering 52 of 67 such cells. All six b3, i1 and i2 motor cells formed an exact group, also after deletion. Of 1,140 triples of wing types represented by exactly two cells each, two triples were exact clusters. The comparison is descriptive because motor types share developmental and anatomical constraints. No selection of this group as “flight” occurred before unmasking. The grouping step uses conventional clustering. The primary graph formula applied to every group ranked the two DNa10 cells 4 and 7 for this group, falling to 18 and 43 after deletion. See [masked local ranks](results/groups_masked_focus.csv) and [full local ranks](results/groups_focus.csv).

The secondary search ran on the masked graph. Using urH-ASA, enumerate the 12 words of length two or three on F = W diag(1/in) and B = Wᵀ diag(1/out). W has senders on rows. For a target basis vector e, F e goes upstream. Remove 20% of incoming edges at random, including reciprocal masking, for 160 anonymous terminal cells, one per smaller cluster, each with ≥10 inputs. Select by top-20 recovery on 80 targets (680 withheld links, seed 270706). The best word FBF gave 140/680 versus 51 for FF. Decode and replay the learned writer. The other 80 targets had 578 held links. FBF recovered 136 (23.5%) versus 49 (8.5%) for FF. The fitted word agreed with the previously hypothesised three-step heuristic. No novelty claim. The cluster partition used for sampling precedes this additional random masking and depends on full columns with the 41 original deletions. The scoring function has no access to the partition. This is a conditional, transductive result.

Paired gains on test columns comprised 41 wins, 31 ties and eight losses. A target bootstrap gave +10.5 to +20.2 percentage points at 95%. The conditional sign-randomisation tail was 1/20,001 (20,000 draws, seed 270707, plus-one correction). Overlap of upstream networks can make targets dependent, so this is not animal-level confidence. See [per-target counts](results/target_counts.csv) and [checks](results/checks.json). The reference links were never restored before inference. [First](results/first.npz) and [second](results/second.npz) store the exact top-20 predictions as anonymous indices (-1 padding) keyed by outputs and units respectively, with targets for validation and test. Use lookup.npy rebuilt by prepare.py to restore body IDs. The neural labels are added by the evaluator.

## What would identify a real controller?

**Unresolved** — forward, sideways, vertical, roll, pitch and yaw as independently signed causal outputs. For an unknown local map from motor activity a to body wrench w = B a, any row permutation P gives PB with identical observed connectivity. All 6! assignments survive without a body frame. This counterexample concerns wiring-only data. It is not a claim of six independent actuators. There can be many further ambiguities in signs, delays, body mechanics and feedback. No six-axis flight trial was used or forecast here. Published labels supply biological interpretation after recovery.

**Next test** — withhold a separate reconstruction and blinded cell perturbations. Compare side-symmetric i2 modulation after DNa10 suppression with side differences in b3 and i1 after DNa15 suppression under independent visual stimuli. Measure bilateral activity and wing kinematics with synchronized three-dimensional body pose. Test whole animals and intervention classes. Shared loss across both branches, poor transfer, or a result explained by body tilt alone would challenge selective roles. A more capable solver should replace the short-walk grammar if it improves held-out path recall at a matched proposal budget. Use signed response prediction to replace anonymous connectivity as the objective as soon as matching data exist.

## Reproduction

From repository root, with the environment in audit.json and Liberation Sans fonts. The first two files listed in ../acquire.py suffice. The acquisition below also retrieves the earlier recordings for the approved repairs. Use an empty working directory. Raw connectome data remain external.

```bash
set -e
d="$PWD/benchmarks/connectome_mdl/pathways/flight/discovery/matched/trace"
raw="$(mktemp -d)"
work="$(mktemp -d)"
p="$PWD/benchmarks/connectome_mdl"
f="$p/pathways/flight"
export PYTHONPATH="$PWD:$p:$p/tour:$p/responses:$p/pathways:$f:$f/discovery:$f/discovery/matched"
nohup python "$d/acquire.py" "$raw"
nohup bash "$d/blind/run.sh" "$raw" "$work"
cd "$d/blind"
nohup python brief_blind.py "$work/Flight-search.pdf"
```

The original two fixes and 23 exact digest matches are in the [parent study](../README.md). The global scores were recomputed byte for byte. The additional first-tier walk and conditional checks also repeated exactly. The second scoring pass reused the clustering and second-tier arrays and reevaluated the reference columns explicitly. All 30 output hashes agree. The three-page vector PDF regenerated identically with SHA-256 6954116d70bfd15a91518994fb50b316736e763a034a31cf06147da4a797478c.

**Primary studies** — [Berg et al., male CNS](https://doi.org/10.1016/j.cell.2026.08.015), [Erickson et al., descent](https://doi.org/10.1016/j.cub.2026.10.049), [Croke et al., flight saccades](https://doi.org/10.1016/j.cub.2025.11.035), [Namiki et al., flight motor](https://doi.org/10.1016/j.cub.2022.01.008). Exact search code and numerical environment are pinned in this branch. Original data licence and attribution remain with the respective releases.
