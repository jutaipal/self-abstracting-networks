# Multiple blockers, 22 December 2026

Request: “OK, do that look why the suppression happened, and write new longer run if needed”

The (1,7) target has two sink neurons receiving edges from one and three seed neurons. Both (1,1) and (1,3) can beat it by replacing the second sink while keeping the first. The single-shoulder test rejects it because two neighbours outrank it. The new diagnostic requires that all stronger neighbours share one connected fragment obtained by deleting a new vertex, at least one is a strict peak, and a different such fragment has no blocking neighbour. Equal scores disqualify rescue. All connected deletion keys including seed deletions still enter the blocker test. Only previously gated two-node extensions can be added. Original peaks, shoulders and scores remain unchanged. Ranking uses integer observed count times draws minus summed null counts.

## Paired synthetic experiment

    nohup python multi_pilot.py --first 16000 --seeds 512 --draws 999 > replicate.jsonl 2> replicate.err
    nohup python multi_summary.py replicate.jsonl > replicate.tsv
    nohup python -m unittest test_multi_shoulder test_excess_score test_graph_autoseed > tests.log 2>&1
    base64 -d multi_long.jsonl.gz.b64 | gzip -dc > multi_long.jsonl

Raw JSONL SHA256 64ece91d77c124e73ff7f7d4ecba88ba3cca0ffb15810eb3d9a3403a395cc832. See multi_long.tsv. The target_z and rival_z fields are integer excess numerators. Gate uses a 5% maximum test across 14 keys. Counts use disjoint components as in RARE_GRAPH_PILOT.md with independent Poisson(3) background per component. Each non-null case includes 300,000 common and 90 competitor copies. Common_only omits the target. Opposite moves the competitor to (7,7). Weak adds 10 target copies instead of 30. Spill converts a binomial fraction of the common copies into target-like variants with probability 0.0001. Half and matched controls include half or all of that process in the target background. Matched_plus adds 30 independent copies as well. Only the variant process is modelled in that background, leaving the other planted peaks as signals.

The new rule recovered 512/512 same-direction targets and 0/512 opposite-direction targets. Under pure noise 21/512 screens passed the global gate somewhere, zero produced an extra shoulder. Unmodelled variants triggered 512/512 extra calls, half correction 363/512, matched correction 5/512. With matched background and a genuine additional target, 510/512 were recovered. This demonstrates dependence on the assumed background. The correction is known by construction here. Topology and counts alone cannot establish independence in fly. The experiment uses neither overlapping connectome embeddings nor an adaptive search.

## Fly replay

    nohup python -u multi_shoulder.py fly_owner12.json fly_deep_cache > fly_multi.jsonl 2> fly_multi.err < /dev/null &

Reads saved scores for four- and six-node parents only, including all neighbours. No changes to the cache or queue. The diagnostic reuses the original gate and does not fit a variant model. Treat extra calls as candidates. The small 19-draw fly pilot had six geometrically eligible paths before gating, insufficient resolution to assess significance. Full scores.tsv files are needed from the workstation.
