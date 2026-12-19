# Shared-input and whole-worm extension follow-up

19 December 2026. Exploratory follow-up of selected seeds. Run from connectome/run after source.py.

```bash
python -m unittest test_local_extension test_extension_fast test_deep
for stage in early higher; do
  python local_extension.py --stage "$stage" --motif 602 --depth 5 --workers 4 --stratified --draws 199 --max-tests 2 --output shared_${stage}5.json
  python local_extension.py --stage "$stage" --motif 602 --depth 6 --workers 4 --stratified --draws 99 --max-tests 1 --output shared_${stage}6.json
done
python verify_parent.py
python check_support.py >support.txt
```

The shared-input seed occurs 16 times in sensory neurons and 1391 times in interneurons. Freezing all its internal dyads fixes 31 of 148 sensory edges and 306 of 479 interneuron edges. The minimum adjusted p for one added neuron was 0.52 and 0.075 respectively. In the joint one and two neuron screen the minima were 0.52 and 0.05. These are stage-specific screens, with no direct test of stage differences.

In the interneuron screen path (1,549) had 468 distinct sets versus 42.63 expected. All require AVAR at position zero. Its adjusted p is at the resolution floor of the five-stratum test with 99 null draws. This is a selected finding, sensitive to the null and the test budget.

For the earlier whole-worm clique extension (3,7), C and Python agreed on all 324 observed seven-node signatures and 52413 set counts summed over keys. At path (67,) there were 786 sets versus 51.13 expected. The within-parent adjusted p was 0.025 with 199 draws, above the earlier recursive cutoff of 0.005. All three contributing seed cliques contain AVAL and AVAR. The extra vertex is VA02 in 379 and AS09 in 407. Indices in support.txt and parent7.json are zero-based whole-graph indices. The two searches overlap biologically. This evidence concerns a local neighbourhood and cannot establish independent replication or natural stopping at seven. The seven-node check allowed one new neuron only.

The C null counter compares actual sets on hash collisions, preserves ordered seed roles and supports parents through 15 vertices. Larger parents fall back to generic enumeration. Observed embeddings are retained in Python for recursive growth. Very large jobs may still be expensive. The C table reports an error above 8388608 unique extensions per draw. Eleven tests passed.
