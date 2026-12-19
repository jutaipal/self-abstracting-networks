# Shared targets in fly, worm and trained neural networks

Two neurons form a bi-fan when they both connect to the same two targets. A single pair sharing ten targets forms 45 bi-fans. Counting both bi-fans and the distinct pairs that form them separates the extent of sharing from its concentration.

**Bi-fans were enriched in all four biological circuits.** Relative to each circuit’s own degree-preserving rewires, enrichment was stronger in the early circuits. In higher circuits, fewer pairs than expected accounted for more bi-fans than expected at the one-synapse threshold.

| Circuit | Neurons | Edges | Biological bi-fans | Matched RNN bi-fans | Biological pairs sharing ≥2 targets | Biological reciprocal pairs |
|---|---:|---:|---:|---:|---:|---:|
| Larval fly, early sensory relays | 468 | 3,093 | 4.71× | 0.97× | 1.22× | 4.79× |
| Larval fly, mushroom body and associated circuits | 482 | 7,781 | 3.11× | 0.99× | 0.63× | 0.81× |
| Worm, sensory neurons | 76 | 148 | 3.47× | 1.29× | 3.11× | 9.97× |
| Worm, interneurons | 82 | 479 | 1.53× | 1.00× | 0.94× | 2.07× |

Each ratio compares the observed count with the mean after preserving each neuron’s input and output degrees. Each RNN result pools six initialisations of a two-layer digit classifier. The [full table](run/comparison.tsv) includes RNN controls for the other motifs. [Between-layer comparisons](run/projections.tsv) and [feedforward classifiers](run/mlp.tsv) test sharing across stages.

## What changes the result?

- Kenyon-cell pairs account for 75.3% of higher fly bi-fans. Preserving cell class and hemisphere reduces the higher ratio to 1.10× and the early ratio to 1.86×.
- Requiring three synapses per connection raises the worm interneuron pair ratio to 1.95×. The bi-fan excess persists. The deficit in distinct pairs depends on the threshold.
- Fly sensory afferents lack incoming axon-to-dendrite edges in this matrix. The recurrent comparison uses local and projection neurons. The worm comparison uses exclusively sensory neurons and exclusively interneurons. These populations are proxies for processing stage.
- One connectome per species and one learning task limit generalisation. Wiring alone cannot establish shared computation or a learning rule.

## Inspect or reproduce

- Download [the HTML report](connectome-motifs.html) and open it locally to explore the motif and control tables.
- Inspect the [autoseed_graph growth results](run/seeds.tsv), [per-network estimates](run/estimates.tsv), [rewiring draws](run/tables), [weight matrices](run/models) and [test accuracies](run/accuracy.tsv).
- Follow the [reproduction instructions and data dictionary](run/README.md). The [source loader](run/source.py) downloads checksum-verified anatomical data from [Winding et al.](https://doi.org/10.1126/science.add9330) and [Varshney et al.](https://doi.org/10.1371/journal.pcbi.1001066). The analysis uses [autoseed_graph 0.1.3](https://github.com/jutaipal/autoseed_graph/tree/08460c38b4cc6fc7565bd2eaf9342581ef7e904d).
