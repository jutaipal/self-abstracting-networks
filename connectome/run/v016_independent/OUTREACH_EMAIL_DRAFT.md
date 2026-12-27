# Draft Outreach Emails — Larval *Drosophila* Connectome & Higher-Order Motif Discovery

Attach: `outreach_summary.pdf` (1-page visual summary).

---

## Email 1: Michael Winding (The Francis Crick Institute) — and/or Marta Zlatic / Albert Cardona (MRC LMB / Cambridge)

**Subject:** Automated 4–6-neuron microcircuit discovery on your larval *Drosophila* connectome

Dear Michael,

I come from transcriptional regulation / DNA motif discovery (Autoseed), and we have recently generalised that framework to labelled directed graphs (`autoseed_graph`, C/OpenMP, https://github.com/jutaipal/autoseed_graph) to solve three bottlenecks that usually block higher-order ($k \ge 4$) connectome motif search: hub inflation (MNI support), rare motifs masked by dominant-motif edits (parallel-slope shoulders), and dangling-leaf hitchhiking across sizes (parent-anchored vertical shard pruning + grouped reciprocal-dyad nulls).

We ran a blind whole-brain search on your 2023 larval *Drosophila* connectome (`>= 5` synapses) and checked the discoveries against your own 93 `level_7_cluster` annotations and bilateral homologous pairs (1-page summary attached):

- Simple `k = 3` triangles (`PN -> LHN -> LHN`) are fully explained once hemisphere and your 93 `level_7_cluster`s are preserved (`p = 0.32`).
- In contrast, specific `k = 4–6` closed circuits survive your **93-cluster + hemisphere + reciprocal-dyad null (`p = 0.01–0.02`)**, including:
  1. A 4-area innate + learned coincidence integrator with a closed premotor collateral loop (`mPN iACT B2` + `MBON-b1/b2` $\to$ `CN-27` $\to$ `pre-DN-VNC 5675990` $\to$ `CN-26`; **22× enriched** over the 93-cluster null, **5/5 right-hemisphere instances are exact L/R homologous neuron pairs**).
  2. A 3-layer stacked double bi-fan + FFL (`{2 sensory} -> {2 PN} -> {2 LHN}` + `LHN -> LHN`, `p = 0.02`) reused across **4 sensory modalities and 14 clusters** with 6 exact 6-neuron L/R homologous pairs.
  3. In a blind `k0 = 4` hemisphere-null screen, **12/12** surviving `k = 4` building blocks are `2×2` bi-fans across every major subsystem, stacking into `k = 6` bilateral cascades (`{2 MB-FFN} -> {2 MBIN} -> {2 MBON}`, 13× vs. 93-cluster null, `p = 0.01`; `{2 CN} -> {4 pre-DN-VNC}`, 9×, `p = 0.01`).
- Across **32 matched trained RNNs** (24 standard + 8 with L1, Dale's law, or 2D spatial wiring cost), **31/32 found zero independent motifs** and **0/32 found any `k >= 4` motif** once `k = 2` reciprocity is controlled.

Because connectomics isn't my primary area, I would really value your quick reaction: are these specific 5–6-neuron architectures (`CN-27 -> pre-DN-VNC 5675990 -> CN-26`, or the stacked bi-fan cascades) already known in your analyses or biologically interesting? And would a fast tool like `autoseed_graph` (which also handles neurotransmitter-signed edges) be useful for your newer circuits?

Best regards,  
Jussi Taipale

---

## Email 2: Benjamin Pedigo / Joshua Vogelstein (Johns Hopkins) or Gregory Jefferis (MRC LMB)

*(Use the same 1-page `outreach_summary.pdf`, swapping the closing question to:)*
- For **Benjamin Pedigo / Joshua Vogelstein**: *"Given your work on statistical connectome nulls and bilateral symmetry in the larval brain, I'd love your thoughts on the null hierarchy (grouped reciprocal-dyad + 93-cluster nulls and parent-anchored vertical shard pruning) and whether this kind of calibrated `k = 4–6` motif screen would be useful to the statistical connectomics community."*
- For **Gregory Jefferis / Ashok Litwin-Kumar**: *"Given your work on `PN -> LHN` / `MBON -> LHN` integration (and connectome-constrained RNNs), I'd love your quick take on whether these `k = 4–6` `PN+MBON -> LHN -> pre-DN` circuits and the sharp biology-vs-RNN gap hold up on adult FlyWire with neurotransmitter signs."*
