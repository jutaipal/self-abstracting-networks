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

## Email 2: Gregory Jefferis (MRC LMB) / Sebastian Seung & Mala Murthy (Princeton — FlyWire) / Ashok Litwin-Kumar (Columbia)

**Subject:** Signed-neurotransmitter `k = 3–6` microcircuit discovery on adult FlyWire v783 (and larval *Drosophila*)

Attach: `flywire_signed_summary.pdf` (and optionally `outreach_summary.pdf`).

Dear Greg / Sebastian / Mala / Ashok,

I come from DNA motif discovery (Autoseed), and we recently generalised that framework to labelled directed graphs (`autoseed_graph` v0.1.6, C/OpenMP, https://github.com/jutaipal/autoseed_graph) with MNI hub control, parallel-slope shoulder detection, grouped reciprocal-dyad nulls, and parent-anchored vertical shard pruning to eliminate dangling-leaf hitchhiking.

We ran it directly on the adult **FlyWire v783** connectome using Dale's-law signed neurotransmitter labels (`ACh`, `GABA`, `Glu`, `DA/Mod`) under strict **hemisphere + Dale's-law reciprocal-dyad nulls** and **developmental hemilineage (`ito_lee_hemilineage`) stress tests** (1-page summary attached; runtimes 17–97 s on CPU):

1. **12,548-neuron Whole Central Brain (`>= 50` syn, 97 s):** Strong `k = 2` reciprocity is dominated by fast E–I feedback (`ACh⇄Glu`: **7.88×**; `ACh⇄GABA`: **4.95×**), while neuromodulators sit at ~`1.0×`. At `k = 3`, the #1 motif across the entire central brain is an **incoherent GABAergic disinhibition FFL** (`Cent:GABA -| (Cent:ACh -> Cent:ACh)`, 207 MNI, 91 exact L==R cell-type homologs, **3.1× even against 196 developmental hemilineages, `p = 0.02`**), alongside an ascending-sensory negative feedback shoulder (`AN:ACh -> Cent:ACh -> Cent:GABA -| AN:ACh`, `p = 0.02` vs. 196 hemilineages).
2. **Olfactory + LH + MB + Descending (`4,136` neurons, 72 s):** Direct adult conservation of the larval `sensory -> PN -> LHN` architecture, now neurotransmitter-resolved: `ORN_DL1 (ACh) -> {DL1_adPN ⇄ DL1_adPN (ACh)} -> {2 LHLN:GABA + 1 LHLN:Glu}` (**18× vs. 68 developmental hemilineages, `p = 0.02`**), plus cholinergic `DN` steering hierarchies flanked by GABA/Glu inhibitory `DN` shoulders (`p = 0.02` vs. 68 hemilineages).
3. **Central Complex (`2,120` neurons, 17 s):** Cleanly separates **lineage-wired** compass projections (`EPG/PEN -> EL`, explained by 31 hemilineages, `p = 0.24–1.00`) from **sub-lineage synaptic clustering** (`{hDeltaA:ACh ⇄ FB4Z:Glu}` and 14-edge `{3 hDeltaH:ACh} ⇄ {2 FB5R/U:Glu}`; `{4 ER4d:GABA}` ring cliques at **411×**; `{3 ER4m:GABA} -| EPG` at **120×**, all `p = 0.02` vs. 31 hemilineages; and a 3-NT `{2 ER4m:GABA} -| EPG -> PFL2 |- Delta7:Glu` compass-to-steering circuit discovered via `max_step = 2`).
4. **Comparison to 32 matched trained RNNs (24 standard + 8 with L1, Dale's law, or spatial wiring cost):** Even spatial+Dale RNNs produce **0 independent `k >= 3` microcircuits** once `k = 2` reciprocity is controlled.

Because connectomics isn't my primary field, I'd love your quick reaction: do any of these sub-hemilineage signed circuits (such as the brain-wide `Cent:GABA` IFFL dominance, dual GABA+Glu `LHLN` co-targeting by `adPN`s, or the `hDelta ⇄ FB` `ACh⇄Glu` cliques) stand out as biologically interesting, and would `autoseed_graph` be useful to your group?

Best regards,  
Jussi Taipale

---

## Email 3: Benjamin Pedigo / Joshua Vogelstein (Johns Hopkins)

*(Use `outreach_summary.pdf` + `flywire_signed_summary.pdf`, closing with:)*
*"Given your work on statistical connectome nulls and bilateral symmetry in larval and adult Drosophila, I'd love your thoughts on the null hierarchy (grouped reciprocal-dyad + 93-cluster / 196-hemilineage nulls and parent-anchored vertical shard pruning) and whether this kind of calibrated `k = 3–6` motif screen would be useful to the statistical connectomics community."*
