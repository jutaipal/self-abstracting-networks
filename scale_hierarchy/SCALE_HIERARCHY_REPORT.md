# Scale-Invariant & Hierarchical Autoseed: CPU Netlists, Animal Connectomes, and Natural Images

**Branch:** `scale-hierarchy-autoseed`  
**Repository:** `self-abstracting-networks` (`scale_hierarchy/`)  
**Engine:** `autoseed_graph` v0.1.7 (`fastmotifs` C MNI ownership engine + exact reciprocal-dyad null) & `scale_autoseed.py` (isometric 2D contour-pyramid Autoseed + exact 2D FFT phase-randomised null)

---

## Executive Summary

We extended the **Autoseed** local-maximum motif-discovery paradigm (zero neural networks, zero supervised labels, exact null calibration) along two orthogonal axes of **scale invariance**:

1. **Track A — Hierarchical Graph Renormalisation-Group (RG) Autoseed (`hierarchical_autoseed.py`):**  
   Recursively runs *discover significant local maxima $\to$ greedily pack node-disjoint instances $\to$ contract into typed super-nodes (`L1_M0`, `L2_M0`, …) $\to$ re-discover* across up to 4 RG levels. Tested identically on **6 real ISCAS-85 digital hardware netlists**, a **synthesized 32-bit Ripple-Carry ALU**, **rewired hardware null controls**, **5 biological connectomes** (*C. elegans*, larval *Drosophila*, adult FlyWire v783 Central Complex, Olf+LH+MB+DN, and 12.5k Central Brain), and **2 matched trained RNNs**.
   - **Negative controls & trained RNNs:** Both degree- and label-preserving rewired hardware nulls (`c6288_NULL`, `synth_32bit_alu_NULL`) and both matched trained RNNs (`wormwhole8101`, `wormwhole8102`) produced **0 false abstractions (true nesting depth = 0, compression = 1.00×)**.
   - **Regular digital hardware climbs 4 true nested RG levels and tiles 59%–80% of the entire circuit:** On real **ISCAS-85 `c6288`** (16×16 Braun array multiplier, 2,448 gates), Autoseed blindly climbed **4 nested levels** (`2,448 → 482` nodes, **5.08× compression**, up to **38 raw gates/module**): `449` disjoint 3-NOR Half-Adder cores $\to$ `202` disjoint 8-NOR **Full-Adders** (`202 vs 0.0`) $\to$ `82` disjoint 18-gate **2-bit slices** (`174 vs 0.0`) $\to$ `26` disjoint 38-gate **4-bit super-blocks** (`40 vs 0.0`). On **`c1355`** (NAND-expanded XORs), it climbed **4 levels** (`2.72×`, 18 gates/module), whereas on **`c499`** (the functionally identical circuit with XORs already collapsed to single primitive gates), it stopped cleanly at **1 level** (`1.36×`, 3 gates/module). Irregular control logic (`c880`, `c432`) stopped at **0 levels**.
   - **Animal connectomes sit in a distinct architectural regime — genuine 1- to 2-level super-circuits, yet sparse whole-brain compression (1.02×–1.11×):** Biological brains are **neither** flat like trained RNNs (`depth = 0`) **nor** globally tiled like digital multipliers (`depth = 4, 2.5×–5.1×`). Both larval and adult *Drosophila* connectomes exhibit **statistically significant Level-2 super-motifs ("circuits of circuits", up to 10 raw neurons/module)** — including larval 10-neuron **`(sensory→PN)₂ → LHN` olfactory-to-Lateral-Horn super-circuits** (`14 vs 3.16`, $p=0.05$), adult FlyWire **10-neuron `Ring:GABA` compass super-cliques** (`16 vs 0.10`, $p=0.04$), and adult FlyWire **10-neuron GABA/Glu-gated excitatory-inhibitory super-circuits** (`35 vs 2.46`, $p=0.03$) — yet **never exceed true nesting depth 2** and absorb only **2%–10% of brain nodes**. Brains deploy sparse, localized 2-level microcircuit modules embedded inside a largely non-repeating, globally integrative backbone.

2. **Track B — Scale-Invariant 2D Isometric Autoseed on Images (`scale_autoseed.py`):**  
   Generalizes `kmer_nd` to continuous 2D images across isometric scales ($1.0\times\text{–}4.0\times$) via a 5-symbol oriented-contour pyramid (`0=bg, 1=—, 2=/, 3=|, 4=\`), **exact 2D FFT phase-randomised image nulls**, 2D Huddinge-1 local-maximum peak calling, and $5\times 5$ **Visual Patch-PWMs**.
   - **Null calibration:** Replacing an orientation-channel torus-shift null (which generated 9–14 false positives on smooth Gaussian noise due to breaking smooth curved isocontours) with an **exact 2D FFT phase-scrambled image pyramid null** eliminated pure-noise false peaks (**0 false peaks** on synthetic smooth noise; **1 peak** on 60 phase-scrambled cat photos vs. **9 peaks** on real cats).
   - **Controlled multi-scale synthetic benchmark (B1):** Blindly discovered crisp triangular-apex (`146 vs 0.37`, `IC = 68.8 bits`) and horizontal-base (`140 vs 0.33`, `IC = 63.6 bits`) PWMs across all 4 isometric scales ($1.0\times\text{–}2.83\times$), achieving **88.9% localization recall** on large held-out 24 px shapes and visually detecting both tiny ($1\times$) and giant ($3\times$) planted triangles in clutter.
   - **Real Oxford-IIIT Pet cat photos (B2, train $n=60 \to$ held-out test $n=60$):** Blindly discovered 8 multi-scale Visual Patch-PWMs present in 39–54/60 cats (`IC = 30–50 bits`, $p=0.02$). Strictly out-of-sample on held-out photos:
     - **Single top PWMs:** **AUC = 0.869–0.964** ($p = 1.7\times 10^{-12}$ to $9.1\times 10^{-19}$) for held-out cats vs. phase-scrambled cats, and **4/6 top PWMs significantly enriched on held-out cats vs. held-out floppy-eared dogs** (`CatPWM#0`: **AUC = 0.627**, $p = 0.0084$; `CatPWM#3`: AUC = 0.612, $p = 0.018$; `CatPWM#2`: AUC = 0.607, $p = 0.022$).
     - **Unsupervised top-6 PWM ensemble (zero dog labels seen in training):** **AUC = 0.998** ($p = 2.5\times 10^{-21}$) vs. phase-scrambled cats, and **AUC = 0.636** ($p = 5.2\times 10^{-3}$) vs. floppy-eared dogs.
   - **Honest capability boundary:** Visually inspecting held-out overlays confirms `CatPWM#0` locks onto real cat facial geometry (eyes, ear contours, muzzle) across breeds, **while also firing on strong background geometric corners** (e.g., a flower-pot rim beside a Siamese cat). A single rigid $5\times 5$ oriented-contour patch cannot distinguish a curved eye/ear corner from a curved ceramic rim without **combining Track A + Track B** (hierarchical parts-of-parts constellations).

---

## Track A: Hierarchical Renormalisation-Group Autoseed (CPU vs. Brain vs. RNN)

![Track A: CPU Netlists vs. Animal Connectomes vs. RNNs](track_a_results/track_a_cpu_vs_brain.png)

### Method (`hierarchical_autoseed.py`)

At each RG level $\ell \in \{0, 1, 2, 3\}$:
1. **Discovery:** Run `autoseed_graph.fastmotifs.grow` (`n_null=99`, `neighbourhood="edit"`, `vertical_shard=True`) with exact degree- and label-preserving reciprocal-dyad rewiring (preserving hemisphere `side` on bilateral connectomes). For $\ell \ge 1$, require candidate super-motifs to contain **at least one super-node** (prioritizing motifs linking $\ge 2$ super-nodes from the previous level).
2. **Disjoint Packing & Contraction:** For up to 2 top significant motifs per level ($p \le 0.05$, $\ge 4$ disjoint copies), greedily pack node-disjoint exact embeddings (`nx.algorithms.isomorphism.DiGraphMatcher`) and replace each copy with a single typed super-node `L{l+1}_M{m}`, preserving all external boundary wiring (`u → super`, `super → v`) and majority hemisphere `side`.
3. **True Nesting Depth Metric:** To prevent inflating depth when a later pass merely packs leftover `L1` nodes rather than nesting `L2` inside `L3`, we compute the **exact super-node tree height** (`true_nest_depth`: raw nodes = 0, `L1` built from raw nodes = 1, a module containing a height-$h$ child has height $h+1$).

### Complete Benchmark Table

| Network | Domain | Raw Nodes ($N$) | Raw Edges ($E$) | Contraction Passes | **True Nesting Depth** | **Compression Ratio** | Max Raw Nodes / Module |
|---|---|---:|---:|---:|---:|---:|---:|
| **`ISCAS-85 c6288`** (16×16 Multiplier) | Hardware | 2,448 | 4,800 | 4 | **4** | **5.08×** (`482` left) | **38** |
| **`ISCAS-85 c1355`** (NAND-XOR SEC) | Hardware | 587 | 1,064 | 4 | **4** | **2.72×** (`216` left) | **18** |
| **`synth_32bit_alu`** (32-bit Ripple ALU) | Hardware | 354 | 544 | 4 | **4** | **2.46×** (`144` left) | **21** |
| **`ISCAS-85 c3540`** (8-bit ALU) | Hardware | 1,719 | 2,936 | 2 | **2** | **1.23×** (`1,392` left) | **6** |
| **`ISCAS-85 c499`** (Collapsed-XOR SEC) | Hardware | 243 | 408 | 1 | **1** | **1.36×** (`179` left) | **3** |
| **`ISCAS-85 c880`** (8-bit irregular ALU) | Hardware | 443 | 729 | 0 | **0** | 1.00× | 1 |
| **`ISCAS-85 c432`** (Interrupt ctrl) | Hardware | 196 | 336 | 0 | **0** | 1.00× | 1 |
| **Larval *Drosophila*** ($\ge 5$ syn, `k0=4`) | Brain | 2,952 | 14,787 | 2 | **2** | **1.08×** (`2,727` left) | **10** |
| **Adult FlyWire 12.5k Central Brain** ($\ge 50$ syn) | Brain | 12,548 | 41,320 | 3\* | **2** | **1.04×** (`12,016` left) | **10** |
| **Adult FlyWire Central Complex** ($\ge 20$ syn) | Brain | 2,120 | 12,641 | 2 | **2** | **1.05×** (`2,024` left) | **10** |
| **Adult FlyWire Olf+LH+MB+DN** ($\ge 15$ syn) | Brain | 4,136 | 28,485 | 1 | **1** | **1.02×** (`4,043` left) | **4** |
| ***C. elegans* Whole Connectome** ($\ge 1$ syn) | Brain | 279 | 2,194 | 1 | **1** | **1.11×** (`252` left) | **4** |
| **Larval *Drosophila*** (`k0=3` start) | Brain | 2,952 | 14,787 | 0 | **0** | 1.00× | 1 |
| **Trained RNN `wormwhole8101`** | Trained ANN | 279 | 2,194 | 0 | **0** | 1.00× | 1 |
| **Trained RNN `wormwhole8102`** | Trained ANN | 279 | 2,194 | 0 | **0** | 1.00× | 1 |
| **`iscas85_c6288_NULL`** (Rewired control) | Null | 2,448 | 4,800 | 0 | **0** | 1.00× | 1 |
| **`synth_32bit_alu_NULL`** (Rewired control) | Null | 354 | 544 | 0 | **0** | 1.00× | 1 |

*\*Note on FlyWire 12.5k CB:* Pass 3 contracted `L3_M0` (`Cent:ACh, DN:ACh, 2×L1_M0`, 7 disjoint copies, `7 vs 0.22`, $p=0.03$) and `L3_M1` (`Cent:ACh, 2×L1_M0`, 5 copies), which compose pairs of `L1_M0` rather than `L2_M0` super-nodes. Hence its **true hierarchical nesting depth is 2** (`L0 → L1 → L2`), not 3.

### Notable Blindly Recovered Multi-Level Circuits

- **ISCAS-85 `c6288` (Digital 16×16 Braun Multiplier — 4-level ladder):**
  - `L1_M1`: `449` disjoint 3-NOR Half-Adder cores (`A=NOR B=NOR C=NOR | B->A C->A C->B`, `464 vs 1.67`, $p=0.05$).
  - `L2_M0`: **`202` disjoint 8-NOR Full-Adders** (`A=L1_M1 B=L1_M1 C=NOR D=NOR | B->A B->C C->A D->B D->C`, `202 vs 0.0`, $p=0.05$).
  - `L3_M0`: **`82` disjoint 18-gate 2-bit array slices** (`A=AND B=L2_M0 C=L2_M0 D=NOR`, `174 vs 0.0`, $p=0.05$).
  - `L4_M0`: **`26` disjoint 38-gate 4-bit super-blocks** (`A=AND B=L3_M0 C=L3_M0 D=NOR`, `40 vs 0.0`, $p=0.05$).
- **Larval *Drosophila* Whole Brain (`k0=4` — Level-2 innate olfactory & premotor pathways):**
  - `L1_M1`: `35` disjoint `sensory → PN` 4-neuron bicliques (`122 vs 80.6`); `L1_M0`: `24` disjoint `pre-DN-VNC` bicliques (`96 vs 45.6`).
  - `L2_M0`: **`6` disjoint 10-neuron olfactory-to-Lateral-Horn super-circuits** (`A=L1_M1 B=L1_M1 C=LHN D=sensory | A↔B, A→C, B→C, D→A, D→B`, `14 vs 3.16`, $p=0.05$) — two mutually interacting `sensory→PN` modules co-driven by a sensory input and converging onto an `LHN` readout.
  - `L2_M1`: **`10` disjoint 7-neuron premotor cascades** (`L1_M0` wired into 3 `pre-DN-VNC` neurons, `14 vs 3.20`, $p=0.05$).
- **Adult FlyWire 12.5k Central Brain (Level-2 neurotransmitter-signed E-I gating super-circuits):**
  - `L1_M0`: `121` disjoint 4-neuron feedforward E-I modules (`Cent:ACh → Cent:ACh, Cent:GABA`, `233 vs 59.4`).
  - `L2_M0`: **`15` disjoint 10-neuron GABA-gated E-I super-circuits** (`A=Cent:ACh B=Cent:GABA C=L1_M0 D=L1_M0 | B→C, B→D, C↔D, C→A, D→A`, `35 vs 2.46`, $p=0.03$) — two reciprocally coupled E-I modules co-inhibited by an upstream GABAergic neuron and converging onto a cholinergic readout.
  - `L2_M1`: **`5` disjoint 10-neuron dual GABA+Glu gated super-circuits** (`29 vs 0.62`, $p=0.03$); `L3_M0`: **`7` disjoint 10-neuron modules feeding `Cent:ACh → DN:ACh` descending motor output** (`7 vs 0.22`, $p=0.03$).
- **Adult FlyWire Central Complex (Level-2 compass ring clusters):**
  - `L1_M0`: `19` disjoint 4-neuron `Ring:GABA` cliques (`107 vs 9.28`) $\to$ `L2_M0`: **`6` disjoint 10-neuron `2×L1_M0 + 2 Ring:GABA` all-to-all inhibitory super-cliques** (`16 vs 0.10`, $p=0.04$).

### Hypothesis Evaluation (Track A)

- **H-A1 (Hardware Depth ≥ 3 & 0 false abstractions on rewired nulls): CONFIRMED.** `c6288`, `c1355`, and `synth_32bit_alu` all reached **true depth 4** (`2.46×–5.08×` compression), `c499` vs. `c1355` cleanly reflected primitive vs. NAND-expanded XOR hierarchy, and both rewired nulls stopped at **depth 0**.
- **H-A2 (CPU vs. Brain Hierarchy): NUANCED DISCOVERY.** Brains do **not** flatten completely at Level 1 — both larval and adult *Drosophila* brains possess genuine, functionally meaningful **Level-2 super-circuits (up to 10 neurons)** that trained RNNs lack (`depth = 0`). However, unlike digital CPUs that recursively tile **60%–80%** of their graph to depth 4, biological connectomes cap at **true depth 2** and compress only **2%–10%** of nodes.

---

## Track B: Scale-Invariant 2D Isometric Autoseed on Images

![Track B: Scale-Invariant 2D Isometric Autoseed on Synthetic & Real Cat Photos](track_b_results/track_b_scale_images.png)

### Method (`scale_autoseed.py`)

1. **Isometric Contour Pyramid:** Each grayscale image ($192\times 192$) is downsampled across geometric scales $s \in \{1.0, \sqrt{2}, 2.0, 2\sqrt{2}, 4.0\}$. Sobel gradients are quantized into a **5-symbol oriented-contour grid** (`0=bg, 1=—, 2=/, 3=|, 4=\`) at the top 18%–20% gradient quantile (`cell_px=3`), pooled across scales using scale-normalized non-overlapping occupancy (`MNI` across `(image, scale, y, x)`).
2. **Exact 2D FFT Phase-Randomised Null (Key Lesson):** Our initial orientation-channel torus-shift null yielded 9–14 false peaks on smooth Gaussian random fields because independent channel shifts break the local curvature of smooth random isocontours. Replacing it with **49 exact 2D FFT phase-scrambled image pyramids** (preserving 100% of the 2D power spectrum and smooth random curvature while destroying higher-order phase-coherent parts) dropped pure-noise false peaks to **0**.
3. **2D Huddinge-1 Local Maxima & $5\times 5$ Visual Patch-PWMs:** Canonical $3\times 3$ oriented-contour patches (invariant to horizontal reflection) are tested as strict excess local maxima over their 1-edit Hamming/Huddinge neighbourhood (`excess = obs - E_null`), then expanded to **$5\times 5$ Visual Patch-PWMs** by aligning all disjoint scale-space occurrences.

### Quantitative Results (Track B)

| Experiment | Training Set | Null Control Peaks | Real Peaks | Key Out-of-Sample Evaluation |
|---|---|---:|---:|---|
| **B1: Synthetic Multi-Scale** (`1×–2.83×` triangles & circles in clutter) | 16 scenes | **0** (pure smooth noise) | **13** (`6` PWMs) | Top PWM (`/\` apex): `146 vs 0.37` (`IC=68.8b`); Held-out multi-scale recall: `24px=88.9% (8/9)`, `17px=57.1% (4/7)`, `12px=50.0% (8/16)`, `8px=31.2% (5/16)` |
| **B2: Real Oxford-IIIT Cats** (`1×–4×` scale pyramid) | 60 cats | **1** (60 phase-scrambled cats) | **9** (`8` PWMs) | **Held-out Cats ($n=60$) vs. Scrambled ($n=60$):** Single PWMs **AUC = 0.869–0.964** ($p \le 2.5\times 10^{-12}$); Top-6 sum **AUC = 0.998** ($p = 2.5\times 10^{-21}$) |
| **B2: Held-out Cats vs. Floppy-Eared Dogs** | (Frozen from 60 cats; **0 dog labels**) | — | — | **4/6 top PWMs enriched on cats:** `CatPWM#0` **AUC = 0.627** ($p=0.0084$), `CatPWM#3` **0.612** ($p=0.018$), `CatPWM#2` **0.607** ($p=0.022$), `CatPWM#5` **0.590** ($p=0.045$); Top-6 sum **AUC = 0.636** ($p=0.0052$) |

### Hypothesis Evaluation & Honest Capability Wall (Track B)

- **H-B1 (Synthetic Multi-Scale Proof & 0 Null False Peaks): CONFIRMED.** Zero false peaks on smooth noise; exact triangular apex & horizontal base recovered across $3\times$ size variation.
- **H-B2 (Real Cat Photos Out-of-Sample Generalisation): PARTIALLY CONFIRMED WITH CLEAR CAPABILITY WALL.**
  - *What works:* Completely blind, gradient-free, zero-NN Autoseed discovers real phase-coherent curved contour corners (`CatPWM#0`, `CatPWM#2`, `CatPWM#3`) that generalize strongly over phase-scrambled controls (**AUC = 0.998**) and statistically significantly separate held-out cats from floppy-eared dogs (**AUC = 0.636**, $p = 0.0052$), landing directly on eyes, ear bases, and muzzles in unseen cat photos.
  - *Honest capability wall:* `CatPWM#0` is still a **single rigid $5\times 5$ contour corner** — as seen clearly on `Siamese_138`, it also responds strongly to a curved flower-pot rim in the background, and its cat-vs-dog AUC (`0.636`) is modest because dogs share eyes, noses, and curved contours too. True object-part specificity ("cat ear + two eyes + nose" rather than "any sharp curved corner") requires **combining Track B with Track A**: building a spatial graph of detected Level-1 Visual Patch-PWMs and running **Hierarchical Autoseed** on their relative geometric constellations!

---

## Reproducibility & Saved Artifacts

All external datasets were downloaded outside git (`/home/agy/.gemini/antigravity-cli/scratch/iscas85_data/`, `/home/agy/.gemini/antigravity-cli/scratch/cat_images_data/`). All code, checkpoints, JSON logs, and figures are committed to `scale-hierarchy-autoseed`:

- **Core engines:** `scale_hierarchy/hierarchical_autoseed.py`, `scale_hierarchy/scale_autoseed.py`
- **Benchmarks & plotting:** `scale_hierarchy/run_track_a_cpu_vs_brain.py`, `scale_hierarchy/plot_track_a_cpu_vs_brain.py`, `scale_hierarchy/run_track_b_scale_images.py`
- **Track A outputs:** `scale_hierarchy/track_a_results/track_a_cpu_hierarchy.json`, `track_a_brain_hierarchy.json`, `track_a_cpu_vs_brain.{pdf,png}`
- **Track B outputs:** `scale_hierarchy/track_b_results/track_b_scale_images.json`, `track_b_scale_images.{pdf,png}`

```bash
# Track A (CPU netlists + biological connectomes + figure)
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_a_cpu_vs_brain.py all
python3 scale_hierarchy/plot_track_a_cpu_vs_brain.py

# Track B (Synthetic multi-scale + Oxford-IIIT Pet cats + figure)
python3 scale_hierarchy/run_track_b_scale_images.py
```
